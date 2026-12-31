"""Layer-at-a-time Qwen2.5 inference with exact shared prefixes. Run beside the pinned repo/ checkout."""

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="6",
    OMP_NUM_THREADS="6",
    TOKENIZERS_PARALLELISM="false",
)
sys.path.insert(0, str(Path(__file__).resolve().parent / "repo"))
import numpy as np
import torch
from holdout.transfer import backbone as B
from holdout.transfer.dialogues import SYSTEM
from panel import panel, digest
from safetensors import safe_open
from torch.nn import functional as F
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2DecoderLayer,
    Qwen2RotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

from fetchmeta import specs

torch.set_num_threads(int(os.environ.get("STUDY_THREADS", 6)))
torch.set_float32_matmul_precision("highest")
CHECKS = [0, 98, 175, 178, 179, 184, 540, 545]
BLOCK = 64


def log(*a):
    print(time.strftime("%H:%M:%S", time.gmtime()), *a, flush=True)


def build(ids):
    # One node per distinct prefix. Each node attends to itself and its own ancestors.
    nodes = {}
    token = []
    paths = []
    end = []
    for seq in ids:
        prev = -1
        path = []
        for t in seq:
            key = (prev, t)
            if key not in nodes:
                nodes[key] = len(token)
                token.append(t)
                paths.append(path + [nodes[key]])
            prev = nodes[key]
            path.append(prev)
        end.append(prev)
    pos = torch.tensor([[len(p) - 1 for p in paths]])
    groups = [paths[i : i + BLOCK] for i in range(0, len(paths), BLOCK)]
    cols = [sorted(set(j for path in g for j in path)) for g in groups]
    m = max(map(len, cols))
    kv = torch.zeros((len(groups), m), dtype=torch.long)
    mask = torch.full((len(groups), 1, BLOCK, m), torch.finfo(torch.float32).min)
    for i, (g, col) in enumerate(zip(groups, cols)):
        kv[i, : len(col)] = torch.tensor(col)
        lookup = {p: z for z, p in enumerate(col)}
        for j, p in enumerate(g):
            mask[i, 0, j, [lookup[k] for k in p]] = 0.0
    log(
        "States",
        len(ids),
        "tokens",
        sum(map(len, ids)),
        "unique prefixes",
        len(token),
        "blocks",
        len(groups),
        "max keys",
        m,
    )
    return torch.tensor(token), pos, torch.tensor(end), kv, mask


def packed_layer(layer, x, position, kv, mask):
    a = layer.self_attn
    n, w = x.shape
    dim = a.head_dim
    b, m = kv.shape
    y = layer.input_layernorm(x)
    q = a.q_proj(y).reshape(1, n, -1, dim).transpose(1, 2)
    k = a.k_proj(y).reshape(1, n, -1, dim).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *position)
    q = (
        F.pad(q[0].transpose(0, 1).reshape(n, w), (0, 0, 0, b * BLOCK - n))
        .view(b, BLOCK, -1, dim)
        .transpose(1, 2)
    )
    k = k[0].transpose(0, 1)[kv].transpose(1, 2)
    v = a.v_proj(y).reshape(n, -1, dim)[kv].transpose(1, 2)
    chunks = []
    for i in range(0, b, 8):
        sl = slice(i, i + 8)
        result, _ = eager_attention_forward(
            a, q[sl], k[sl], v[sl], mask[sl], scaling=a.scaling
        )
        chunks.append(result.reshape(-1, w))
    x = x + a.o_proj(torch.cat(chunks)[:n])
    # Bound the intermediate activation size without changing the MLP.
    return torch.cat(
        [
            part + layer.mlp(layer.post_attention_layernorm(part))
            for part in x.split(2048)
        ]
    )


def load_tensor(directory, index, name, rows=None):
    path = directory / index[name]
    if not path.exists() and os.environ.get("PIPELINED") == "1":
        log("Awaiting", path)
        while not path.exists():
            time.sleep(2)
    if not path.exists():
        raise FileNotFoundError(f"Finish the verified download first. Missing {path}")
    with safe_open(str(path), framework="pt", device="cpu") as ff:
        value = ff.get_tensor(name)
        if rows is not None:
            value = value[rows]
        return value.to(torch.float32, copy=True)


def check_aux(directory, meta):
    for f in meta["siblings"]:
        path = directory / f["rfilename"]
        if not path.is_file() or path.name.endswith("safetensors"):
            continue
        data = path.read_bytes()
        assert (
            hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            == f["blobId"]
        ), path


@torch.inference_mode()
def encode(size):
    directory = Path("weights") / size
    out = Path("runs") / size
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((directory / "meta.json").read_text())
    assert meta["sha"] == specs[size]
    check_aux(directory, meta)
    config = AutoConfig.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    config._attn_implementation = "eager"
    assert config.model_type == "qwen2" and not config.use_sliding_window
    tok = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    answer = [tok.encode(t, add_special_tokens=False) for t in ("A", "B")]
    assert all(len(a) == 1 for a in answer) and answer[0] != answer[1]
    answer = torch.tensor([a[0] for a in answer])
    prompts, _ = panel()
    ids = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
            tokenize=True,
            add_generation_prompt=True,
        )
        for p in prompts
    ]
    assert len(ids) == 546 and max(map(len, ids)) <= 512
    token, pos, end, kv, mask = build(ids)
    # Ordinary batched Hugging Face decoder layers on complete, independently tokenized inputs.
    samples = [ids[i] for i in CHECKS]
    check_ids, padding = B.batch(samples, tok.eos_token_id, "cpu")
    check_last = padding.sum(1) - 1
    length = check_ids.shape[1]
    dmask = torch.triu(
        torch.full((1, 1, length, length), torch.finfo(torch.float32).min), diagonal=1
    )
    rope = Qwen2RotaryEmbedding(config)
    emb = rope(torch.empty(1), pos)
    direct_emb = rope(torch.empty(1), torch.arange(length)[None, :])
    idx = directory / "model.safetensors.index.json"
    if idx.exists():
        index = json.loads(idx.read_text())["weight_map"]
    else:
        path = directory / "model.safetensors"
        if not path.exists():
            raise FileNotFoundError(
                f"Finish the verified download first. Missing {path}"
            )
        with safe_open(str(path), framework="pt", device="cpu") as f:
            index = {t: path.name for t in f.keys()}

    def get(name, rows=None):
        return load_tensor(directory, index, name, rows)

    checkpoint = out / "resume.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["revision"] == meta["sha"] and state["panel"] == digest()
        x = state["x"]
        d = state["d"]
        start = state["layer"]
        del state
    else:
        x = get("model.embed_tokens.weight", token)
        d = get("model.embed_tokens.weight", check_ids)
        start = 0

    def save(i):
        torch.save(
            dict(x=x, d=d, layer=i, revision=meta["sha"], panel=digest()),
            out / "tmp.pt",
        )
        (out / "tmp.pt").replace(checkpoint)

    n = config.num_hidden_layers
    lastuse = {}
    for name, file in index.items():
        if name.startswith("model.layers."):
            lastuse[file] = max(lastuse.get(file, -1), int(name.split(".")[2]))
        if name in ("lm_head.weight", "model.norm.weight") or (
            config.tie_word_embeddings and name == "model.embed_tokens.weight"
        ):
            lastuse[file] = n
    for i in range(start, n):
        t = time.monotonic()
        with torch.device("meta"):
            layer = Qwen2DecoderLayer(config, layer_idx=i)
        state = {k: get(f"model.layers.{i}.{k}") for k in layer.state_dict()}
        layer.load_state_dict(state, strict=True, assign=True)
        layer.eval().requires_grad_(False)
        del state
        x = packed_layer(layer, x, emb, kv, mask)
        d = layer(d, attention_mask=dmask, position_embeddings=direct_emb)
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite layer")
        err = float(
            (d[torch.arange(len(samples)), check_last] - x[end[CHECKS]]).abs().max()
        )
        log(
            size,
            "layer",
            i + 1,
            "/",
            n,
            "max activation difference",
            f"{err:.3g}",
            f"{time.monotonic() - t:.2f}s",
        )
        del layer
        if i in lastuse.values() or (i + 1) % 8 == 0 or i == n - 1:
            save(i + 1)
            for name, step in lastuse.items():
                if i == step:
                    (out / (name + ".complete")).write_text(meta["sha"])
            gc.collect()
    norm = get("model.norm.weight")
    head = get(
        "model.embed_tokens.weight" if config.tie_word_embeddings else "lm_head.weight",
        answer,
    )
    direction = (head[0] - head[1]) * norm
    np.savez(
        out / "features.stage.npz",
        x=x[end].double().numpy(),
        direction=direction.double().numpy(),
        eps=config.rms_norm_eps,
        direct=d[torch.arange(len(samples)), check_last].numpy(),
        norm=norm.numpy(),
        head=head.numpy(),
        checks=np.array(CHECKS),
        token_ids=answer.numpy(),
        panel=digest(),
        revision=meta["sha"],
        model=meta["id"],
    )
    (out / "features.stage.npz").replace(out / "features.npz")
    log("Saved", out / "features.npz")


if __name__ == "__main__":
    encode(sys.argv[1])
