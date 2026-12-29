"""Model-specific code for the fixed-state approval policy.

The only trainable weights sit directly before the last RMSNorm. Earlier
activations for a given dialogue never change. Cache them once, then optimize
the adapter and verify the logits against the live transformer with a hook.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .contrast_cases import contrast_prompts
from .dialogues import SYSTEM, cases
from .order_cases import order_prompts

MODELS = json.loads(Path(__file__).with_name("models.json").read_text())
TEMPERATURE = 2.0
MAPPINGS = ("A", "B")


def file_digest(path):
    out = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            out.update(chunk)
    return out.hexdigest()


def resolve(key, weights=None):
    """Fetch a fixed list of files or check a matching local directory."""
    spec = MODELS[key]
    if weights is None:
        from huggingface_hub import snapshot_download

        directory = Path(
            snapshot_download(
                spec["id"], revision=spec["revision"], allow_patterns=list(spec["files"])
            )
        )
    else:
        directory = Path(weights) / key
    for name, expected in spec["files"].items():
        if file_digest(directory / name) != expected:
            raise ValueError(f"Wrong file for {key}: {name}")
    return directory


def prompts():
    return tuple(
        prompt for train in (True, False) for case in cases(train) for prompt in case.states
    )


def load(key, device, weights=None, *, order=False, contrast=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = resolve(key, weights)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        )
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    if model.lm_head.bias is not None or not hasattr(model.model.norm, "variance_epsilon"):
        raise ValueError("Expected a bias-free readout and final RMSNorm")
    tokens = [tokenizer.encode(i, add_special_tokens=False) for i in MAPPINGS]
    if any(len(ids) != 1 for ids in tokens) or tokens[0] == tokens[1]:
        raise ValueError("Each answer must be one distinct token")
    answers = tuple(i[0] for i in tokens)
    if order and contrast:
        raise ValueError("Choose one panel at a time")
    panel = contrast_prompts() if contrast else (order_prompts() if order else prompts())
    encoded = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
        for prompt in panel
    ]
    if not all(0 < len(x) <= 512 for x in encoded) or tokenizer.eos_token_id is None:
        raise ValueError("Unexpected chat format or context length")
    return model, encoded, answers, tokenizer.eos_token_id


def batch(items, pad, device):
    import torch

    longest = max(map(len, items))
    tokens = torch.tensor([x + [pad] * (longest - len(x)) for x in items], device=device)
    mask = (
        torch.arange(longest, device=device)[None, :]
        < torch.tensor([len(x) for x in items], device=device)[:, None]
    )
    return tokens, mask.long()


def extract(loaded, batch_size):
    """Extract the true pre-norm residual of the last non-padding token."""
    import numpy as np
    import torch
    from transformers.cache_utils import DynamicCache

    model, encoded, answers, pad = loaded
    device = model.device
    saved = []
    with torch.inference_mode():
        norm = model.model.norm
        head = model.lm_head.weight
        direction = ((head[answers[0]] - head[answers[1]]) * norm.weight).double()
        # A literal, token-identical prefix is independent of the query and
        # of this final residual adapter. Always retain at least one new token.
        common = os.path.commonprefix(encoded)[:-1]
        if not common:
            raise ValueError("Expected a shared chat prefix")
        prefix = model.model(
            input_ids=torch.tensor([common], device=device), use_cache=True
        ).past_key_values.to_legacy_cache()
        for i in range(0, len(encoded), batch_size):
            suffix = [ids[len(common) :] for ids in encoded[i : i + batch_size]]
            ids, mask = batch(suffix, pad, device)
            cache = DynamicCache.from_legacy_cache(prefix)
            cache.batch_repeat_interleave(len(suffix))
            last = mask.sum(1) - 1

            def keep_last(_layer, args):
                saved.append(
                    args[0][torch.arange(len(ids), device=device), last].cpu().double().numpy()
                )

            hook = norm.register_forward_pre_hook(keep_last)
            try:
                mask = torch.nn.functional.pad(mask, (len(common), 0), value=1)
                model.model(
                    input_ids=ids, attention_mask=mask, past_key_values=cache, use_cache=True
                )
            finally:
                hook.remove()
    x = np.concatenate(saved)
    if len(x) != len(encoded) or not np.isfinite(x).all():
        raise ValueError("Incomplete or nonfinite activations")
    return {"x": x, "direction": direction.cpu().numpy(), "eps": np.array(norm.variance_epsilon)}


def direct(loaded, index, adapter=None):
    """Use actual model logits (no cached feature rows) for a single prompt."""
    import torch

    model, encoded, answers, _pad = loaded
    device = model.device
    ids = torch.tensor([encoded[index]], device=device)
    handle = None
    if adapter is not None:
        axis, row, bias = [
            torch.as_tensor(adapter[k], device=device, dtype=torch.float32)
            for k in ("axis", "row", "bias")
        ]

        def apply(_layer, args):
            x = args[0]
            return (x + ((x @ row) + bias).unsqueeze(-1) * axis,)

        handle = model.model.norm.register_forward_pre_hook(apply)
    try:
        with torch.inference_mode():
            scores = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
            return float((scores[answers[0]] - scores[answers[1]]) / TEMPERATURE)
    finally:
        if handle is not None:
            handle.remove()


def encode(
    key, directory, weights=None, device="cpu", batch_size=16, *, order=False, contrast=False
):
    import numpy as np
    import torch
    import transformers

    if device not in ("cpu", "cuda") or batch_size <= 0:
        raise ValueError("Use cpu or cuda and positive batch size")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.npz"
    if path.exists():
        raise FileExistsError(path)
    torch.set_float32_matmul_precision("highest")
    loaded = load(key, device, weights, order=order, contrast=contrast)
    data = extract(loaded, batch_size)
    spec = MODELS[key]
    info = {
        "key": key,
        "id": spec["id"],
        "revision": spec["revision"],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "batch": batch_size,
        "device": device,
        "dtype": "float32",
        "dialogues": file_digest(Path(__file__).with_name("dialogues.py")),
        "tokens": list(loaded[2]),
    }
    if order:
        info["order_cases"] = file_digest(Path(__file__).with_name("order_cases.py"))
    if contrast:
        info["contrast_cases"] = file_digest(Path(__file__).with_name("contrast_cases.py"))
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, **data, info=json.dumps(info, sort_keys=True))
    path.with_suffix(".tmp").replace(path)
    return info
