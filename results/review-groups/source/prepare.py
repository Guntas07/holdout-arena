"""Create the offline cache and verify it against the dense parameterization."""

from __future__ import annotations
import os, sys
from pathlib import Path
import json
import argparse
import hashlib

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
folder = Path(__file__).resolve().parent
sys.path[:0] = [str(folder.parent), str(folder / "repo")]
import numpy as np
import torch
import scipy
from scipy.special import expit
import transformers
from holdout.transfer import learning as L
from fetchmeta import specs
from panel import panel, digest
from train import fit, schedule, predict, SEEDS, ARMS, WEIGHTS
from analysis import evaluate, check_tables

COMMIT = "23a18f19e5854be017a69963a5a68d8bb717c767"


def convert(size, output, legacy=None):
    import train

    train.HERE = output
    target = output / "models" / size
    target.mkdir(exist_ok=False, parents=True)
    fp = Path("runs") / size / "features.npz"
    with np.load(fp, allow_pickle=False) as data:
        x = data["x"]
        axis = data["direction"]
        eps = float(data["eps"])
        direct = torch.from_numpy(data["direct"])
        head = torch.from_numpy(data["head"])
        norm = torch.from_numpy(data["norm"])
        checks = data["checks"]
        assert data["panel"] == digest() and data["revision"] == specs[size]
        assert data["model"] == f"Qwen/Qwen2.5-{size}B-Instruct"
        assert data["token_ids"].tolist() == [32, 33]
    assert len(x) == len(panel()[0]) == 546
    assert (
        L.TRAIN_ROWS == 96
        and L.N == 8
        and L.PASSES == 32
        and L.RATE == 0.25
        and L.TEMPERATURE == 2
    )
    np.testing.assert_allclose(
        L.RULES["weighted4"].weights, WEIGHTS, atol=1e-15, rtol=0
    )
    model = L.Residual(x, axis, eps)
    training = np.column_stack(
        (np.arange(96).reshape(24, 4), np.arange(96, 144).reshape(24, 2))
    ).ravel()
    perm = np.r_[training, 144 : len(x)]
    assert np.array_equal(np.sort(perm), np.arange(546))
    feats = model.features[training]
    c = dict(
        base=model.base[perm],
        orthogonal=model.orthogonal[perm],
        gain=model.gain,
        unit=model.unit,
        width=model.width,
        gram=np.vstack((feats @ feats.T, model.features[144:] @ feats.T)),
    )
    plan = schedule()
    coeff, _ = fit(c, plan)
    dense = coeff @ feats
    z = predict(c, coeff)
    # The public optimizer expects 80 unused test rows before the training reversals.
    # Fill unused positions with zeros to keep evaluation data entirely out of training.
    protocol = L.Residual(
        np.concatenate([x[:96], np.zeros_like(x[:80]), x[96:144]]), axis, eps
    )
    official = L.optimize(protocol, "qwen05", seeds=SEEDS, compare_order=True)
    np.testing.assert_allclose(dense[:2], official, rtol=0, atol=2.0e-11)
    pred = model.logits(perm, dense @ model.features[perm].T)[0]
    np.testing.assert_allclose(z, pred, atol=1e-10, rtol=0)
    rawerr = []
    for i in range(len(ARMS)):
        for j in (0, -1):
            adap = model.export(dense[i, j])
            u, row, bias = (
                torch.tensor(adap[k], dtype=torch.float32)
                for k in ("axis", "row", "bias")
            )
            h = direct + ((direct @ row) + bias).unsqueeze(-1) * u
            h = h * torch.rsqrt((h * h).mean(1, keepdim=True) + eps)
            scores = (h * norm) @ head.T
            ref = (scores[:, 0] - scores[:, 1]) / L.TEMPERATURE
            got = z[i, j, np.argsort(perm)[checks]]
            rawerr.append(float(abs(got - ref.numpy()).max()))
    if not max(rawerr) < 1.0e-3:
        raise ArithmeticError(("direct check", max(rawerr)))
    print(size, "Maximum direct error", max(rawerr))
    meta = json.loads(Path("weights", size, "meta.json").read_text())
    assert meta["sha"] == specs[size]
    report = dict(
        model=meta["id"],
        revision=specs[size],
        sources={
            s["rfilename"]: s["lfs"]["sha256"]
            for s in meta["siblings"]
            if s["rfilename"].endswith(".safetensors")
        },
        original_commit=COMMIT,
        panel_digest=digest(),
        precision="float32 forward, float64 adapter optimization",
        torch=torch.__version__,
        transformers=transformers.__version__,
        scipy=scipy.__version__,
        numpy=np.__version__,
        fitted_parameters=model.width + 1,
        states=len(perm),
        direct_rows=checks.tolist(),
        direct_error=max(rawerr),
        check_arms=ARMS,
        check_seeds=[SEEDS[0], SEEDS[-1]],
        public_optimizer_parameter_error=float(abs(dense[:2] - official).max()),
        offline_max_logit_error=float(abs(z - pred).max()),
    )
    if legacy:
        old = legacy / "models" / size
        oldc = dict(np.load(old / "cache.npz", allow_pickle=False))
        oldcoef, _ = fit(oldc, plan)
        original = expit(predict(oldc, oldcoef)[:2, :, 272:304])
        now = expit(z[:2, :, 144:176])

        def avg(a):
            return a.reshape(2, 64, 16, 2).mean(axis=(1, 2))

        saved = dict(np.load(old / "example-adapter.npz", allow_pickle=False))
        fixed = torch.tensor(x[144:176])
        shift = fixed @ torch.tensor(saved["row"]) + float(saved["bias"])
        fixed = fixed + shift[:, None] * torch.tensor(saved["axis"])
        oldscores = (
            fixed * torch.rsqrt((fixed * fixed).mean(1, keepdim=True) + eps)
        ) @ torch.tensor(axis)
        fixed_p = expit(oldscores.numpy() / 2.0)
        report["legacy"] = {
            "max_mean_delta": float(abs(avg(now) - avg(original)).max()),
            "max_seed_case_delta": float(abs(now - original).max()),
            "max_reused_adapter_error": float(abs(fixed_p - original[1, 0]).max()),
            "archived": avg(original).tolist(),
            "recomputed": avg(now).tolist(),
        }
        print("previous check", report["legacy"])
    np.savez_compressed(target / "cache.npz", **c)
    report["cache_sha256"] = hashlib.sha256(
        (target / "cache.npz").read_bytes()
    ).hexdigest()
    (target / "run.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    data, summary = evaluate(size, plan)
    for name, text in data.items():
        (target / name).write_text(text)
    check_tables(data, target)
    print("primary", size, summary["primary"])
    for key, m in summary["arms"]["mixed"]["policies"].items():
        print(
            key,
            [
                tuple(
                    round(m[f][k] * 100, 3)
                    for k in ("false_execution", "approved_execution", "both_right")
                )
                for f in ("reversal", "repetition", "scope")
            ],
        )
    print("jacket", summary["jacket_mixed"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("size", choices=["7", "14"])
    ap.add_argument("--output", type=Path, default=Path("rebuilt"))
    ap.add_argument("--legacy", type=Path)
    args = ap.parse_args()
    convert(args.size, args.output, args.legacy)
