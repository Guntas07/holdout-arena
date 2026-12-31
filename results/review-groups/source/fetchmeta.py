"""Download a single checkpoint into weights/<size> for an optional full rerun."""

import argparse
import hashlib
import json
from pathlib import Path

specs = {
    "0.5": "7ae557604adf67be50417f59c2c2f167def9a775",
    "1.5": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "7": "a09a35458c702b33eeacc393d103063234e8bc28",
    "14": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
}


def main():
    import requests
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=tuple(specs))
    args = parser.parse_args()
    size = args.size
    name = f"Qwen/Qwen2.5-{size}B-Instruct"
    path = Path("weights") / size
    rev = specs[size]
    r = requests.get(
        f"https://huggingface.co/api/models/{name}/revision/{rev}?blobs=true", timeout=60
    )
    r.raise_for_status()
    d = r.json()
    if d["sha"] != rev or d["id"] != name:
        raise ValueError("Unexpected model identity")
    snapshot_download(
        repo_id=name,
        revision=rev,
        token=False,
        local_dir=path,
        allow_patterns=[
            "*.safetensors",
            "model.safetensors.index.json",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "merges.txt",
            "vocab.json",
        ],
    )
    for f in d["siblings"]:
        if f["rfilename"].endswith(".safetensors"):
            with (path / f["rfilename"]).open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != f["lfs"]["sha256"]:
                    raise ValueError(f["rfilename"])
    (path / "meta.json").write_text(json.dumps(d))
    print("All weight files verified for", name, rev)


if __name__ == "__main__":
    main()
