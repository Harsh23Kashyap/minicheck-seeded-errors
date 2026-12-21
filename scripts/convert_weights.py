"""One-time conversion of the released pickle checkpoint to safetensors (package rule: weights_only load, tensor-equal check)."""
import hashlib
import json
import os
import sys

import torch
from safetensors.torch import load_file, save_file

EXPECTED = "41291881e13c6235ed47149cec903bee9493e45d9d7325587a9fa2e266c526c0"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def main(model_dir):
    src = os.path.join(model_dir, "pickle-src/pytorch_model.bin")
    dst = os.path.join(model_dir, "model.safetensors")
    got = sha(src)
    if got != EXPECTED:
        sys.exit(f"pickle sha256 {got} != {EXPECTED}")
    state = torch.load(src, weights_only=True, map_location="cpu")
    clean = {k: v.detach().clone().contiguous() for k, v in state.items()}
    save_file(clean, dst, metadata={"format": "pt"})
    back = load_file(dst)
    assert set(back) == set(state), "key mismatch"
    for k, v in state.items():
        assert back[k].dtype == v.dtype and back[k].shape == v.shape and torch.equal(back[k], v), k
    rec = {"source": "https://huggingface.co/lytang/MiniCheck-Flan-T5-Large/resolve/96eafd01cee2d16cf81aaa2fb226b14f422a37b3/pytorch_model.bin",
           "pickle_sha256": got, "pickle_bytes": os.path.getsize(src), "safetensors_sha256": sha(dst),
           "safetensors_bytes": os.path.getsize(dst), "tensors": len(back),
           "dtypes": sorted({str(v.dtype) for v in back.values()}), "all_equal": True}
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
