"""Publish reproducible manifests without local absolute file names."""

from pathlib import Path

import torch

import g121_late
import g121_train
from g26_eval import encode


def portable(obj):
    if isinstance(obj, list):
        return [portable(v) for v in obj]
    if isinstance(obj, dict):
        result = {}
        for k, v in obj.items():
            if isinstance(k, str) and Path(k).is_absolute():
                k = str(Path(k).relative_to(Path.cwd()))
            if k in result:
                raise ValueError("ambiguous manifest")
            result[k] = portable(v)
        return result
    return obj


def main():
    torch.set_num_threads(1)
    for owner in (g121_train, g121_late):
        data = portable(owner.validate())
        tmp = owner.OUT.with_suffix(".tmp")
        tmp.write_text(encode(data) + "\n")
        tmp.replace(owner.OUT)


if __name__ == "__main__":
    main()
