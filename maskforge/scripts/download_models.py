#!/usr/bin/env python3
"""Download SAM 2.1 checkpoints (Apache-2.0) into ./models/.

Weights are not bundled with MaskForge; this fetches them from Meta's
official distribution on first setup.
"""
import argparse
import sys
import urllib.request
from pathlib import Path

CHECKPOINTS = {
    "small": ("sam2.1_hiera_small.pt",
              "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt"),
    "base_plus": ("sam2.1_hiera_base_plus.pt",
                  "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt"),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", nargs="?", default="small",
                        choices=list(CHECKPOINTS))
    parser.add_argument("--out", default="models")
    args = parser.parse_args()

    name, url = CHECKPOINTS[args.variant]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / name
    if dest.exists():
        print(f"{dest} already exists — skipping.")
        return 0

    print(f"Downloading {url}\n  -> {dest}")

    def hook(blocks, block_size, total):
        done = blocks * block_size
        pct = min(100.0, done * 100.0 / total) if total > 0 else 0
        sys.stdout.write(f"\r  {pct:5.1f}%")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, dest, reporthook=hook)
    print("\nDone. Also install the model code:  pip install "
          "'git+https://github.com/facebookresearch/sam2.git'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
