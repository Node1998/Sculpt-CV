# Third-party licenses

| Dependency | License | Role |
|---|---|---|
| SAM 2.1 (code + weights) | Apache-2.0 | Magic Brush segmentation & video propagation |
| PyTorch | BSD-3-Clause | SAM 2 runtime |
| OpenCV / opencv-contrib | Apache-2.0 | GrabCut fallback, guided filter, optical flow, I/O |
| NumPy | BSD-3-Clause | Array math |
| PySide6 (Qt 6) | LGPL-3.0 | Desktop UI (dynamically linked; keep it unbundled or comply with LGPL relinking terms) |
| ffmpeg | LGPL-2.1+ (LGPL build) | ProRes 4444 / WebM export, invoked as an external process |
| pytest | MIT | Tests only |

Notes for commercial distribution:
- SAM 2 weights are downloaded by the end user via `scripts/download_models.py`
  and are not redistributed in this archive.
- If you later wire a deep matting model into `core/refine.py`, verify the
  *weights*' license separately from the repo license (e.g. ViTMatte's repo
  is MIT but confirm the released checkpoints' terms). Avoid RVM / FBA
  Matting, which are GPL-3.0 / non-commercial respectively.
- Use an LGPL (not GPL) ffmpeg build.
