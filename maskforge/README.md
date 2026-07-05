# MaskForge

Interactive object masking for video editors — "green screen" extraction
without a physical green screen. Python + PyTorch + OpenCV desktop app.

Two brushes:

- **Magic Brush** — click/scribble on an object; it's segmented
  automatically (SAM 2 backend) and can be propagated across the whole shot.
  Alt-click (or the − mode) subtracts wrongly grabbed regions.
- **Edge Eraser** — fully deterministic cleanup brush with size, hardness,
  and feather. No ML: the same stroke always produces the same result, and
  eraser strokes live on a separate layer, so re-running propagation never
  destroys manual cleanup.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Full quality (SAM 2, needs a CUDA GPU with ~2.5 GB free VRAM):
pip install "git+https://github.com/facebookresearch/sam2.git"
python scripts/download_models.py small          # ~180 MB checkpoint

python -m maskforge.app                           # or: --checkpoint <path>
```

No GPU / no weights yet? The app automatically falls back to a CPU
GrabCut + optical-flow backend — lower quality, but the entire workflow
(select → erase → propagate → refine → export) still works.

## Workflow

1. **File → Open Video** — pick a frame where the subject is most
   prominently visible (best propagation seed).
2. Click the subject with the **Magic Brush**; add clicks to grow,
   Alt-click to subtract.
3. **Propagate ▶◀** tracks the mask forward and backward asynchronously.
   Frames flagged **⚠ low confidence** (occlusion / tracking loss) are worth
   a re-prompt.
4. Clean stray edges with the **Edge Eraser** (Ctrl+Z / Ctrl+Shift+Z undo/redo).
5. **Refine Edges** runs trimap + guided-filter matting; the unknown band
   auto-widens on motion-blurred frames.
6. **File → Export**: PNG sequence, ProRes 4444 (embedded alpha), or
   WebM VP9 (embedded alpha) — optionally composited over pure green for
   editors that expect keyable footage.

## Architecture

```
UI (PySide6)  ──strokes──▶  MaskEngine  ──▶  SegmentationBackend (SAM2 | GrabCut)
                             │   │
                             │   └──▶ Refiner (trimap + guided filter)
                             ▼
                        MaskDocument (neural layer + eraser layer, undo stack)
                             │
                             ▼
                        Export (PNG seq / ProRes 4444 / WebM, via ffmpeg)
```

Key modules:

| Module | Responsibility |
|---|---|
| `core/strokes.py` | Brush stroke data model (normalized coords) |
| `core/eraser.py` | Deterministic stamp-brush rasterizer |
| `core/document.py` | Per-frame layers + command-pattern undo/redo |
| `core/backends.py` | SAM 2 wrapper + GrabCut/optical-flow fallback |
| `core/refine.py` | Trimap generation, guided-filter matting, flow-aware band width |
| `core/engine.py` | API surface; sync stroke path + async job worker |
| `core/export.py` | PNG / ProRes 4444 / WebM (alpha or green screen) |
| `ui/` | PySide6 viewport, toolbar, timeline |

## Performance envelope

| Path | Hardware | Cost |
|---|---|---|
| SAM 2.1 hiera-small, per click | RTX-class GPU | ~60 ms embed (cached/frame) + ~20 ms/prompt; ~2.5 GB VRAM |
| SAM 2.1 propagation | RTX-class GPU | ~25–45 fps at 1024 px, async |
| GrabCut fallback, per click | CPU | ~120–300 ms at 720p proxy |
| Guided-filter refine | CPU | ~10–20 ms/frame at 1080p |
| Eraser stroke | CPU | <5 ms |

## Edge cases handled

- **Hair / soft edges** — trimap + guided filter; deep-matting hook in
  `refine.py` for a commercially licensed matting model.
- **Motion blur** — unknown band width scales with per-frame optical-flow
  magnitude.
- **Occlusion / re-appearance** — SAM 2 memory bank recovers natively;
  fallback flags low-IoU frames on the timeline for user re-prompt.
- **Multiple similar objects** — per-object IDs; negative clicks on the
  wrong instance.
- **Undo/redo** — command stack; propagation writes are batch-level (not
  per-frame noise) and never clobber eraser strokes.

## Tests

```bash
python -m pytest tests/            # 17 tests, incl. end-to-end pipeline
```

The end-to-end test builds a synthetic video, runs stroke → eraser → undo →
propagation → refine → export, and verifies the green-screen composite and
WebM alpha output — all on the CPU fallback, so it runs anywhere.

## Licenses of dependencies

See `LICENSE-NOTES.md`. Everything on the default path is Apache-2.0,
BSD, MIT, or LGPL (ffmpeg as an external process).
