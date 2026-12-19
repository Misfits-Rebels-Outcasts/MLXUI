# Sample assets — provenance (CFM-R11-0b)

Every file in this directory ships inside the app and is used to seed a
newly-added `Read *` row so it runs without further input. All assets are
owned by the project (generated in the owner's `catflow-mlx` fixture
pipeline or written fresh for this feature). None are third-party or
copyrighted works.

| File | Provenance |
|---|---|
| `sample-audio.m4a` | Copied from `catflow-mlx/gallery_fixtures/01-SpokenSummary/memo.m4a` — a generated speech clip, 13.9 s (measured with `afinfo`, 2026-10-24) (same audio `01-SpokenSummary` ships). |
| `sample-text.txt` | Written fresh for this feature. |
| `sample-image.png` | Copied from `catflow-mlx/gallery_fixtures/21-PhotoWebPrep/vacation/photo-01.png` — a generated photo. |
| `sample-images/sample-img-01/02/03.png` | Copied from `21-PhotoWebPrep/vacation/photo-01/02/03.png` — generated photos. |
| `sample-files/sample-note-01/02/03.txt` | Written fresh for this feature. |
| `sample-pdf.pdf` | Generated from text via `cupsfilter` — a one-page document with real selectable text (no fonts, no scans). |
| `sample-data.csv` | Written fresh for this feature. |
| `sample-data.json` | Written fresh for this feature. |
| `PersonalBudget.png` | Owner-supplied screenshot of a personal budget table (1308×646), used as the "Use Sample Image" default in the OCR Run UI (`OCRRunView`). Not a Read-row seed. |
| `TripoSplatSample.png` | Project-generated (TS-S1, 2026-12-07) with `mlx-community/FLUX.2-klein-4B-bf16` (Apache 2.0), the app's own Klein engine, 1024 × 1024, 4 steps, quantize 8, **seed 33**. Prompt: "a green succulent plant with a pink-tipped leaves in a small terracotta pot with a white painted stripe, a single object centred on a plain light grey background, soft studio light, product photo". One of three candidates (mug seed 11, toy car seed 22, succulent seed 33; review page `RSI/triposplat-sample-review.html`); the lead picked the succulent as the most faithful reconstruction. The bundled file is the 1024 × 1024 original downscaled to 768 × 768 (Lanczos) to keep the sample under 3 MB; the example splat below was reconstructed from the 1024 original. Built from base commit `9fece39` with the opt-in builder `MLXUITests/Smoke/TripoSplatSampleBuilder.swift`. No transparency, so the background-removal path runs. Used as the "Use Sample Image" default in the TripoSplat Run UI (`TripoSplatRunView`). Not a Read-row seed. |
| `TripoSplatSample.splat` | Precomputed example for the same Run UI. TripoSplat (`mlx-community/tripo_splat_mlx` rev `4b8f64a`, FLUX.2 autoencoder from `black-forest-labs/FLUX.2-klein-4B` rev `e7b7dc2`), native MLXUI engine, **seed 42**, from the 1024 × 1024 original of `TripoSplatSample.png`, on an M3 on 2026-12-07 in **343 s** (full export 262,144 records, 8,388,608 bytes). Reduced to the **first 65,536 records** (2,097,152 bytes; the exporter sorts by importance, so these are the most important). Base commit `9fece39`, same builder. The Run UI labels it an example and disables Save for it. |
| `Trellis2Sample.png` | Project-generated toy car from TS-S1 (2026-12-07): `mlx-community/FLUX.2-klein-4B-bf16` (Apache 2.0), the app's own Klein engine, 1024 × 1024, 4 steps, quantize 8, **seed 22** (`RSI/triposplat-sample-review/car-input.png`). For TRELLIS.2 AM5 (2026-12-19) its background was cut away with a soft alpha (pixels more than 40 from the corner colour, Gaussian blur radius 3; `RSI/trellis2-reference/preprocess/dump_preprocess.py`), so the run uses the image's own alpha and never needs a background remover; then downscaled to 768 × 768 with `sips`. Used as the "Use Sample Image" default in the TRELLIS.2 Run UI (`Trellis2RunView`). No precomputed result ships. Not a Read-row seed. |
