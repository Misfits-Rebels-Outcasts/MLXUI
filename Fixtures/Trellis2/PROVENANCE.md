# TRELLIS.2 reference

The reference is `appautomaton/mlx-spatial` commit `35b3768ee135768e9bbeffba2082ddcb00906c9b` (MIT), run with
mlx 0.32.5 on an M3 Pro, against `appautomaton/trellis2-mlx-8bit` revision `a1cc385eb197f9536615ec3aa6bc8f137cecb365`.

`dino-l16-golden.npy` (AM4a) is the reference `assess_dinov3_mlx_conditioning` output, float32, `[1, 11, 1024]`, for a
32 × 48 RGB image of row-major values `(index % 251) / 250`, normalised with the ImageNet mean and std (the same input
as TripoSplat's `dino-patch-golden.npy`). The encoder is `dinov3/model.safetensors` with its 144 packed 8-bit
linears; the output is CLS + 4 registers + 6 patches after the parameter-free final layer norm (the checkpoint's affine
`norm` is not applied, as in TRELLIS.2's conditioner). `Trellis2DINOTests` requires relative RMS below 0.01. Set
`TEST_RUNNER_TRELLIS2_WEIGHTS` to an installed model folder (the one holding `dinov3/`).

The full-size check compares `cond_512`, `[1, 1029, 1024]`, for the reference car photo resized to 512² with Lanczos
(`prepare_dinov3_image_tensor`, no background removal: encoder parity only, preprocessing is AM4d). Its input
(`car-rgb-512.npy`, RGB in [0, 1]) and output (`car-cond-512.npy`) are 7 MB, so they are not committed: set
`TEST_RUNNER_TRELLIS2_DINO_REFERENCE` to a folder holding both, produced by the dump script recorded in journal 2026-867.
