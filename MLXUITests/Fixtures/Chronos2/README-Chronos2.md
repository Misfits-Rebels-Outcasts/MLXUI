# Chronos-2 parity fixtures (CH-3)

Generated **once** (2026-12-01) by `make_chronos_golden.py` from the Python reference
`chronos-forecasting==2.3.2` (`Chronos2Pipeline` / `Chronos2Model`) on the official
`amazon/chronos-2` checkpoint at HF revision `29ec3766d36d6f73f0696f85560a422f50e8498c`.

**Never edit these to make a change pass**: a mismatch is a `SPEC_QUESTIONS.md` entry, or a bug in
`MLXUI/Modules/Chronos2/`. The generator rewrites this folder deterministically; reruns are
byte-identical (verified). Seeds: `20261119`.

```
python3 -m venv --system-site-packages ...   # or reuse a system torch
# install (no torch reinstall): chronos-forecasting==2.3.2 accelerate einops pandas python-dateutil psutil tzdata
/private/tmp/chronos-ref/venv/bin/python -I make_chronos_golden.py \
    /private/tmp/chronos-ref/model MLXUITests/Fixtures/Chronos2
```

`model_dir` must hold the pinned `config.json` + `model.safetensors` (477,930,472 B,
sha256 `ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42`; config.json sha256
`ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031`), downloaded with
`huggingface_hub.snapshot_download(repo_id="amazon/chronos-2", revision="29ec…", allow_patterns=["config.json","model.safetensors"])`.
The exact command is in the generator's docstring. The generator makes no other network access and
does not read the repo.

Recorded environment: **chronos-forecasting 2.3.2, torch 2.7.0, numpy 2.2.6, transformers 5.12.0,
pandas 3.1.2, Python 3.13.3**, CPU, **fp32 as published** (`torch_dtype: "float32"`, no precision
conversion, no autocast), `model.eval()`, `torch.no_grad()`, `attn_implementation = "sdpa"` (the
reference default; same math as eager — `scale=1.0`). Two runs produce byte-identical `.f32` files
and an identical `chronos-golden.json`.

## File names (flat bundle — suffixed on purpose)

`MLXUITests/Fixtures/**` is added to the test target by a file-system-synchronized group and is
copied **flat** into `MLXUITests.xctest/Contents/Resources`. Same-named files anywhere under
`Fixtures/` are a build error ("Multiple commands produce …"), so every generic name here is
suffixed and was de-duplicated with
`find MLXUITests/Fixtures -type f | sed 's|.*/||' | sort | uniq -d` (empty):

| file | why |
|---|---|
| `chronos-golden.json` | `Fixtures/RIFE/golden.json` already exists (this is why DepthAnything ships `depth-golden.json`) |
| `README-Chronos2.md` | `Fixtures/RIFE/README.md` already exists |
| `config-Chronos2.json` | byte-identical copy of the pinned `amazon/chronos-2/config.json` (1,067 B) for CH-5's config decoder; provenance: the revision above |
| `tensor-names-Chronos2.json` | the 170 published `model.safetensors` tensor names/dtypes/shapes, sorted, read from the safetensors **header only** (no weights); lets the strict-loader key test run without a 478 MB download — `{"revision": "...", "tensors":[{"name","dtype":"F32","shape"}]}` |
| `repo-files-Chronos2.json` | **not CH-3**: the CH-2 HF file-list fixture, authored by the catalog work |

All `.f32` basenames are unique.

## Layout conventions

Every `.f32` is raw **little-endian float32, C-order**, with the reference's **batch dimension
removed** (all runs are one univariate series, batch = 1): a node's `shape` is exactly the tensors'
shape including that squeeze, e.g. the reference's `[1, 5, 768]` block hidden is `[5, 768]`. The
reference tensor layouts the Swift side must reproduce:

| node | shape | reference tensor |
|---|---|---|
| `input.context` | `[L]` | `[1, L]` context, **NaN = missing observation** |
| `input.mask` | `[L]` | `[1, L]` observation mask, 1.0 observed / 0.0 missing (same length as `context`, even for the 9,000-value case) |
| `intermediates.scaled_context` | `[L]` | `[1, L]` after `InstanceNorm` + `arcsinh` (NaN at missing) |
| `intermediates.loc`, `scale` | `[1]` | `[1, 1]` |
| `intermediates.patched_context` | `[n_patches, 16]` | patch values after zeroing where the patch mask is 0 |
| `intermediates.patched_mask` | `[n_patches, 16]` | patched observation mask |
| `intermediates.attention_mask` | `[n_patches]` | patch-level time-attention mask (1.0 = patch has ≥1 observed) |
| `intermediates.context_time_enc` | `[n_patches, 16]` | context time encoding |
| `intermediates.patch_features` | `[n_patches, 48]` | `cat([time_enc, patched_context, patched_mask], -1)` — the exact input to `input_patch_embedding` |
| `intermediates.context_embeds` | `[n_patches, 768]` | `input_patch_embedding(patch_features)` |
| `intermediates.reg_embed` | `[1, 768]` | `shared.weight[reg_token_id]` |
| `horizons.*.future_embeds` | `[n_output_patches, 768]` | `input_patch_embedding(future patch features)` |
| `horizons.*.input_embeds` | `[3+n_output_patches, 768]` | `cat([context_embeds, reg_embed, future_embeds], dim=0)` — the encoder input (h=1 only) |
| `horizons.*.block_hidden` | `[12, seq, 768]` | output of each `encoder.block[i]`, **before** `encoder.final_layer_norm` |
| `horizons.*.final_hidden` | `[seq, 768]` | after `encoder.final_layer_norm` (≠ `block_hidden[11]`) |
| `horizons.*.head_raw` | `[21, n_output_patches*16]` | `output_patch_embedding` output rearranged `(q, p)`, **before** `instance_norm.inverse` (arcsinh-standardised space) |
| `horizons.*.quantiles` | `[21, h]` | final quantiles in data units: `sinh(head_raw)*scale + loc`, sliced to `h` |

`seq = n_patches + 1 (REG) + n_output_patches`. `n_output_patches = ceil(h/16)`, capped at 64.
`head_raw` keeps all whole-patch columns (`ceil(h/16)*16`); `quantiles` is the reference's
`[..., :horizon]` slice. All masks are float32 1.0/0.0. Exact NaN bit patterns are irrelevant; the
mask file is authoritative.

## Cases

| case | series | purpose |
|---|---|---|
| `a` | 36 monthly values: `120+0.8t+8·sin(2πt/12)+N(0,2)`, no missing | the full Trap-1 layer-by-layer corpus |
| `b` | 500 daily values: weekly season `sin(2πt/7)` + 30-day season + noise | "normal" daily series at horizon 64 |
| `c_constant` | 24 × `42.0` | scale would be zero → `eps = 1e-5` |
| `c_gaps` | 48 values, NaN run of 6 at 6–11 **and** an entirely missing patch (16–31) | gap arithmetic, fully-masked patch |
| `c_trailing_gap` | 40 values, last 6 observations NaN | series that ends in a gap |
| `c_spike` | 40 values, one huge spike `1e6` at index 21 | outlier robustness |
| `c_large` | 30 values of magnitude `~1e9` | large-value stability |
| `c_negative` | 30 negative values (`~-500`) | sign handling |
| `c_short` | 48 values with only 2 observed (indices 20,21 = 3.0,4.0) | "below minimum" case — see below |
| `d_long` | 9,000 values, all observed | last-8192 truncation — see below |

Every case has `input.context` + `input.mask`; every case's `horizons.64.quantiles` is `[21,64]`.
`b` and all `c_*` also carry case-level `about`/`facts` (length, observed, missing,
`n_context_patches`, `loc`, `scale`, `n_output_patches`).

### (a) — the 36-value series

36 values → left-padded with NaNs to **3 context patches** (48 steps; the first 12 slots are padding
and the observation mask is 0 there). 7 horizons:

| horizon | output patches | forward | stored |
|---|---|---|---|
| 1 | 1 | 5-token seq (`3 ctx + REG + 1 future`) | shared capture + `quantiles [21,1]` |
| 12 | 1 | **identical** 5-token seq | same shared capture + `quantiles [21,12]` |
| 16 | 1 | **identical** 5-token seq | `quantiles [21,16]` |
| 17 | 2 | 6-token seq | `quantiles [21,17]` |
| 64 | 4 | 8-token seq | `quantiles [21,64]` |
| 1000 | 63 | 67-token seq | `quantiles [21,1000]` |
| 1024 | 64 | 68-token seq | `block_hidden [12,68,768]`, `final_hidden [68,768]`, `head_raw [21,1024]`, `quantiles [21,1024]` |

h=16 ⇒ 1 output patch and h=17 ⇒ 2 (the issue's Trap 4 boundary; asserted by the generator).
**h = 1, 12 and 16 share one bitwise-identical forward** (`ceil(h/16) = 1`, same 16-step
prediction; only the final slice differs). The shared node set is reachable from **both**
`cases.a.horizons.1.*` and `cases.a.horizons.12.*` with the same `file`/`shape` (each carries
`"applies_to_horizons": [1,12,16]`); `cases.a.horizons.16` only has `quantiles`, as do 17/64/1000.
The generator asserts `inverse(head_raw)[:, :1] == quantiles(h=1)`,
`inverse(head_raw)[:, :12] == quantiles(h=12)`.

Capture method, exactly: preprocessing via the model's own
`_prepare_patched_context` / `_prepare_patched_future` / `instance_norm` (same code path as forward);
`context_embeds` / `future_embeds` / `input_embeds` and `block_hidden`/`final_hidden` via forward
hooks on `model.input_patch_embedding`, `model.encoder.block[i]` and `model.encoder`; `head_raw` via a
forward hook on `model.output_patch_embedding` then the model's own rearrange
(`"b n (q p) -> b q (n p)"`); `quantiles` = `instance_norm.inverse(head_raw, loc_scale)`. Every
case/horizon is asserted **exactly equal (max |Δ| = 0.0)** to
`Chronos2Pipeline.predict([1-D tensor], prediction_length=h)`'s public output.

## Reference facts recorded by this corpus

### Minimum history — the reference enforces **none**

`c_short` runs: `Chronos2Pipeline.predict` returns a finite `[21,64]` forecast for a series with only
2 observed values (and the generator's probes show 0 observed and 1 observed also run); there is no
inference-time minimum observed-value count anywhere in the reference. The app's **3 observed
values** (issue decision 7 fallback) is therefore the app's own rule. Verbatim probe results are in
`meta.minimum_history.probes`:
`observed_0_of_48` → forecast, `loc=0.0, scale=1.0` (the `nan_to_num` fallbacks);
`observed_1_of_48` → `loc=3.0, scale=1e-5`; `observed_2_of_48` → `loc=3.5, scale=0.5`; an empty
tensor raises `RuntimeError: cannot reshape tensor of 0 elements into shape [-1, 0] …`. The only
"at least 3" in the package is pandas **timestamp**-frequency inference in the `predict_df` path
(`chronos/df_utils.py`), whose error text is recorded as
`"Could not infer frequency: no time series has at least 3 regularly-spaced observations. Please provide an explicit \`freq\`."`

### Truncation — last 8,192, verified

`d_long` is passed as all **9,000** values (its mask is 9,000 long too). `meta.truncation` records the
evidence: the reference's `predict(9,000)` output is **identical** (max |Δ| = 0.0) to
`predict(last 8,192)`, and differs from `predict(first 8,192)` by max |Δ| = **43.71**. Code:
`Chronos2Model._prepare_patched_context` (`chronos2/model.py:402-405`) and
`Chronos2Dataset._construct_slice` (`dataset.py:203-207`). The model uses 512 context patches.

### Quantile ordering — no sort, no clip

The 21 columns are the model's configuration order (ascending,
`0.01, 0.05, 0.10 … 0.90, 0.95, 0.99`). The reference returns the raw head output after the
element-wise inverse transform; nothing sorts, clips or enforces monotonicity
(`chronos2/model.py:733-768`, `pipeline.py:714-716, 794-800`). The app may present a requested subset
in a requested order; it must not reorder the model's values.

### Horizons beyond 1,024 (documented, not part of this corpus)

Horizon > 64 output patches warns and rolls forward autoregressively in 64-patch steps using 9
unrolled quantiles (`chronos2/pipeline.py:656-718`, helpers `:384-465`); `limit_prediction_length=True`
raises instead. The app v1 caps at 1,024 = one forward pass, so no fixture uses this. Recorded in
`meta.long_horizon`.

## Config facts (golden meta repeats them)

`context_length = 8192`; `input_patch_size = input_patch_stride = output_patch_size = 16`;
`max_output_patches = 64` (⇒ max horizon 1024); `time_encoding_scale = 8192`; `use_arcsinh = true`;
`use_reg_token = true`; 21 quantiles; `d_model = 768`, `d_kv = 64`, `d_ff = 3072`, 12 layers, 12
heads, ReLU FF, `layer_norm_epsilon = 1e-6` (T5 RMS-style), `rope_theta = 10000`; 170 tensors /
119,477,664 fp32 parameters (`meta.tensorCount` / `meta.parameterCount`;
`tensor-names-Chronos2.json` lists them).

## Tolerances (proposal — the PR must state the measured |Δ|)

Reference is fp32 CPU; MLX is fp32. Suggested gates: per-tensor max |Δ| ≤ **1e-3** for
`block_hidden` / `final_hidden` / `head_raw`; final `quantiles` max |Δ| ≤ **1e-3** absolute or
**1e-5 × (reference max − min)**, whichever is larger; CH-4 preprocessing: `scaled_context` ≤
1e-5 × (max |scaled| + 1), `loc`/`scale` ≤ 1e-6 relative. These are proposals, recorded in
`meta.tolerances`; they are not part of the fixture contract.

## Files

54 `.f32` files, 3,340,732 B of tensors; this folder including the generator, README and JSON is
about **3.45 MB** (under the issue's ~4 MB cap). Highlights: `a_h1024_block_hidden.f32`
(2,506,752 B, the largest), `a_h1_block_hidden.f32` (184,320 B, shared by h=1/12/16),
`a_h1024_final_hidden.f32` (208,896 B), the `*_h64_quantiles.f32` at 5,376 B each,
`chronos-golden.json` (~23 KB) and `tensor-names-Chronos2.json` (~24 KB). The complete per-file list
with shapes is `chronos-golden.json`.
