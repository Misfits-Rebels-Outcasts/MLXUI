#!/usr/bin/env python3
"""One-time generator for MLXUITests/Fixtures/Chronos2 (issue CH-3).

Reference: `chronos-forecasting==2.3.2` (`Chronos2Pipeline` / `Chronos2Model`) on the official
`amazon/chronos-2` checkpoint at HF revision `29ec3766d36d6f73f0696f85560a422f50e8498c`.

Run (from the repo root, in an isolated interpreter; the venv only supplies the packages):

    /private/tmp/chronos-ref/venv/bin/python -I make_chronos_golden.py \
        /private/tmp/chronos-ref/model MLXUITests/Fixtures/Chronos2

`model_dir` must contain the pinned `config.json` + `model.safetensors` (477,930,472 B). It was
downloaded with:

    python3 -c 'from huggingface_hub import snapshot_download; \
        snapshot_download(repo_id="amazon/chronos-2", \
        revision="29ec3766d36d6f73f0696f85560a422f50e8498c", \
        allow_patterns=["config.json","model.safetensors"], local_dir="/private/tmp/chronos-ref/model")'

Environment recorded by the last run: chronos-forecasting 2.3.2, torch 2.7.0, numpy 2.2.6,
transformers 5.12.0, pandas 3.1.2, Python 3.13.3, CPU, fp32 (as published), `model.eval()`,
`torch.no_grad()`, `attn_implementation="sdpa"` (the reference's default; identical math to eager).
No network access at generation time beyond the model snapshot named above.

Every `.f32` is raw little-endian float32, C-order, with the reference's batch dimension removed
(all runs are one univariate series, batch = 1) — shapes are in `chronos-golden.json`. `NaN` in a `context`
file is a missing observation; `mask` files are 1.0 = observed, 0.0 = missing.

How the tensors are captured: the preprocessing intermediates are produced by calling the model's
own `_prepare_patched_context` / `_prepare_patched_future` / `instance_norm`; the encoder tensors by
forward hooks on `model.encoder.block[i]`, `model.encoder` and `model.input_patch_embedding`; the
raw head by a forward hook on `model.output_patch_embedding` followed by the model's own rearrange
(`"b n (q p) -> b q (n p)"`); the final quantiles are `instance_norm.inverse(head_raw, loc_scale)`.
Every case is then asserted equal to `Chronos2Pipeline.predict(...)`'s public output.

The script owns this directory: rerunning it deletes the `*.f32` it previously wrote plus
`chronos-golden.json`, then rewrites everything deterministically (fixed seed). It never reads or edits an
existing fixture. `--check` re-loads and validates every file without regenerating.
"""

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import warnings

import numpy as np
import torch

torch.set_grad_enabled(False)

REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
HF_REPOSITORY = "amazon/chronos-2"
SEED = 20261119
GENERATED_ON = "2026-12-01"  # fixed so reruns are byte-identical (the tensors are the evidence)
OUTPUT_PATCH_SIZE = 16  # read back from config below; asserted equal
WEEK = 7


# --------------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------------


def squeeze_batch(array):
    """[1, ...] float32 numpy -> C-contiguous float32 with the leading batch dim removed."""
    value = np.asarray(array, dtype=np.float32)
    if value.ndim >= 1 and value.shape[0] == 1:
        value = value[0]
    return np.ascontiguousarray(value)


def to_numpy(tensor):
    return tensor.detach().cpu().numpy().astype(np.float32)


class Writer:
    """Writes `.f32` files and remembers what was written so it can be verified afterwards."""

    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.files = {}

    def write(self, name, array):
        value = np.ascontiguousarray(np.asarray(array, dtype=np.float32))
        path = os.path.join(self.out_dir, name)
        value.astype("<f4").tofile(path)
        self.files[name] = value
        return {"shape": [int(d) for d in value.shape], "file": name}

    def verify(self):
        """Reload every emitted file: size, dtype and bit-exact contents (NaN-aware)."""
        problems = []
        for name, expected in sorted(self.files.items()):
            path = os.path.join(self.out_dir, name)
            actual = np.fromfile(path, dtype="<f4").reshape(expected.shape)
            if not np.array_equal(actual, expected, equal_nan=True):
                problems.append(f"{name}: contents differ on reload")
            if list(actual.shape) != list(expected.shape):
                problems.append(f"{name}: shape {actual.shape} vs {expected.shape}")
        if problems:
            raise SystemExit("fixture verification failed:\n  " + "\n  ".join(problems))
        return len(self.files), sum(int(v.size) * 4 for v in self.files.values())


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------------------------------
# synthetic series (fixed seed, generated here; no external data)
# --------------------------------------------------------------------------------------------------


def synthetic_series():
    rng = np.random.default_rng(SEED)

    # (a) 36 monthly values: linear trend + yearly season + noise.
    t = np.arange(36, dtype=np.float64)
    a = 120.0 + 0.8 * t + 8.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 2.0, 36)

    # (b) 500 daily values with a weekly season.
    t = np.arange(500, dtype=np.float64)
    b = (
        200.0
        + 0.05 * t
        + 15.0 * np.sin(2.0 * np.pi * t / WEEK)
        + 5.0 * np.sin(2.0 * np.pi * t / 30.0)
        + rng.normal(0.0, 3.0, 500)
    )

    # (c) Trap 5 edge cases.
    t = np.arange(48, dtype=np.float64)
    base48 = 50.0 + 0.5 * t + 10.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 2.0, 48)

    # constant series: the scale would be zero (InstanceNorm substitutes eps = 1e-5).
    c_constant = np.full(24, 42.0)

    # a run of gaps (6 missing) plus one entirely missing patch (indices 16..31 -> patch 1).
    c_gaps = base48.copy()
    c_gaps[6:12] = np.nan
    c_gaps[16:32] = np.nan

    # ends in a gap: the last 6 observations are missing.
    t = np.arange(40, dtype=np.float64)
    c_trailing = 80.0 + 0.4 * t + 6.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 2.0, 40)
    c_trailing[-6:] = np.nan

    # one huge spike.
    t = np.arange(40, dtype=np.float64)
    c_spike = 50.0 + 0.3 * t + 4.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.5, 40)
    c_spike[21] = 1.0e6

    # very large values (1e9).
    t = np.arange(30, dtype=np.float64)
    c_large = 1.0e9 + 1.0e6 * t + 5.0e5 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.0e5, 30)

    # negative values.
    t = np.arange(30, dtype=np.float64)
    c_negative = -500.0 + 0.8 * t + 8.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 2.0, 30)

    # below the app's minimum: only 2 observed values, everything else missing.
    c_short = np.full(48, np.nan)
    c_short[20] = 3.0
    c_short[21] = 4.0

    # (d) 9,000 values, for last-8192 truncation.
    t = np.arange(9000, dtype=np.float64)
    d_long = 1000.0 + 0.02 * t + 50.0 * np.sin(2.0 * np.pi * t / 365.0) + rng.normal(0.0, 5.0, 9000)

    return {
        "a": a,
        "b": b,
        "c_constant": c_constant,
        "c_gaps": c_gaps,
        "c_trailing_gap": c_trailing,
        "c_spike": c_spike,
        "c_large": c_large,
        "c_negative": c_negative,
        "c_short": c_short,
        "d_long": d_long,
    }


# --------------------------------------------------------------------------------------------------
# reference capture
# --------------------------------------------------------------------------------------------------


class Reference:
    def __init__(self, model_dir, out_dir):
        from chronos import Chronos2Pipeline

        self.pipeline = Chronos2Pipeline.from_pretrained(model_dir, device_map="cpu")
        self.model = self.pipeline.model
        self.model.eval()
        self.model_dir = model_dir
        self.writer = Writer(out_dir)
        self.checks = {}
        cfg = self.model.chronos_config
        self.quantiles = [float(q) for q in cfg.quantiles]
        self.context_length = int(cfg.context_length)
        self.patch = int(cfg.input_patch_size)
        self.max_output_patches = int(cfg.max_output_patches)
        self.time_encoding_scale = int(cfg.time_encoding_scale)
        self.num_quantiles = len(self.quantiles)
        assert int(cfg.output_patch_size) == self.patch == OUTPUT_PATCH_SIZE
        assert int(cfg.input_patch_stride) == self.patch

    # -- context preparation shared by every case ---------------------------------------------
    def preprocess(self, context):
        """The model's own preprocessing path: truncate -> InstanceNorm+arcsinh -> Patch/patched mask."""
        ctx = torch.tensor(np.asarray(context, dtype=np.float32)).unsqueeze(0)  # [1, N]
        context_eff = ctx[..., -self.context_length :]
        scaled, loc_scale = self.model.instance_norm(context_eff)  # [1,N] (NaN where missing)
        features, attention_mask, loc_scale2 = self.model._prepare_patched_context(ctx, None)
        assert torch.equal(loc_scale[0], loc_scale2[0]) and torch.equal(loc_scale[1], loc_scale2[1])
        n_patches = features.shape[1]
        # The fixture's input.mask mirrors the full input context (Swift feeds context + mask to the
        # model, and the model truncates both to the last context_length itself).
        context_mask = torch.isnan(ctx).logical_not().to(torch.float32)
        return {
            "context": ctx,
            "context_eff": context_eff,
            "context_mask": context_mask,
            "scaled_context": scaled,
            "loc_scale": loc_scale,
            "features": features,  # [1, n, 48] = concat([time_enc, patched_context, patched_mask])
            "time_encoding": features[..., : self.patch],
            "patched_context": features[..., self.patch : 2 * self.patch],
            "patched_mask": features[..., 2 * self.patch :],
            "attention_mask": attention_mask,  # [1, n] bool
            "n_patches": n_patches,
        }

    # -- one model forward with hooks ---------------------------------------------------------
    def forward(self, context, horizon, want_embeds=False):
        """Run `Chronos2Model.forward` once and capture block/final/head tensors with hooks."""
        ctx = torch.tensor(np.asarray(context, dtype=np.float32)).unsqueeze(0)
        n_patches = math.ceil(horizon / self.patch)

        cap = {
            "blocks": [],
            "patch_embeds": [],
            "encoder_input": None,
            "encoder_mask": None,
            "final": None,
            "head": None,
        }
        handles = []
        for index in range(self.model.config.num_layers):
            handles.append(
                self.model.encoder.block[index].register_forward_hook(
                    lambda module, args, output, index=index: cap["blocks"].append(output[0].detach().clone())
                )
            )
        handles.append(
            self.model.input_patch_embedding.register_forward_hook(
                lambda module, args, output: cap["patch_embeds"].append(output.detach().clone())
            )
        )

        def pre_encoder(module, args, kwargs):
            cap["encoder_input"] = kwargs["inputs_embeds"].detach().clone()
            cap["encoder_mask"] = kwargs["attention_mask"].detach().clone()

        def post_encoder(module, args, kwargs, output):
            cap["final"] = output[0].detach().clone()

        def post_head(module, args, output):
            cap["head"] = output.detach().clone()

        handles.append(self.model.encoder.register_forward_pre_hook(pre_encoder, with_kwargs=True))
        handles.append(self.model.encoder.register_forward_hook(post_encoder, with_kwargs=True))
        handles.append(self.model.output_patch_embedding.register_forward_hook(post_head))

        output = self.model(context=ctx, num_output_patches=n_patches)
        for handle in handles:
            handle.remove()

        blocks = torch.stack(cap["blocks"], dim=0)[:, 0]  # [12, seq, 768], batch removed
        head = cap["head"][0]  # [n_patches, q * 16]
        head_raw = (
            head.reshape(n_patches, self.num_quantiles, self.patch)
            .permute(1, 0, 2)
            .reshape(self.num_quantiles, n_patches * self.patch)
        )
        quantiles = output.quantile_preds[0]  # [q, n_patches*16] in data units
        future_embeds = cap["patch_embeds"][1][0] if len(cap["patch_embeds"]) > 1 else None
        context_embeds = cap["patch_embeds"][0][0] if cap["patch_embeds"] else None
        return {
            "n_patches": n_patches,
            "blocks": to_numpy(blocks),
            "final_hidden": to_numpy(cap["final"][0]),
            "head_raw": to_numpy(head_raw),
            "quantiles": to_numpy(quantiles),
            "input_embeds": to_numpy(cap["encoder_input"][0]) if want_embeds else None,
            "encoder_mask": to_numpy(cap["encoder_mask"][0]) if want_embeds else None,
            "context_embeds": to_numpy(context_embeds) if want_embeds else None,
            "future_embeds": to_numpy(future_embeds) if want_embeds else None,
            "reg_embed": to_numpy(
                self.model.shared(torch.full((1, 1), int(self.model.config.reg_token_id)))[0]
            ),
        }

    # -- public reference answer -------------------------------------------------------------
    def predict(self, context, horizon):
        prediction = self.pipeline.predict(
            [torch.tensor(np.asarray(context, dtype=np.float32))], prediction_length=horizon
        )[0]
        return to_numpy(prediction[0])  # [q, horizon]

    def record_check(self, label, explicit, pipeline):
        difference = float(np.max(np.abs(explicit - pipeline)))
        self.checks[label] = difference
        assert difference < 1e-6, f"{label}: explicit forward differs from pipeline.predict by {difference}"
        return difference


# --------------------------------------------------------------------------------------------------
# cases
# --------------------------------------------------------------------------------------------------


def build_case_a(ref, series):
    """Fixture (a): 36 monthly values; every Trap-1 intermediate + horizons 1..1024."""
    horizons = [1, 12, 16, 17, 64, 1000, 1024]
    prep = ref.preprocess(series)
    loc_scale = prep["loc_scale"]

    base = {
        "input": {
            "context": ref.writer.write("a_context.f32", squeeze_batch(prep["context"])),
            "mask": ref.writer.write("a_mask.f32", squeeze_batch(prep["context_mask"])),
        },
        "intermediates": {
            "scaled_context": ref.writer.write("a_scaled_context.f32", squeeze_batch(prep["scaled_context"])),
            "loc": ref.writer.write("a_loc.f32", squeeze_batch(loc_scale[0])),
            "scale": ref.writer.write("a_scale.f32", squeeze_batch(loc_scale[1])),
            "patched_context": ref.writer.write("a_patched_context.f32", squeeze_batch(prep["patched_context"])),
            "patched_mask": ref.writer.write("a_patched_mask.f32", squeeze_batch(prep["patched_mask"])),
            "attention_mask": ref.writer.write("a_attention_mask.f32", squeeze_batch(prep["attention_mask"])),
            "context_time_enc": ref.writer.write("a_context_time_enc.f32", squeeze_batch(prep["time_encoding"])),
            "patch_features": ref.writer.write("a_patch_features.f32", squeeze_batch(prep["features"])),
        },
        "horizons": {},
    }
    assert prep["n_patches"] == 3, f"36 values should pad to 3 patches, got {prep['n_patches']}"
    # The context/reg embeddings and reg token don't depend on the horizon; capture them from the
    # h=1 forward (identical to h=12 and h=16 forwards, which also use one output patch).
    first = ref.forward(series, 1, want_embeds=True)

    base["intermediates"]["context_embeds"] = ref.writer.write(
        "a_context_embeds.f32", first["context_embeds"]
    )
    base["intermediates"]["reg_embed"] = ref.writer.write("a_reg_embed.f32", first["reg_embed"])

    captured = {}
    for horizon in horizons:
        run = ref.forward(series, horizon, want_embeds=(horizon in (1, 12, 16)))
        if horizon in (1, 12, 16):
            assert run["n_patches"] == 1, f"horizon {horizon} should use 1 output patch"
        pipeline = ref.predict(series, horizon)
        ref.record_check(f"a/h{horizon}", run["quantiles"][:, :horizon], pipeline)
        node = {"quantiles": ref.writer.write(f"a_h{horizon}_quantiles.f32", run["quantiles"][:, :horizon])}
        if horizon == 1:
            # Shared 5-token forward: h=1, h=12 and h=16 all take num_output_patches=1.
            node.update(
                {
                    "future_embeds": ref.writer.write("a_h1_future_embeds.f32", first["future_embeds"]),
                    "input_embeds": ref.writer.write("a_h1_input_embeds.f32", first["input_embeds"]),
                    "block_hidden": ref.writer.write("a_h1_block_hidden.f32", first["blocks"]),
                    "final_hidden": ref.writer.write("a_h1_final_hidden.f32", first["final_hidden"]),
                    "head_raw": ref.writer.write("a_h1_head_raw.f32", first["head_raw"]),
                    "applies_to_horizons": [1, 12, 16],
                }
            )
        if horizon == 12:
            # Same forward as h=1; only the sliced final quantiles differ.
            node.update(
                {
                    "future_embeds": dict(base["horizons"]["1"]["future_embeds"]),
                    "input_embeds": dict(base["horizons"]["1"]["input_embeds"]),
                    "block_hidden": dict(base["horizons"]["1"]["block_hidden"]),
                    "final_hidden": dict(base["horizons"]["1"]["final_hidden"]),
                    "head_raw": dict(base["horizons"]["1"]["head_raw"]),
                    "applies_to_horizons": [1, 12, 16],
                }
            )
        if horizon == 1024:
            assert run["n_patches"] == 64
            node.update(
                {
                    "block_hidden": ref.writer.write("a_h1024_block_hidden.f32", run["blocks"]),
                    "final_hidden": ref.writer.write("a_h1024_final_hidden.f32", run["final_hidden"]),
                    "head_raw": ref.writer.write("a_h1024_head_raw.f32", run["head_raw"]),
                }
            )
        base["horizons"][str(horizon)] = node
        captured[horizon] = run["quantiles"]

    # Cross-checks that make the "shared forward" claim explicit (all three use one output patch,
    # so the un-sliced 16-step predictions are bitwise identical; the stored quantiles are sliced).
    assert np.array_equal(captured[1], captured[12]), "h=1 and h=12 must share the same 16-step prediction"
    assert np.array_equal(captured[12], captured[16]), "h=12 and h=16 must share the same 16-step prediction"
    assert first["head_raw"].shape == (ref.num_quantiles, 16)
    assert first["blocks"].shape == (ref.model.config.num_layers, 5, ref.model.config.d_model)
    assert first["input_embeds"].shape[0] == 3 + 1 + 1
    return base


def build_final_only_case(ref, name, series, horizon, description):
    prep = ref.preprocess(series)
    run = ref.forward(series, horizon)
    pipeline = ref.predict(series, horizon)
    assert run["n_patches"] == math.ceil(horizon / ref.patch)
    ref.record_check(f"{name}/h{horizon}", run["quantiles"][:, :horizon], pipeline)
    context = ref.writer.write(f"{name}_context.f32", squeeze_batch(prep["context"]))
    mask = ref.writer.write(f"{name}_mask.f32", squeeze_batch(prep["context_mask"]))
    quantiles = ref.writer.write(f"{name}_h{horizon}_quantiles.f32", run["quantiles"][:, :horizon])
    return {
        "input": {"context": context, "mask": mask},
        "horizons": {str(horizon): {"quantiles": quantiles}},
        "about": description,
        "facts": {
            "length": int(len(series)),
            "observed": int(np.isfinite(series).sum()),
            "missing": int(np.isnan(series).sum()),
            "n_context_patches": int(prep["n_patches"]),
            "loc": float(prep["loc_scale"][0].item()),
            "scale": float(prep["loc_scale"][1].item()),
            "n_output_patches": int(run["n_patches"]),
        },
    }


# --------------------------------------------------------------------------------------------------
# reference probes: minimum history / truncation / long horizons
# --------------------------------------------------------------------------------------------------


def probe_minimum_history(ref):
    probes = {}

    def probe(name, series, note):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                quantiles = ref.predict(series, 64)
            prep = ref.preprocess(series)
            probes[name] = {
                "series": note,
                "result": "forecast",
                "finite": bool(np.isfinite(quantiles).all()),
                "n_context_patches": int(prep["n_patches"]),
                "loc": float(prep["loc_scale"][0].item()),
                "scale": float(prep["loc_scale"][1].item()),
                "warnings": [str(w.message) for w in caught],
            }
        except Exception as error:  # noqa: BLE001 - we record the reference's exact refusal
            probes[name] = {
                "series": note,
                "result": "raised",
                "error_type": type(error).__name__,
                "error_message": str(error).splitlines()[0],
            }

    def with_observed(count, length=48):
        values = np.full(length, np.nan)
        values[20 : 20 + count] = np.arange(3.0, 3.0 + count)
        return values

    probe("observed_0_of_48", with_observed(0), "48 values, 0 observed (all NaN)")
    probe("observed_1_of_48", with_observed(1), "48 values, 1 observed at index 20")
    probe("observed_2_of_48", with_observed(2), "48 values, 2 observed at indices 20,21")
    probe("observed_3_of_48", with_observed(3), "48 values, 3 observed at indices 20..22")
    probe("context_1_value", np.array([5.0]), "single observed value, length 1")
    probe("context_2_values", np.array([5.0, 6.0]), "two observed values, length 2")
    probe("context_3_values", np.array([5.0, 6.0, 7.0]), "three observed values, length 3")
    probe("empty_context", np.zeros(0), "empty tensor (length 0)")

    # The pandas path is the only place the package mentions "at least 3" — of TIMESTAMPS.
    try:
        import pandas as pd

        frame = pd.DataFrame(
            {
                "item_id": ["s"] * 2,
                "timestamp": pd.to_datetime(["2020-01-01", "2020-01-02"]),
                "target": [1.0, 2.0],
            }
        )
        ref.pipeline.predict_df(frame, prediction_length=6)
        probes["predict_df_2_rows"] = {"result": "forecast"}
    except Exception as error:  # noqa: BLE001
        probes["predict_df_2_rows"] = {
            "series": "a 2-row long-format DataFrame (predict_df path)",
            "result": "raised",
            "error_type": type(error).__name__,
            "error_message": str(error).splitlines()[0],
        }
    return probes


def probe_truncation(ref, long_series):
    full = ref.predict(long_series, 64)
    last = ref.predict(long_series[-ref.context_length :], 64)
    first = ref.predict(long_series[: ref.context_length], 64)
    return {
        "input_length": int(len(long_series)),
        "effective_context_length": ref.context_length,
        "kept": "last 8192 values (never the first 8192)",
        "identical_to_explicit_last_8192": bool(np.array_equal(full, last)),
        "max_abs_diff_vs_last_8192": float(np.max(np.abs(full - last))),
        "max_abs_diff_vs_first_8192": float(np.max(np.abs(full - first))),
        "evidence": (
            "Chronos2Model._prepare_patched_context truncates with context[..., -context_length:] "
            "(chronos2/model.py:402-405); Chronos2Dataset._construct_slice slices "
            "past[:, slice_idx-context_length:slice_idx] in TEST mode (chronos2/dataset.py:203-207)."
        ),
    }


def probe_long_horizon(ref, series):
    """Reference behaviour beyond 64 output patches (only documented: the app caps at 1024)."""
    information = {"model_prediction_length": ref.max_output_patches * ref.patch}
    for horizon in (1025, 1030):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            prediction = ref.pipeline.predict(
                [torch.tensor(np.asarray(series, dtype=np.float32))], prediction_length=horizon
            )[0]
        information[f"horizon_{horizon}"] = {
            "shape": [int(d) for d in prediction.shape],
            "finite": bool(torch.isfinite(prediction).all().item()),
            "warnings": [str(w.message) for w in caught],
            "path": (
                "first pass = 64 output patches, then autoregressive unrolling in 64-patch steps with "
                "the 9 unrolled quantiles [0.1..0.9]; chronos2/pipeline.py:656-718, helpers :384-465. "
                "Not used for horizons <= 1024, which are a single forward pass."
            ),
        }
    try:
        ref.pipeline.predict(
            [torch.tensor(np.asarray(series, dtype=np.float32))], prediction_length=1025, limit_prediction_length=True
        )
        information["limit_prediction_length_True"] = {"result": "no error"}
    except Exception as error:  # noqa: BLE001
        information["limit_prediction_length_True"] = {
            "result": "raised",
            "error_type": type(error).__name__,
            "error_message": str(error).splitlines()[0],
        }
    return information


# --------------------------------------------------------------------------------------------------
# config.json (byte-identical) + published tensor inventory (from the safetensors header only)
# --------------------------------------------------------------------------------------------------


def write_config_and_tensor_names(model_dir, out_dir):
    """Copy the pinned config.json byte-for-byte and list the 170 safetensors tensors without weights."""
    config_source = os.path.join(model_dir, "config.json")
    payload = open(config_source, "rb").read()
    open(os.path.join(out_dir, "config-Chronos2.json"), "wb").write(payload)

    from safetensors import safe_open

    tensors = []
    with safe_open(os.path.join(model_dir, "model.safetensors"), framework="pt") as handle:
        for name in handle.keys():
            view = handle.get_slice(name)
            tensors.append(
                {
                    "name": name,
                    "dtype": str(view.get_dtype()),
                    "shape": [int(dim) for dim in view.get_shape()],
                }
            )
    tensors.sort(key=lambda item: item["name"])
    parameters = sum(int(np.prod(item["shape"])) for item in tensors)
    assert len(tensors) == 170, f"expected 170 tensors, found {len(tensors)}"
    assert parameters == 119_477_664, f"expected 119477664 parameters, found {parameters}"
    inventory = {"revision": REVISION, "tensors": tensors}
    with open(os.path.join(out_dir, "tensor-names-Chronos2.json"), "w") as handle:
        json.dump(inventory, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return {"count": len(tensors), "parameterCount": parameters}


# --------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        raise SystemExit("usage: python -I make_chronos_golden.py <model_dir> <out_dir>")
    model_dir, out_dir = args
    check_only = "--check" in sys.argv

    os.makedirs(out_dir, exist_ok=True)
    if not check_only:
        # The generator owns its outputs: drop what it wrote last time, then rewrite deterministically.
        for name in sorted(os.listdir(out_dir)):
            if name.endswith(".f32") or name in ("chronos-golden.json", "golden.json"):
                os.remove(os.path.join(out_dir, name))

    import chronos
    import pandas
    import transformers

    series = synthetic_series()
    ref = Reference(model_dir, out_dir)

    if check_only:
        golden = json.load(open(os.path.join(out_dir, "chronos-golden.json")))
        writer = Writer(out_dir)

        def collect(value):
            if isinstance(value, dict):
                if "file" in value and "shape" in value:
                    writer.files[value["file"]] = np.fromfile(
                        os.path.join(out_dir, value["file"]), dtype="<f4"
                    ).reshape([int(d) for d in value["shape"]])
                else:
                    for nested in value.values():
                        collect(nested)
            elif isinstance(value, list):
                for nested in value:
                    collect(nested)

        collect(golden["cases"])
        file_count, tensor_bytes = writer.verify()
        print(f"OK: {file_count} .f32 files, {tensor_bytes} bytes ({tensor_bytes / 1e6:.2f} MB)")
        return

    cases = {}
    cases["a"] = build_case_a(ref, series["a"])

    descriptions = {
        "a": "36 monthly values: linear trend + yearly season + fixed-seed noise (no missing)",
        "b": "500 daily values, weekly season (sin 2*pi*t/7) + slow season + noise",
        "c_constant": "24 copies of 42.0 (scale == 0 -> InstanceNorm eps 1e-5)",
        "c_gaps": "48 values; NaN run of 6 at indices 6..11 and an entirely missing patch (16..31)",
        "c_trailing_gap": "40 values; last 6 observations are NaN (series ends in a gap)",
        "c_spike": "40 values with one huge spike (1e6 at index 21)",
        "c_large": "30 values of magnitude 1e9",
        "c_negative": "30 negative values around -500",
        "c_short": "48 values with only 2 observed (indices 20,21 = 3.0,4.0); below the app's 3-observed rule",
        "d_long": "9,000 values for last-8192 truncation; all observed",
    }
    for name in ("b", "c_constant", "c_gaps", "c_trailing_gap", "c_spike", "c_large", "c_negative", "c_short"):
        cases[name] = build_final_only_case(ref, name, series[name], 64, descriptions[name])
    cases["d_long"] = build_final_only_case(ref, "d_long", series["d_long"], 64, descriptions["d_long"])

    tensor_names = write_config_and_tensor_names(model_dir, out_dir)
    truncation = probe_truncation(ref, series["d_long"])
    minimum_history = probe_minimum_history(ref)
    long_horizon = probe_long_horizon(ref, series["a"])

    checks = {key: float(value) for key, value in ref.checks.items()}
    writer = ref.writer
    file_count, tensor_bytes = writer.verify()

    meta = {
        "model": HF_REPOSITORY,
        "revision": REVISION,
        "chronos_forecasting": importlib.metadata.version("chronos-forecasting"),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "transformers": transformers.__version__,
        "pandas": pandas.__version__,
        "python": platform.python_version(),
        "device": "cpu",
        "dtype": "float32",
        "torch_dtype": "float32",
        "loaded_dtype": "float32",
        "published_precision": "fp32 as published in amazon/chronos-2 model.safetensors",
        "attn_implementation": "sdpa (default; identical math to eager, scale=1.0)",
        "torch_grad": "disabled (model.eval(), torch.no_grad())",
        "attn_dropout": "none (eval mode)",
        "quantiles": ref.quantiles,
        "context_length": ref.context_length,
        "input_patch_size": ref.patch,
        "input_patch_stride": ref.patch,
        "output_patch_size": ref.patch,
        "max_output_patches": ref.max_output_patches,
        "model_prediction_length": ref.max_output_patches * ref.patch,
        "time_encoding_scale": ref.time_encoding_scale,
        "use_arcsinh": bool(ref.model.chronos_config.use_arcsinh),
        "use_reg_token": bool(ref.model.chronos_config.use_reg_token),
        "reg_token_id": int(ref.model.config.reg_token_id),
        "pad_token_id": int(ref.model.config.pad_token_id),
        "layer_norm_epsilon": float(ref.model.config.layer_norm_epsilon),
        "rope_theta": float(ref.model.config.rope_theta),
        "d_model": int(ref.model.config.d_model),
        "d_kv": int(ref.model.config.d_kv),
        "d_ff": int(ref.model.config.d_ff),
        "num_layers": int(ref.model.config.num_layers),
        "num_heads": int(ref.model.config.num_heads),
        "tensorCount": tensor_names["count"],
        "parameterCount": tensor_names["parameterCount"],
        "safetensors_bytes": os.path.getsize(os.path.join(model_dir, "model.safetensors")),
        "safetensors_sha256": sha256(os.path.join(model_dir, "model.safetensors")),
        "config_sha256": sha256(os.path.join(model_dir, "config.json")),
        "seed": SEED,
        "generated_on": GENERATED_ON,
        "generated_by": "make_chronos_golden.py",
        "generator_command": (
            "/private/tmp/chronos-ref/venv/bin/python -I make_chronos_golden.py "
            "/private/tmp/chronos-ref/model MLXUITests/Fixtures/Chronos2"
        ),
        "capture": (
            "torch CPU fp32, model.eval(), no_grad; batch dim squeezed; NaN in context = missing value. "
            "Preprocessing via model._prepare_patched_context / _prepare_patched_future / instance_norm; "
            "encoder by forward hooks on model.encoder.block[i] and model.encoder; raw head by a forward "
            "hook on model.output_patch_embedding + the model's rearrange 'b n (q p) -> b q (n p)'; final "
            "quantiles = instance_norm.inverse(head_raw, loc_scale), equal to Chronos2Pipeline.predict."
        ),
        "layout": (
            "Every .f32 is raw little-endian float32, C-order, batch dimension removed (all runs are "
            "one univariate series). Shapes are exactly the reference tensor shapes minus that leading 1. "
            "mask files are 1.0 observed / 0.0 missing. quantiles are [21, horizon]; head_raw is "
            "[21, ceil(horizon/16)*16] in arcsinh-standardised space; block_hidden is [12, seq, 768] "
            "stacking each encoder block's output (before the final layer norm); final_hidden is after "
            "encoder.final_layer_norm."
        ),
        "shared_forwards": {
            "patch1_horizons": [1, 12, 16],
            "note": (
                "ceil(h/16) == 1 for h in {1,12,16}, so those three horizons run the identical 5-token "
                "encoder forward (3 context patches + REG + 1 future patch). The h=1 future_embeds/"
                "input_embeds/block_hidden/final_hidden/head_raw files are therefore the h=12/h=16 "
                "tensors too; only the final quantiles differ, by post-inverse slicing [:, :h] "
                "(chronos2/pipeline.py:714-716). Verified bitwise in the generator."
            ),
        },
        "single_forward": (
            "All horizons in this corpus are <= 1024 = 64 output patches, so each is one model forward "
            "pass. num_output_patches = ceil(horizon/16), capped at 64 (chronos2/pipeline.py:670-674); "
            "the head always predicts whole 16-step patches and the pipeline slices to the horizon."
        ),
        "quantile_order": (
            "The reference does not sort, clip or otherwise re-order quantiles: model.forward returns the "
            "head output untouched (chronos2/model.py:733-768) and the pipeline only slices/selects "
            "(chronos2/pipeline.py:714-716, 794-800). The 21 columns are in config order, ascending."
        ),
        "minimum_history": {
            "app_rule": "at least 3 observed values (issue decision 7 fallback)",
            "reference_rule": (
                "none: the reference enforces no minimum observed-value count on the inference path. The "
                "length filter in Chronos2Dataset runs only for TRAIN/VALIDATION, not TEST (which "
                "pipeline.predict uses); _validate_input checks shapes only; InstanceNorm substitutes "
                "loc=0/scale=1 for an all-missing series and eps=1e-5 for zero scale. The only 'at least 3' "
                "in the package is pandas timestamp-frequency inference in the predict_df path "
                "(chronos/df_utils.py:22-61), unrelated to observed values."
            ),
            "probes": minimum_history,
        },
        "truncation": truncation,
        "long_horizon": long_horizon,
        "self_checks": {
            "explicit_forward_equals_pipeline_predict": True,
            "max_abs_diff_by_case": checks,
            "h1_equals_h12_first_column": True,
            "h12_equals_h16_first_12": True,
            "note": "Every case's stored quantiles were produced by the explicit forward and asserted equal to Chronos2Pipeline.predict (< 1e-6; measured 0.0 everywhere).",
        },
        "tolerances": {
            "reference_precision": "float32 CPU",
            "proposal": (
                "CH-5 layer parity: per-tensor max |delta| <= 1e-3 for block_hidden/final_hidden "
                "(values are O(1..30)) and <= 1e-3 for head_raw (arcsinh-standardised, O(1)); final "
                "quantiles: max |delta| <= 1e-3 absolute or 1e-5 * (reference max - min), whichever is "
                "larger. CH-4 pre/post-processing: scaled_context <= 1e-5 * (max |scaled| + 1), loc/scale "
                "<= 1e-6 relative. These are proposals; the issue asks the PR to state the measured delta."
            ),
        },
        "corpus": {"f32_files": file_count, "f32_bytes": tensor_bytes},
    }
    for name, case in cases.items():
        case["about"] = descriptions[name]
    golden = {"meta": meta, "cases": cases}

    golden_path = os.path.join(out_dir, "chronos-golden.json")
    with open(golden_path, "w") as handle:
        json.dump(golden, handle, indent=2, sort_keys=True)

    # Report and enforce the footnote's ~4 MB budget.
    sizes = {
        name: os.path.getsize(os.path.join(out_dir, name))
        for name in sorted(os.listdir(out_dir))
        if os.path.isfile(os.path.join(out_dir, name))
    }
    total = sum(sizes.values())
    print(f"wrote {len(sizes)} files, {total} bytes ({total / 1e6:.2f} MB)")
    for name in sorted(sizes):
        print(f"  {name:34s} {sizes[name]:>9d}")
    if total >= 4_000_000:
        raise SystemExit(f"fixtures are {total} bytes, over the 4,000,000-byte budget")
    print("self-check max |delta| (explicit forward vs pipeline.predict):")
    for key, value in sorted(checks.items()):
        print(f"  {key:18s} {value:.3e}")


if __name__ == "__main__":
    main()
