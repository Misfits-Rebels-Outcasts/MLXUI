# mc6_planner.json (sha256 c95b5ada7938b84e49aecb00c2e39a38a2585f9cadd06575bd9da2aea8d47d3b)

Reference data for the ACE-Step planner's text side and token rules (`MLXUI/Modules/AceStep/AceStepPlannerText.swift`, `AceStepPlannerConstraints.swift`; tests in `MLXUITests/AceStepPlannerRulesTests.swift`). Do not edit; regenerate with `dump_planner_fsm.py`.

- Made by `dump_planner_fsm.py` (this folder) in the pinned upstream venv: the real `MetadataConstrainedLogitsProcessor`, `LLMHandler` prompt builders, `parse_lm_output` and `_format_metadata_as_cot` (PyYAML 6.0.3) of `ace-step/ACE-Step-1.5` @ `ca1e85fe9430179831e6bc6be790c332190a3866`, with the tokenizer of `ACE-Step/acestep-5Hz-lm-0.6B` @ `148d8ea0225bdab342ee1ae3a354275ccd60ca80`. No weights are read.
- `encode` / `decode`: every tokenizer call the cases need, so the tests run without the 24 MB tokenizer.
- `runs`: the processor driven by scripted scores (-1e-4 x id, 10 at the wanted token), one row per step: state, wanted token, chosen token, number of allowed tokens, the allowed ids when 64 or fewer. `codes_10s`: the code phase's allowed count, lowest and highest id per step.
- `yaml`: metadata and the plan text upstream writes for it. `parses`: planner output and the metadata upstream reads from it. `prompts`: both phases' prompts and the unconditional one, with ids.

# mc6_detok_tiny.safetensors (sha256 60cc9638f00e25c21479b1aece9809250d937a31620d60b3eba89133897db43a)

Reference data for the codes-to-latents step (`MLXUI/Modules/AceStep/AceStepDetokenizer.swift`, tests in `MLXUITests/AceStepDetokenizerTests.swift`). Do not edit; regenerate with `dump_detok_tiny.py`.

- Made by `dump_detok_tiny.py` (this folder): upstream's real remote-code class `AudioTokenDetokenizer` from `ACE-Step/Ace-Step1.5` @ `19671f406d603126926c1b7e2adc169acbcade22` and `vector_quantize_pytorch.ResidualFSQ`, with a TINY config (hidden 32, 4 heads / 2 kv, 2 layers; JSON in the file's metadata), seeded random weights (seed 1234), fp32 CPU, eager attention. Weights keep the turbo file's names under `w.`.
- `in.codes` are the 14 codes at the edges of every level of [8,8,8,5,5,5]; `out.codes` their FSQ values, `out.quantized` after `project_out`, `out.latents` the detokenizer's result.
