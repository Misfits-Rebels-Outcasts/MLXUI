# Fixtures/Fara: provenance

Small files that stand in for the 5.16 GB checkpoint, so the prompt tests run without it. **Never edit one to make a test
pass**; fetch or generate it again and treat a change as a finding.

- `chat_template.jinja`: copied unchanged from `mlx-community/Fara1.5-4B-8bit` @ `e9d0e3afaba915bd436097151dc25cabffbf8cc4`
  (MIT, fetched 2026-12-23); the same file as Microsoft's `Fara1.5-4B` @ `776a33ae`.
- `system_prompt.txt`: `make_system_prompt.py`, from `src/fara/agents/fara/_prompts.py` of `github.com/microsoft/fara` @
  `a675d6d61c41c47ae87bacefeab22caad18e3e84` (MIT, Copyright (c) 2025 Microsoft).
- `prompt_golden.txt`: `make_prompt_golden.py`, one request rendered by Python's jinja2 3.1.6.

Used by `MLXUITests/FaraTests.swift`.
