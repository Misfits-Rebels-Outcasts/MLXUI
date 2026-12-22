# Fixtures/NuExtract: provenance

Small files that stand in for the 3.05 GB checkpoint, so the template, file-list and config tests run without it. **Never
edit one to make a test pass**; fetch or generate it again and treat a change as a finding.

Copied unchanged from `numind/NuExtract3-mlx-nvfp4` @ `8d2c9d85afd496cdd63d984067f81eeae8df7751` (Apache-2.0, fetched 2026-12-22):

| File | Used for | sha256 |
|---|---|---|
| `chat_template.jinja` | rendering the app's request | `31e44d28615d268efdc3dcf59cb59bd2d51714d517455fbad97518d351b84119` |
| `processor_config.json` | the flat `preprocessor_config.json` the app writes from it | `0b6914a28baac03bd598699d7223d2df2403a904baded62b7ed1fcb5c3b53205` |

Generated:

- `repo-files.json`: the repository's file list at that revision (path and size), from Hugging Face's tree API.
- `prompt_goldens.json`: `python3 -I Fixtures/NuExtract/make_prompt_goldens.py`, the template rendered by Python's jinja2 for a
  text document, a page image, instructions, and field names with accents and quotes. The Python and jinja2 versions are in
  the file.

Used by `MLXUITests/NuExtractTemplateTests.swift` and `MLXUITests/NuExtractCatalogTests.swift`. The invoices in the tests are made up.
