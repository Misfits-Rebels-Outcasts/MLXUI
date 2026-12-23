#!/usr/bin/env python3
"""Regenerates `Fixtures/Fara/system_prompt.txt` from Microsoft's own prompt builder.

Run from the repo root:  python3 -I Fixtures/Fara/make_system_prompt.py <folder with _prompts.py>
`_prompts.py` is src/fara/agents/fara/_prompts.py of github.com/microsoft/fara @ a675d6d61c41c47ae87bacefeab22caad18e3e84 (MIT).
Only its constants and tool schema are read; the two helper imports it makes are replaced by the few lines they need.
The repository's text names the 9B model's base; the 4B model card (Fara1.5-4B @ 776a33ae) gives the same text with
"Qwen3.5-4B", and that is what is written here.
"""
import json
import re
import sys

source = open(sys.argv[1] + "/_prompts.py", encoding="utf-8").read()
source = re.sub(r"^from \.\.\..*$", "", source, flags=re.M)


class BaseTool:
    def __init__(self, cfg=None):
        self.cfg = cfg or {}

    @property
    def function(self):
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


scope = {"BaseTool": BaseTool, "NousFnCallPrompt": None, "smart_resize": None, "__name__": "prompts"}
exec(compile(source, "_prompts.py", "exec"), scope)
tool = scope["FaraBrowserComputerUse"](cfg={"display_width_px": 1000, "display_height_px": 1000})
identity = scope["FARA_QWEN35_IDENTITY"]
assert identity.count("Qwen3.5-9B") == 1
template = scope["build_fara_fn_call_template"](identity.replace("Qwen3.5-9B", "Qwen3.5-4B"), "fara-1.5")
text = template.format(tool_descs=json.dumps({"type": "function", "function": tool.function}, ensure_ascii=False))
open("Fixtures/Fara/system_prompt.txt", "w", encoding="utf-8").write(text)
print(len(text))
