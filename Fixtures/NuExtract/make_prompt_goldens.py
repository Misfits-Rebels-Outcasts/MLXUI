#!/usr/bin/env python3
"""Regenerates `Fixtures/NuExtract/prompt_goldens.json`: the NuExtract3 chat template rendered by Python's reference Jinja.

Run from the repo root:  python3 -I Fixtures/NuExtract/make_prompt_goldens.py
Needs `jinja2`. Reads only `Fixtures/NuExtract/chat_template.jinja`. The environment matches transformers'
`apply_chat_template`: an immutable sandbox, trim_blocks and lstrip_blocks on, plus its `generation` block tag.
"""
import hashlib
import json
import sys

import jinja2
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

DIR = "Fixtures/NuExtract/"


class Generation(Extension):
    """transformers' `{% generation %}` tag: it only marks the assistant's text, so the body renders as is."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(["name:endgeneration"], drop_needle=True)


source = open(DIR + "chat_template.jinja", encoding="utf-8").read()
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation])


def fail(message):
    raise jinja2.exceptions.TemplateError(message)


env.globals["raise_exception"] = fail
compiled = env.from_string(source)

INVOICE = '{"invoice_number": "verbatim-string", "total": "number"}'


def case(name, content, template, instructions=None):
    context = {"messages": [{"role": "user", "content": content}], "add_generation_prompt": True,
               "template": template, "enable_thinking": False}
    if instructions is not None:
        context["instructions"] = instructions
    return {"name": name, "context": context, "expected": compiled.render(**context)}


def text(value):
    return [{"type": "text", "text": value}]


cases = [
    case("text", text("Invoice HOS-2026-00417\nTotal due EUR 2,032.40"), INVOICE),
    case("image", [{"type": "image"}, {"type": "text", "text": ""}], INVOICE),
    case("instructions", text("Invoice HOS-2026-00417"), INVOICE, "Write dates as year-month-day."),
    case("non_ascii", text("Rechnung Nr. 7\nFälligkeitsdatum: 3. März 2026\nMontant réglé : 12,40 €"),
         '{"records": [{"Fälligkeitsdatum": "verbatim-string", "Montant réglé": "verbatim-string", "a \\"b\\"": "verbatim-string"}]}'),
]

goldens = {
    "provenance": {
        "generator": DIR + "make_prompt_goldens.py",
        "python": sys.version.split()[0],
        "jinja2": jinja2.__version__,
        "template": DIR + "chat_template.jinja",
        "templateSHA256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "model": "numind/NuExtract3-mlx-nvfp4 @ 8d2c9d85afd496cdd63d984067f81eeae8df7751",
    },
    "cases": cases,
}
with open(DIR + "prompt_goldens.json", "w", encoding="utf-8") as out:
    out.write(json.dumps(goldens, ensure_ascii=False, indent=2) + "\n")
print(f"wrote {len(cases)} cases")
