#!/usr/bin/env python3
"""Regenerates `Fixtures/Fara/prompt_golden.txt`: one request rendered by Python's reference Jinja from the pinned template.

Run from the repo root:  python3 -I Fixtures/Fara/make_prompt_golden.py     (needs jinja2)
"""
import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

DIR = "Fixtures/Fara/"


def fail(message):
    raise jinja2.exceptions.TemplateError(message)


env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.globals["raise_exception"] = fail
template = env.from_string(open(DIR + "chat_template.jinja", encoding="utf-8").read())
messages = [
    {"role": "system", "content": open(DIR + "system_prompt.txt", encoding="utf-8").read()},
    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Buy the café-blue mug"}]},
]
open(DIR + "prompt_golden.txt", "w", encoding="utf-8").write(template.render(messages=messages, add_generation_prompt=True))
