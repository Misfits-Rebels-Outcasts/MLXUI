#!/usr/bin/env python3
"""Reference prompts for Qwen3-VL-Reranker 2B: what the official chat template and tokenizer make of a pair.

Needs only the tokenizer files and chat_template.jinja of Qwen/Qwen3-VL-Reranker-2B at REVISION, no weights:

    python3 -I make_qwen3vl_rerank_golden.py <folder with those files> <output json>

The messages follow `format_mm_instruction` in the official scripts/qwen3_vl_reranker.py (Apache-2.0, Qwen). An image stays
one `<|image_pad|>` here; the processor repeats it once per merged patch.
"""
import json
import sys
from pathlib import Path

import jinja2
from tokenizers import Tokenizer

REVISION = "4bd860ac4f15ad1897a214615cccc700f8f71818"
DEFAULT = "Given a search query, retrieve relevant candidates that answer the query."
CARD = "Retrieve images or text relevant to the user's query."
CARD_QUERY = "A woman playing with her dog on a beach at sunset."
CARD_TEXT = ("A woman shares a joyful moment with her golden retriever on a sun-drenched beach at sunset, as the dog offers its "
             "paw in a heartwarming display of companionship and trust.")
SYSTEM = ('Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the '
          'answer can only be "yes" or "no".')
CASES = [
    ("card-text", CARD, CARD_QUERY, CARD_TEXT, False),
    ("card-image", CARD, CARD_QUERY, None, True),
    ("card-both", CARD, CARD_QUERY, CARD_TEXT, True),
    ("default-instruction", DEFAULT, "How do I reset my password?", "Open Settings, then choose Account.", False),
    ("german", DEFAULT, "Wann öffnet das Büro?", "Das Büro öffnet um neun Uhr.\nFreitags erst um zehn.", False),
    ("french", DEFAULT, "Où est la gare ?", "La gare se trouve à côté de l'hôtel de ville.", False),
]


def main() -> None:
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda value, **_: json.dumps(value, ensure_ascii=False)
    template = env.from_string((folder / "chat_template.jinja").read_text())
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    vocabulary = tokenizer.get_vocab()
    cases = []
    for name, instruction, query, text, image in CASES:
        content = [{"type": "text", "text": "<Instruct>: " + instruction}, {"type": "text", "text": "<Query>:"},
                   {"type": "text", "text": query}, {"type": "text", "text": "\n<Document>:"}]
        if image:
            content.append({"type": "image", "image": "file:///image"})
        if text:
            content.append({"type": "text", "text": text})
        prompt = template.render(messages=[{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                                           {"role": "user", "content": content}], add_generation_prompt=True)
        encoded = tokenizer.encode(prompt)   # special tokens on, as the processor does
        cases.append({"name": name, "instruction": instruction, "query": query, "text": text, "hasImage": image,
                      "prompt": prompt, "tokenIDs": encoded.ids})
    out.write_text(json.dumps({"revision": REVISION, "yes": vocabulary["yes"], "no": vocabulary["no"], "cases": cases},
                              ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
