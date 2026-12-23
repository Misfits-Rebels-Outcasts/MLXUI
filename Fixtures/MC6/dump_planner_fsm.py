#!/usr/bin/env python3
"""MC6 reference for the planner's text side, no model weights: upstream's MetadataConstrainedLogitsProcessor driven by scripted scores, its YAML/prompt/parse helpers,
and every tokenizer call they made (so a unit test can replay them without the 24 MB tokenizer).  upstream ca1e85f, planner 148d8ea.
Scripted scores for step i: -1e-4 * id everywhere, 10 at the wanted token; greedy pick = argmax (scores are unique).
Usage: <venv python> dump_planner_fsm.py <out.json>"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); MC5 = os.path.abspath(os.path.join(HERE, "..")); REPO = os.path.join(MC5, "oracle", "ACE-Step-1.5")
LM = os.path.join(MC5, "oracle", "Ace-Step1.5", "acestep-5Hz-lm-0.6B"); out = os.path.abspath(sys.argv[1])
os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}); sys.path.insert(0, REPO); os.chdir(REPO)
import torch
from loguru import logger; logger.remove()
from transformers import AutoTokenizer
from acestep.llm_inference import LLMHandler
from acestep.constrained_logits_processor import MetadataConstrainedLogitsProcessor as P
tok = AutoTokenizer.from_pretrained(LM, use_fast=True); ENC, DEC, REC = {}, {}, {"on": False}
class T:
    eos_token_id, pad_token_id = tok.eos_token_id, tok.pad_token_id
    def __len__(self): return len(tok)
    def encode(self, s, add_special_tokens=False):
        r = tok.encode(s, add_special_tokens=False); ENC[s] = list(r); return r      # a copy: upstream pops the list it gets for a user value
    def decode(self, ids, **k):
        r = tok.decode(ids, **k)
        if REC["on"]:
            for i in ids: DEC[str(i)] = tok.decode([i])
        return r
    def apply_chat_template(self, *a, **k): return tok.apply_chat_template(*a, **k)
p = P(tokenizer=T(), enabled=True, max_duration=600); REC["on"] = True
h = LLMHandler(); h.llm_tokenizer = T(); h.constrained_processor = p
SLOPE = (-torch.arange(len(tok), dtype=torch.float32) * 1e-4)[None]      # unique scores: no tie to break by set order
def enc(s): return tok.encode(s, add_special_tokens=False)
def run(name, want, user, skip_caption=False, skip_language=False, limit=900):
    """`want` = token ids the scripted model prefers, one per step (the last one repeats)."""
    h._setup_constrained_processor(True, False, None, user, True, True, skip_caption, skip_language, "cot")
    steps, toks = [], []
    for i in range(limit):
        w = want[min(i, len(want) - 1)]; s = SLOPE.clone(); s[0, w] = 10.0
        st = p.state.name; o = p(torch.tensor([[0]]), s); fin = torch.nonzero(torch.isfinite(o[0])).flatten(); t = int(o[0].argmax())
        steps.append([st, w, t, int(fin.numel()), sorted(fin.tolist()) if fin.numel() <= 64 else None]); toks.append(t); DEC[str(t)] = tok.decode([t]); DEC[str(w)] = tok.decode([w]); p.update_state(t)
        if t == tok.eos_token_id: break
    text = tok.decode(toks); meta, _ = h.parse_lm_output(text)
    return {"name": name, "user": user, "skip_caption": skip_caption, "skip_language": skip_language, "steps": steps, "final_state": p.state.name, "text": text, "metadata": meta, "cot_text": h._format_metadata_as_cot(meta)}
runs = []
for pid in ("english_vocal", "chinese_vocal"):
    S = json.load(open(os.path.join(MC5, "oracle", pid, "stage_p.json")))
    for m in ("greedy", "seeded"): runs.append(run(f"{pid}.{m}", S[m]["cot"]["tokens"], {"duration": 10}))
full = "<think>\nbpm: 97\ncaption: A slow song\n  with two lines\nduration: 45\nkeyscale: F# minor\nlanguage: no\ntimesignature: 6\n</think>"
runs.append(run("free_duration", enc(full), None))
runs.append(run("all_user_fields", [0], {"bpm": 120, "caption": "Calm piano: soft", "duration": 30, "keyscale": "B♭ minor", "language": "fr", "timesignature": "3"}))
runs.append(run("skip_caption_language", enc("<think>\nbpm: 80\nduration: 33\nkeyscale: C major\ntimesignature: 4\n"), {"duration": 33}, True, True))
runs.append(run("unknown_field_after_caption", enc("<think>\nbpm: 60\ncaption: Hum\nmood: happy\n"), {"duration": 12}))
runs.append(run("field_skipped_after_caption", enc("<think>\nbpm: 60\ncaption: Hum\nkeyscale: D minor\nlanguage: de\ntimesignature: 2\n"), {"duration": 12}))
pre = enc("<think>\nbpm: 60\ncaption:"); runs.append(run("caption_blocks_backtick_and_codes", pre + enc(" a") + [tok.convert_tokens_to_ids("`"), tok.convert_tokens_to_ids("<|audio_code_5|>")] + enc(" b\nduration: 12\nkeyscale: A minor\nlanguage: ja\ntimesignature: 4\n"), {"duration": 12}))
runs.append(run("caption_cap_512", pre + enc(" la"), {"duration": 12}, limit=530))
runs.append(run("out_of_range_numbers", enc("<think>\nbpm: 999\ncaption: x\nduration: 700\nkeyscale: H major\nlanguage: xx\ntimesignature: 9\n"), None))
def codes(dur, n):
    h._setup_constrained_processor(True, False, float(dur), None, False, True, True, True, "codes"); from acestep.constrained_logits_processor import FSMState as F
    p.state = F.CODES_GENERATION; p.codes_count = 0; r = []
    for i in range(n):
        s = torch.zeros(1, len(tok)); s[0, 151643] = 10; o = p(torch.tensor([[0]]), s); fin = torch.nonzero(torch.isfinite(o[0])).flatten()
        r.append([int(fin.numel()), int(fin.min()), int(fin.max())]); t = int(fin[0]); p.update_state(t)
        if t == tok.eos_token_id: break
    return r
base = {"bpm": 100, "duration": 10, "keyscale": "C major", "language": "en", "timesignature": "4"}
long = "A gentle and emotional pop ballad featuring a clear, breathy vocal in German: soft piano # strings, drums; and it's over. The arrangement keeps going well past the eighty column fold point so that it wraps more than once."
caps = ["plain words", long, "Title: subtitle", "ends with colon:", "hash #tag here", "hash # comment", "- dash start", "-dash", "'quoted' start", '"double" start', "it's fine", "100", "3.14", "1e5", "0x1F", "12:30", "yes", "No", "null", "~", "true", "[verse] start", "{a}", "a, b", "&anchor", "*star", "!bang", "|pipe", "> gt", "%pct", "@at", "`tick", "? q", "?q", ": x", ":x", "=", "=x", "<<", "...", "--- doc", "2024-01-02", "1_000", "+5", ".5", "tab\tinside", "quote ' and : colon", "’curly’ — dash", "中文歌曲，温柔的钢琴与弦乐：缓慢而感伤，像雨夜的城市灯光一样慢慢亮起来，然后又慢慢熄灭，留下安静的回声和一点点希望。", "中文 " * 40, "word " * 30 + "end", "x" * 100 + " " + "y" * 100 + " z", long.replace("'", "''") + " it's: 'q' " + long, "emoji 🎵 song", "E♭ major feel", "Título: canción", "double  space  " + "inside " * 15 + "x"]
yaml_cases = [{"metadata": dict(base, caption=c), "cot_text": h._format_metadata_as_cot(dict(base, caption=c))} for c in caps]
yaml_cases += [{"metadata": dict(base, language=l), "cot_text": h._format_metadata_as_cot(dict(base, language=l))} for l in p.valid_languages] + [{"metadata": m, "cot_text": h._format_metadata_as_cot(m)} for m in (dict(base, timesignature="6/4", caption="c"), {"duration": 10}, dict(base, keyscale="F# minor"), dict(base, keyscale="B♭ minor"), {})]
parses = [{"text": t, "metadata": h.parse_lm_output(t)[0]} for t in (full, "bpm: x\nduration: 1.5\ncaption:\n  first\n\n  second: line\nkeyscale:  G major \n", "<think>\nbpm: 90\n</think>\n<|audio_code_1|>", "", "no fields here", "Caption: Upper\nmood: odd\n more\nbpm: 77")]
prompts = []
for c, l in (("calm piano", "hello\nworld"), ("  spaced  ", ""), ("Deutsch: süß", "[Strophe]\nIch gehe")):
    cot = h._format_metadata_as_cot(dict(base, caption=c.strip()))
    prompts.append({"caption": c, "lyrics": l, "cot_text": cot, "cot": h.build_formatted_prompt(c, l), "codes": h.build_formatted_prompt_with_cot(c, l, cot), "uncond": h.build_formatted_prompt_with_cot(c, l, cot, is_negative_prompt=True)})
for q in prompts:
    for k in ("cot", "codes", "uncond"): q[k + "_ids"] = tok(q[k])["input_ids"]
ENC = {k: v for k, v in ENC.items()}
J = {"provenance": {"upstream": "ace-step/ACE-Step-1.5@ca1e85fe9430179831e6bc6be790c332190a3866", "planner": "ACE-Step/acestep-5Hz-lm-0.6B@148d8ea0225bdab342ee1ae3a354275ccd60ca80", "script": "dump_planner_fsm.py"},
     "vocab_size": len(tok), "eos": tok.eos_token_id, "encode": ENC, "decode": DEC, "runs": runs, "codes_10s": codes(10, 60), "codes_12_9s_count": len(codes(12.9, 200)), "yaml": yaml_cases, "parses": parses, "prompts": prompts}
s = json.dumps(J, ensure_ascii=False, separators=(",", ":")); open(out, "w").write(s); print(len(s), "bytes", len(ENC), "encodes", len(DEC), "decodes"); [print(r["name"], len(r["steps"]), r["final_state"], repr(r["text"][-110:])) for r in runs]; print(J["codes_10s"][0], J["codes_10s"][-1], len(J["codes_10s"]), J["codes_12_9s_count"])
