"""Reference codes for OmniVoice from mlx-audio's Python port, with the random parts switched off.

python3 -I make_omnivoice_golden.py <OmniVoice-bf16 folder> <golden.json>
Made with mlx-audio 0.4.4, mlx 0.31.2 and mlx-community/OmniVoice-bf16 @ 8fb0b754cad788aaefec690cd55c207e8a628f85.
"""
import json, math, sys
from importlib.metadata import version
import mlx.core as mx
from mlx.utils import tree_map
import numpy as np
from mlx_audio.tts.models.omnivoice.omnivoice import Model, OmniVoiceConfig
from mlx_audio.codec.models.higgs_audio.higgs_audio import HiggsAudioTokenizer
from transformers import AutoTokenizer

folder, out = sys.argv[1:]
config = OmniVoiceConfig.from_dict(json.load(open(f"{folder}/config.json")))
model = Model(config)
model.load_weights(list(model.sanitize(dict(mx.load(f"{folder}/model.safetensors"))).items()))
# float32 throughout: in the checkpoint's bfloat16 near-ties are rounded differently by each MLX version, and one different
# pick changes every later step.
model.update(tree_map(lambda a: a.astype(mx.float32) if mx.issubdtype(a.dtype, mx.floating) else a, model.parameters()))
mx.eval(model.parameters())
codec = HiggsAudioTokenizer.from_pretrained(folder)
text_tokenizer = AutoTokenizer.from_pretrained(folder)

# Three seconds of a gliding harmonic tone: the same formula is in the Swift test, so no recording is stored.
n = np.arange(72000, dtype=np.float64) / 24000
clip = sum(np.sin(2 * math.pi * k * (140 * n + 10 * n * n)) / k for k in range(1, 8)) * 0.1 * (0.6 + 0.4 * np.sin(2 * math.pi * 3 * n))
ref = codec.encode(mx.array(clip.astype(np.float32))[None, :, None])[0]
mx.eval(ref)

CASES = [
    ("english", dict(text="The museum opens at nine, and the last tour starts at half past four.", language="en")),
    ("german", dict(text="Der nächste Zug nach München fährt in zehn Minuten ab.", language="de")),
    ("french", dict(text="Le marché ouvre à huit heures, même quand il pleut.", language="fr")),
    ("tag", dict(text="That was close [laughter] let us try again.")),
    ("design", dict(text="Please take a seat, the doctor will see you soon.", language="en", instruct="female, low pitch, british accent")),
    ("clone", dict(text="Please call me back tomorrow morning.", language="en", ref_tokens=ref, ref_text="A tone that slowly rises.")),
]
cases = []
for name, kwargs in CASES:
    style, text = model._tokenize_style_and_text(
        text=kwargs["text"], language=kwargs.get("language", "None"), instruct=kwargs.get("instruct", "None"),
        text_tokenizer=text_tokenizer, denoise="ref_tokens" in kwargs, ref_text=kwargs.get("ref_text"))
    frames = {}
    original = codec.decode
    def capture(tokens):
        frames["codes"] = np.array(tokens)
        return original(tokens)
    codec.decode = capture
    result = next(model.generate(num_steps=8, guidance_scale=2.0, position_temperature=0.0, class_temperature=0.0,
                                 duration_s=None, tokenizer=codec, text_tokenizer=text_tokenizer, **kwargs))
    codec.decode = original
    codes = frames["codes"]
    codes = codes.T if codes.shape[-1] == 8 else codes
    audio = np.array(result.audio).reshape(-1)
    cases.append(dict(name=name, text=kwargs["text"], language=kwargs.get("language"), instruct=kwargs.get("instruct"),
                      refText=kwargs.get("ref_text"), usesClip="ref_tokens" in kwargs,
                      textIds=[int(i) for i in np.array(style)] + [int(i) for i in np.array(text)],
                      codes=codes.astype(int).tolist(), samples=len(audio), rms=float(np.sqrt((audio ** 2).mean())),
                      firstSamples=[round(float(v), 7) for v in audio[4800:5312]]))
    print(name, codes.shape, len(audio), cases[-1]["rms"])
json.dump(dict(mlxAudio=version("mlx-audio"), mlx=version("mlx"), revision="8fb0b754cad788aaefec690cd55c207e8a628f85",
               clipCodes=np.array(ref).T.astype(int).tolist(), cases=cases), open(out, "w"), separators=(",", ":"))
