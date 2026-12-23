#!/usr/bin/env python3
"""MC6 tiny reference: upstream's AudioTokenDetokenizer (real remote-code class, pinned checkpoint folder) + ResidualFSQ.get_output_from_indices, TINY config,
seeded random weights, fp32 CPU eager. Tensors keep the turbo file's names under `w.` (detokenizer.*, tokenizer.quantizer.project_out.*).
Usage: <venv python> -I dump_detok_tiny.py <turbo_dir> <out.safetensors>"""
import json, os, sys, numpy as np, torch
from safetensors.numpy import save_file
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from vector_quantize_pytorch import ResidualFSQ
turbo, out = sys.argv[1], sys.argv[2]
base = json.load(open(os.path.join(turbo, "config.json")))
tiny = dict(base, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_attention_pooler_hidden_layers=2,
            layer_types=["sliding_attention", "full_attention"], num_hidden_layers=2, fsq_dim=32, max_position_embeddings=128, dtype="float32")
tiny.pop("auto_map", None)
Cfg = get_class_from_dynamic_module("configuration_acestep_v15.AceStepConfig", turbo)
Det = get_class_from_dynamic_module("modeling_acestep_v15_turbo.AudioTokenDetokenizer", turbo)
cfg = Cfg(**{k: v for k, v in tiny.items() if k not in ("architectures", "model_type", "transformers_version")}); cfg._attn_implementation = "eager"
torch.manual_seed(1234); det = Det(cfg).float().eval(); q = ResidualFSQ(dim=32, levels=base["fsq_input_levels"], num_quantizers=1).eval()
for m in (det, q):
    for p in m.parameters(): torch.nn.init.normal_(p, std=0.2 if p.dim() > 1 else 0.1)
T = {"w.detokenizer." + k: v.detach().numpy() for k, v in det.state_dict().items()}
T.update({"w.tokenizer.quantizer." + k: v.detach().numpy() for k, v in q.state_dict().items() if k.startswith("project_out")})
codes = [0, 1, 7, 8, 63, 64, 511, 512, 2559, 2560, 12799, 12800, 31231, 63999]      # the edges of every level of [8,8,8,5,5,5]
idx = torch.tensor(codes)[None, :, None]
with torch.no_grad():
    T["out.codes"] = q.get_codes_from_indices(idx)[0].numpy(); quant = q.get_output_from_indices(idx); T["out.quantized"] = quant.numpy(); T["out.latents"] = det(quant).numpy()
T["in.codes"] = np.array(codes, np.int32); T = {k: np.ascontiguousarray(v) for k, v in T.items()}
save_file(T, out, metadata={"config": json.dumps(tiny), "note": "upstream AudioTokenDetokenizer + ResidualFSQ, tiny config, seed 1234, fp32 CPU eager; code ca1e85f / weights repo 19671f4", "torch": torch.__version__})
for k in sorted(T): print(k, T[k].shape, T[k].dtype)
