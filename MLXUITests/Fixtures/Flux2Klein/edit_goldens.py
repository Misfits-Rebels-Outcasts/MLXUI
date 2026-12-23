# Tiny reference: the official diffusers 0.37.1 FLUX.2 pipeline helpers, run on the already pinned tiny weights (no model download).
import sys, json, struct, numpy as np, torch
from safetensors.torch import load_file, save_file
from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel, FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline as P, compute_empirical_mu, retrieve_timesteps
fx, out = sys.argv[1], sys.argv[2]
def meta(p):
    f = open(p, 'rb'); return json.loads(json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))['__metadata__']['meta'])
def model(cls, name):
    m = meta(f'{fx}/{name}'); cfg = m['config']; cfg = json.loads(cfg) if isinstance(cfg, str) else cfg
    t = load_file(f'{fx}/{name}'); o = cls(**cfg).float().eval()
    o.load_state_dict({k[2:]: v for k, v in t.items() if k.startswith('w.')}); return o, t
vae, vt = model(AutoencoderKLFlux2, 'g3d_vae.safetensors'); tf, _ = model(Flux2Transformer2DModel, 'g3a_transformer.safetensors')
glue = load_file(f'{fx}/g3g_glue.safetensors'); torch.manual_seed(20261223); torch.set_num_threads(1)
image = torch.rand(1, 3, 32, 48) * 2 - 1
with torch.no_grad():
    z = vae.encode(image).latent_dist.mode(); zp = P._patchify_latents(z)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
    ref = (zp - vae.bn.running_mean.view(1, -1, 1, 1)) / std
    rid = P._prepare_image_ids([ref]); rp = P._pack_latents(ref)
    x = glue['in.latents']; ids = P._prepare_latent_ids(x); x = P._pack_latents(x); txt = glue['in.txt']; tids = P._prepare_text_ids(txt)
    n = 2; sch = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, shift=3.0, base_shift=0.5, max_shift=1.15)
    ts, _ = retrieve_timesteps(sch, n, 'cpu', sigmas=np.linspace(1.0, 1 / n, n), mu=compute_empirical_mu(x.shape[1], n)); sch.set_begin_index(0)
    o = {'in.image': image, 'out.mean': z, 'out.ref': ref, 'out.ref_ids': rid.int(), 'out.sigmas': sch.sigmas}
    for i, t in enumerate(ts):
        p = tf(hidden_states=torch.cat([x, rp], 1), encoder_hidden_states=txt, timestep=t.expand(1) / 1000, img_ids=torch.cat([ids, rid], 1), txt_ids=tids, guidance=None, return_dict=False)[0][:, :x.shape[1]]
        x = sch.step(p, t, x, return_dict=False)[0]; o[f'step{i}.latents'] = x
save_file({k: v.contiguous().clone() for k, v in o.items()}, out); print({k: tuple(v.shape) for k, v in o.items()}, sch.sigmas, glue['out.sigmas'])
