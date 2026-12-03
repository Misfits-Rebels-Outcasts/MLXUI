# TripoSplat reference

The SplatStudio reference uses TripoFlux commit `821c1a8f090770265e8b02e8981fd1c4466a30c9` with 256-query attention blocks during MPS decode. Its 256 × 256 transparent cube bypasses background removal.

For MLXUI, source the autoencoder from black-forest-labs/FLUX.2-klein-4B revision `e7b7dc27f91deacad38e78976d1f2b499d76a294`. The file `vae/diffusion_pytorch_model.safetensors` is 168,120,878 bytes, SHA-256 `ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04`. The other four components come from mlx-community/tripo_splat_mlx revision `4b8f64a28ff96c3311cf2e0f6e39a936d47b0b8b`. [Publisher VAE](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294/vae) · [TripoSplat weights](https://huggingface.co/mlx-community/tripo_splat_mlx/tree/4b8f64a28ff96c3311cf2e0f6e39a936d47b0b8b)

On the M3 the official VAE and the original SplatStudio VAE produced 4,096 × 128 finite deterministic cube features with cosine similarity 0.99993 and relative RMS difference 0.01194. Each reference export had 262,144 records with finite coordinates and positive scales. The official VAE export had 252,636 visible records and XYZ spans of 0.8171, 0.5388 and 0.8008. The original had 258,490 visible records and spans of 0.8245, 0.5281 and 0.7847. Those observations are for the hybrid reference pipeline.
