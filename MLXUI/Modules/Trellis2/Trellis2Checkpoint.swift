/// The 512-pipeline TRELLIS.2 payload at a pinned revision (TR-0 Q4, Boo, 2026-12-18): the sparse-structure, shape and
/// texture flow DiTs for 512, both O-Voxel decoders, the sparse-structure decoder and DINOv3 ViT-L/16. Left out on
/// purpose: the `*_1024_*` DiTs (the `1024_cascade` tier), the `*_enc_*` encoders (not used to generate) and `rmbg/`
/// (RMBG-2.0, CC BY-NC 4.0, never installed, TR-0 Q3). Opaque photos use TripoSplat's MIT BiRefNet instead, pinned to
/// TripoSplat's own revision so both models verify the same bytes.
nonisolated enum Trellis2Checkpoint {
    static let repository = "appautomaton/trellis2-mlx-8bit"
    static let revision = "a1cc385eb197f9536615ec3aa6bc8f137cecb365"

    static let components: [PinnedComponent] = trellis + matte

    private static let trellis: [PinnedComponent] = [
        component("pipeline.json", bytes: 4_186,
                  sha256: "222c359ab1ed9bc6735a640a34f95d47f8681b9bc4aaa101bfb80274676253c6"),
        component("texturing_pipeline.json", bytes: 2_965,
                  sha256: "64009974a391fe9c948b2943fd2846dc4526bc569c1d56dafb8f9e5c181fcac3"),
        component("ckpts/ss_flow_img_dit_1_3B_64_bf16.json", bytes: 467,
                  sha256: "6cdfb636854f60ffcadd8c49244169cd449f34c5ccdb55b5ff7c04678f9c399e"),
        component("ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors", bytes: 1_469_730_029,
                  sha256: "9c6f6875470b50f1ff954c837640120ab9ea889ebd6a1d559cf5601ef0d141ee"),
        component("ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.json", bytes: 458,
                  sha256: "ddbd7a1d34ce9a8e7af2f6ef9ae686d9ab49f69e62dacb98d8409b511cdbd5e2"),
        component("ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors", bytes: 1_469_877_545,
                  sha256: "3408d77de33125a65e8ee5bfdc30c3970abcd4125afb627d70750d27c90b5a3b"),
        component("ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.json", bytes: 458,
                  sha256: "3093796257a62f838d2e5578ac4580ca3b7d88d10b87d348065d3fdfcc4c2077"),
        component("ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors", bytes: 1_469_975_852,
                  sha256: "e606bca060e1b9921e87612ac4e0d9d8b91ae143bba8ada910abba06d9ec0590"),
        component("ckpts/shape_dec_next_dc_f16c32_fp16.json", bytes: 678,
                  sha256: "5f1b856dffce79466fb18f5f0eefc08f08c673b24b3c05b20359c0b6d318a209"),
        component("ckpts/shape_dec_next_dc_f16c32_fp16.safetensors", bytes: 885_660_861,
                  sha256: "1819be8e9c3a10fe47dcddfc69b59e452dea8fd14a1eb4965f916765f58baf7d"),
        component("ckpts/tex_dec_next_dc_f16c32_fp16.json", bytes: 705,
                  sha256: "22074e4ab5b28e2b72d33a3fe61bf416134b89e12d0fc5c729f37da75da0c4d1"),
        component("ckpts/tex_dec_next_dc_f16c32_fp16.safetensors", bytes: 885_629_198,
                  sha256: "f176da4cf6724e47f723a8b5abca455db9e9caba815b163f47676228a1ae5970"),
        component("microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16.json", bytes: 245,
                  sha256: "646781293f1cda74720de85d1cef50a957fb4aebd9a4bd014e454e32f2330ac5"),
        component("microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16.safetensors", bytes: 147_591_972,
                  sha256: "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a"),
        component("dinov3/config.json", bytes: 745,
                  sha256: "135ecd23e34a70b6fbed8b083fdecb319b7e3a54e3d849258bbe4ddcf1783bb5"),
        component("dinov3/model.safetensors", bytes: 344_386_453,
                  sha256: "3237601868b352884c651200bf85c93a761618739b8738c177ec68886744120a"),
    ]

    /// BiRefNet (MIT, ZhengPeng7) for photos without transparency, from `mlx-community/tripo_splat_mlx`.
    private static let matte: [PinnedComponent] = TripoSplatCheckpoint.components.filter { $0.path == "birefnet.safetensors" }

    private static func component(_ path: String, bytes: Int64, sha256: String) -> PinnedComponent {
        PinnedComponent(path, bytes: bytes, sha256: sha256, repository: repository, revision: revision)
    }
}
