import Foundation
import MLX

/// TRELLIS.2's image conditioner (AM4a): DINOv3 ViT-L/16 from `dinov3/` of the installed checkpoint, with its attention
/// and MLP linears in 8-bit packed form. A 512² image gives `cond_512`, `[1, 1029, 1024]` (CLS + 4 registers + 32²
/// patches), which every flow stage cross-attends to.
nonisolated struct Trellis2DINOEncoder {
    private let weights: Trellis2Weights
    let config: DINOv3ViT.Config

    /// `directory` is the installed model folder (the one holding `dinov3/`).
    init(directory: URL) throws {
        let folder = directory.appendingPathComponent("dinov3")
        config = try Self.config(at: folder.appendingPathComponent("config.json"))
        weights = try Trellis2Weights(url: folder.appendingPathComponent("model.safetensors"))
    }

    /// The architecture this port implements, checked against the checkpoint's `config.json` field by field.
    static func config(at url: URL) throws -> DINOv3ViT.Config {
        let expected = DINOv3ViT.Config.trellis2ViTL
        guard let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] else {
            throw Trellis2Weights.InvalidCheckpoint(message: "TRELLIS.2 DINOv3 config.json is unreadable")
        }
        let checks: [(String, Bool)] = [
            ("model_type", json["model_type"] as? String == "dinov3_vit"),
            ("hidden_size", json["hidden_size"] as? Int == expected.hiddenSize),
            ("num_attention_heads", json["num_attention_heads"] as? Int == expected.heads),
            ("num_hidden_layers", json["num_hidden_layers"] as? Int == expected.layers),
            ("num_register_tokens", json["num_register_tokens"] as? Int == expected.registerTokens),
            ("patch_size", json["patch_size"] as? Int == 16),
            ("rope_theta", (json["rope_theta"] as? Double).map { Float($0) } == expected.ropeTheta),
            ("use_gated_mlp", json["use_gated_mlp"] as? Bool == expected.gatedMLP),
            ("hidden_act", json["hidden_act"] as? String == "gelu"),
            ("key_bias", json["key_bias"] as? Bool == false),
            ("layer_norm_eps", json["layer_norm_eps"] as? Double == 1e-5),
        ]
        if let field = checks.first(where: { !$0.1 })?.0 {
            throw Trellis2Weights.InvalidCheckpoint(message: "TRELLIS.2 DINOv3 config.json: unsupported \(field)")
        }
        return expected
    }

    /// RGB in [0,1], NHWC (512² for `cond_512`).
    func encode(rgb: MLXArray) throws -> MLXArray {
        let weights = self.weights
        let vit = DINOv3ViT(config: config,
                            tensor: { try weights.dense($0, as: .float32) },
                            linear: { x, name, bias in try weights.linear(x, name, bias: bias) })
        return try vit.encode(rgb: rgb)
    }
}
