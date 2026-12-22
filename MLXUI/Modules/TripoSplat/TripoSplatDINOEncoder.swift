import Foundation
import MLX
import MLXNN

/// ViT-H/16+ conditioning encoder for the pinned TripoSplat DINOv3 checkpoint, on the shared `DINOv3ViT`.
nonisolated struct TripoSplatDINOEncoder {
    private let weights: [String: MLXArray]

    init(directory: URL) throws {
        let url = directory.appendingPathComponent("dino_v3_vit_h.safetensors")
        weights = try MLX.loadArrays(url: url)
    }

    private func weight(_ key: String) throws -> MLXArray {
        guard let tensor = weights[key] else {
            throw TripoSplatDecoder.InvalidInput(message: "Missing DINOv3 tensor " + key)
        }
        // The reference imports the BF16 checkpoint into FP16 before inference.
        return tensor.asType(.float16)
    }

    /// RGB in [0,1], NHWC. Returns five prefix tokens plus one 1280-wide token per patch.
    func encode(rgb: MLXArray) throws -> MLXArray {
        let vit = DINOv3ViT(config: .tripoSplatViTH, tensor: weight, linear: { x, name, bias in
            let projected = try matmul(x, weight(name + ".weight").T)
            return bias ? try projected + weight(name + ".bias") : projected
        })
        do {
            return try vit.encode(rgb: rgb)
        } catch let error as DINOv3ViT.InvalidInput {
            throw TripoSplatDecoder.InvalidInput(message: error.message)
        }
    }
}
