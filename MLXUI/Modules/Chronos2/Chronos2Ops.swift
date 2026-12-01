import Foundation
import MLX

/// Errors for the Chronos-2 port. Every sentence names what was wrong; the Run screen shows it as-is.
nonisolated enum Chronos2Error: Error, LocalizedError, Equatable {
    case missingFile(String)
    case unsupportedConfig(String)
    case badWeights(String)
    case badInput(String)

    var errorDescription: String? {
        switch self {
        case .missingFile(let name):
            return "Chronos-2: required file not found: \(name). Install the model again."
        case .unsupportedConfig(let detail):
            return "Chronos-2: this checkpoint isn't the ported network (\(detail))."
        case .badWeights(let detail):
            return "Chronos-2: the checkpoint doesn't match this port (\(detail))."
        case .badInput(let detail):
            return "Chronos-2: \(detail)"
        }
    }
}

/// Small helpers shared by the Chronos-2 port.
nonisolated enum Chronos2Ops {

    /// The camelCase module key for a snake_case PyTorch tensor name, exactly as in the Depth Anything loader:
    /// `input_patch_embedding` → `inputPatchEmbedding`, `hidden_layer` → `hiddenLayer`.
    ///
    /// The published Chronos-2 tensor names are the reference's own module paths
    /// (`encoder.block.0.layer.0.self_attention.q.weight`, …); every one of them maps to a Swift property
    /// carrying the same name in camelCase, so the loader installs them without a hand-written table.
    static func moduleKey(_ name: String) -> String {
        name.split(separator: ".", omittingEmptySubsequences: false).map { segment -> String in
            let parts = segment.split(separator: "_")
            guard parts.count > 1 else { return String(segment) }
            let head = String(parts[0])
            return head + parts.dropFirst().map { $0.prefix(1).uppercased() + $0.dropFirst() }.joined()
        }.joined(separator: ".")
    }

    /// The additive mask value the reference builds from `torch.finfo(float32).min`
    /// (`chronos2/model.py::Chronos2Encoder._expand_and_invert_time_attention_mask`,
    /// `_construct_and_invert_group_time_mask`). MLX's softmax turns it into 0 exactly as torch's does.
    static let maskedScore: Float = -.greatestFiniteMagnitude

    /// `(1 - mask) * finfo.min`: a 1/0 validity mask as an additive attention mask.
    static func additiveMask(_ mask: MLXArray) -> MLXArray {
        (1.0 - mask) * maskedScore
    }

    /// Split a tensor's last dimension in half without an `MLXArray` index followed by another index
    /// (mlx-swift 0.32 thread-bound streams — `MixedSubscriptScanTests`): `x[..., :d/2]`.
    static func halves(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let half = x.dim(x.ndim - 1) / 2
        return (x[.ellipsis, 0 ..< half], x[.ellipsis, half...])
    }
}
