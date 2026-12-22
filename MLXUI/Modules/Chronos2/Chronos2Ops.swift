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
