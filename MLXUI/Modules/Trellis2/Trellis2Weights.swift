import Foundation
import MLX

/// One TRELLIS.2 checkpoint's tensors under their logical names (AM4a).
///
/// The `appautomaton/trellis2-mlx-8bit` files keep selected internal linear matrices as MLX affine-quantized triples
/// (`<name>.__mlx_qweight__` / `__mlx_scales__` / `__mlx_biases__`) and list them, with their logical shape, in the
/// safetensors metadata key `mlx_spatial.trellis2.quantization` (format `mlx-spatial-trellis2-runtime-affine-v1`).
/// Everything else is stored at full precision. This reconstructs the logical names and refuses, by name, any file the
/// reference loader would refuse: unknown format, policy or mode, a packed matrix with a missing part, a name that is
/// both packed and dense, or a leftover packed tensor.
nonisolated struct Trellis2Weights: @unchecked Sendable {
    nonisolated enum Weight {
        case dense(MLXArray)
        case quantized(Quantized)
    }

    nonisolated struct Quantized {
        let qweight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
        /// `[out, in]`, the logical matrix.
        let shape: [Int]
        let bits: Int
        let groupSize: Int
    }

    struct InvalidCheckpoint: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    static let metadataKey = "mlx_spatial.trellis2.quantization"
    static let format = "mlx-spatial-trellis2-runtime-affine-v1"
    static let policy = "selective-internal-linear-v1"
    private static let suffixes = (q: ".__mlx_qweight__", s: ".__mlx_scales__", b: ".__mlx_biases__")

    let name: String
    private let tensors: [String: Weight]

    var names: Set<String> { Set(tensors.keys) }

    init(url: URL) throws {
        let (physical, metadata) = try MLX.loadArraysAndMetadata(url: url)
        try self.init(name: url.lastPathComponent, physical: physical, metadata: metadata)
    }

    init(name: String, physical: [String: MLXArray], metadata: [String: String]) throws {
        self.name = name
        func fail(_ reason: String) -> InvalidCheckpoint { InvalidCheckpoint(message: "TRELLIS.2 checkpoint \(name): \(reason)") }
        guard let raw = metadata[Self.metadataKey] else {
            tensors = physical.mapValues { .dense($0) }
            return
        }
        guard let data = raw.data(using: .utf8),
              let spec = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw fail("unreadable quantization metadata")
        }
        guard spec["format"] as? String == Self.format else { throw fail("unsupported quantization format") }
        guard spec["policy"] as? String == Self.policy else { throw fail("unsupported quantization policy") }
        guard spec["mode"] as? String == "affine" else { throw fail("unsupported quantization mode") }
        guard let bits = spec["bits"] as? Int, (2...8).contains(bits) else { throw fail("invalid bit width") }
        guard let groupSize = spec["group_size"] as? Int, [32, 64, 128].contains(groupSize) else {
            throw fail("invalid group size")
        }
        guard let inventory = spec["tensors"] as? [String: [String: Any]], !inventory.isEmpty else {
            throw fail("missing quantized tensor inventory")
        }
        var remaining = physical
        var logical: [String: Weight] = [:]
        for (tensor, info) in inventory {
            guard let shape = info["shape"] as? [Int], shape.count == 2, shape.allSatisfy({ $0 > 0 }),
                  shape[1].isMultiple(of: groupSize) else {
                throw fail("invalid logical shape for \(tensor)")
            }
            guard physical[tensor] == nil else { throw fail("\(tensor) is both packed and full precision") }
            guard let q = remaining.removeValue(forKey: tensor + Self.suffixes.q),
                  let s = remaining.removeValue(forKey: tensor + Self.suffixes.s),
                  let b = remaining.removeValue(forKey: tensor + Self.suffixes.b) else {
                throw fail("packed matrix \(tensor) is incomplete")
            }
            let packedColumns = shape[1] * bits / 32
            guard q.dtype == .uint32, q.shape == [shape[0], packedColumns],
                  s.shape == [shape[0], shape[1] / groupSize], b.shape == s.shape else {
                throw fail("packed matrix \(tensor) does not match its logical shape \(shape)")
            }
            logical[tensor] = .quantized(Quantized(qweight: q, scales: s, biases: b, shape: shape, bits: bits, groupSize: groupSize))
        }
        if let orphan = remaining.keys.first(where: {
            $0.hasSuffix(Self.suffixes.q) || $0.hasSuffix(Self.suffixes.s) || $0.hasSuffix(Self.suffixes.b)
        }) {
            throw fail("orphaned packed tensor \(orphan)")
        }
        for (key, value) in remaining { logical[key] = .dense(value) }
        tensors = logical
    }

    func weight(_ key: String) throws -> Weight {
        guard let weight = tensors[key] else {
            throw InvalidCheckpoint(message: "TRELLIS.2 checkpoint \(name) has no tensor \(key)")
        }
        return weight
    }

    /// A full-precision tensor, as `dtype`.
    func dense(_ key: String, as dtype: DType = .float32) throws -> MLXArray {
        guard case .dense(let array) = try weight(key) else {
            throw InvalidCheckpoint(message: "TRELLIS.2 checkpoint \(name): \(key) is packed, expected full precision")
        }
        return array.asType(dtype)
    }

    /// `x · Wᵀ + b` for a dense or packed `[out, in]` weight, as the reference `trellis2_linear`.
    func linear(_ x: MLXArray, _ prefix: String, bias: Bool = true) throws -> MLXArray {
        let output: MLXArray
        switch try weight(prefix + ".weight") {
        case .dense(let w):
            output = matmul(x, w.asType(x.dtype).T)
        case .quantized(let w):
            guard x.dim(-1) == w.shape[1] else {
                throw InvalidCheckpoint(message: "TRELLIS.2 \(prefix): input has \(x.dim(-1)) channels, expected \(w.shape[1])")
            }
            let leading = Array(x.shape.dropLast())
            let flat = x.reshaped(-1, w.shape[1])
            output = quantizedMatmul(flat, w.qweight, scales: w.scales, biases: w.biases, transpose: true,
                                     groupSize: w.groupSize, bits: w.bits, mode: .affine)
                .reshaped(leading + [w.shape[0]])
        }
        return bias ? output + (try dense(prefix + ".bias", as: output.dtype)) : output
    }
}
