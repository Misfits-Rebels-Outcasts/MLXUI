import Foundation
import MLX
import MLXNN

/// CH-5, Trap 7 — the strict checkpoint reader for `amazon/chronos-2`.
///
/// Reads `config.json` and the published fp32 `model.safetensors` (170 tensors at revision
/// `29ec3766d36d6f73f0696f85560a422f50e8498c`) and installs every one of them into the module tree,
/// converting only the *names* — the published PyTorch `nn.Linear` and `nn.Embedding` layouts are already
/// the layouts MLXNN uses, so nothing is transposed or rewritten on disk.
///
/// A port that forgets the register token, the time-encoding weights or a bias fails here with a sentence
/// naming the first missing or unused published key, rather than loading a plausible-looking wrong model.
nonisolated enum Chronos2Weights {

    static func loadConfig(directory: URL) throws -> Chronos2Config {
        let url = directory.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw Chronos2Error.missingFile("config.json")
        }
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw Chronos2Error.missingFile("config.json (\(error))")
        }
        return try Chronos2Config(data: data)
    }

    static func loadArrays(directory: URL) throws -> [String: MLXArray] {
        let url = directory.appendingPathComponent("model.safetensors")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw Chronos2Error.missingFile("model.safetensors")
        }
        do {
            return try MLX.loadArrays(url: url)
        } catch {
            throw Chronos2Error.badWeights("model.safetensors could not be read: \(error)")
        }
    }

    /// The Swift module key for a published tensor name.
    ///
    /// The only structural renames are the encoder block's three sub-layers, which the reference stores as
    /// `layer.0` (time attention), `layer.1` (group attention) and `layer.2` (feed-forward); everything else
    /// is the published snake_case path in camelCase (`input_patch_embedding` → `inputPatchEmbedding`).
    static func moduleKey(published name: String) -> String {
        let parts = name.split(separator: ".", omittingEmptySubsequences: false).map(String.init)
        var converted: [String] = []
        var i = 0
        while i < parts.count {
            let part = parts[i]
            if part == "block", i + 1 < parts.count, Int(parts[i + 1]) != nil {
                converted.append(part)
                converted.append(parts[i + 1])
                i += 2
                continue
            }
            if part == "layer", i + 1 < parts.count, let index = Int(parts[i + 1]) {
                switch index {
                case 0: converted.append("timeSelfAttention")
                case 1: converted.append("groupSelfAttention")
                case 2: converted.append("feedForward")
                default:
                    // Not a published layout; the strict install reports the tensor as unused by name.
                    converted.append("layer\(index)")
                }
                i += 2
                continue
            }
            if part == "self_attention",
               converted.last == "timeSelfAttention" || converted.last == "groupSelfAttention" {
                converted.append("selfAttention")
                i += 1
                continue
            }
            let segments = part.split(separator: "_")
            if segments.count > 1 {
                let head = String(segments[0])
                converted.append(head + segments.dropFirst().map { $0.prefix(1).uppercased() + $0.dropFirst() }.joined())
            } else {
                converted.append(part)
            }
            i += 1
        }
        return converted.joined(separator: ".")
    }

    /// Install every published tensor into `model`, strictly: no parameter left unset, no tensor unused,
    /// no shape mismatch. Returns the number of tensors installed.
    @discardableResult
    static func install(weights: [String: MLXArray], into model: Chronos2Model) throws -> Int {
        let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        var converted: [String: MLXArray] = [:]
        for (name, array) in weights.sorted(by: { $0.key < $1.key }) {
            let key = moduleKey(published: name)
            guard expected[key] != nil else {
                throw Chronos2Error.badWeights("unused tensor '\(name)'")
            }
            converted[key] = array
        }
        if let missing = expected.keys.sorted().first(where: { converted[$0] == nil }) {
            throw Chronos2Error.badWeights("missing tensor '\(missing)'")
        }
        for key in expected.keys.sorted() {
            guard let loaded = converted[key] else { continue }
            guard loaded.shape == expected[key] else {
                throw Chronos2Error.badWeights(
                    "tensor '\(key)' has shape \(loaded.shape), expected \(expected[key] ?? [])")
            }
        }
        try model.update(parameters: ModuleParameters.unflattened(converted), verify: .all)
        try MLXErrorGuard.evaluate(model.parameters().flattened().map(\.1))
        return converted.count
    }
}
