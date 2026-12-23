import Foundation
import MLX
import MLXNN

// MC6-6: planner codes -> the DiT's `src_latents` (upstream: `ResidualFSQ.get_output_from_indices` + `AudioTokenDetokenizer`, in the turbo checkpoint under
// `tokenizer.quantizer.project_out.*` and `detokenizer.*`). 5 codes per second become 25 latent frames per second. Reference: `Fixtures/MC6/mc6_detok_tiny.safetensors`.

nonisolated final class AceStepDetokenizerNetwork: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Linear
    @ParameterInfo(key: "special_tokens") var specialTokens: MLXArray
    let layers: [AceStepEncoderLayer]
    let norm: RMSNorm
    @ModuleInfo(key: "proj_out") var projOut: Linear
    let config: AceStepConditionConfig

    init(_ c: AceStepConditionConfig, layerCount: Int, latentChannels: Int) {
        config = c
        _embedTokens.wrappedValue = Linear(c.hiddenSize, c.hiddenSize, bias: true)
        _specialTokens.wrappedValue = MLXArray.zeros([1, AceStepDetokenizer.framesPerCode, c.hiddenSize])
        layers = (0 ..< layerCount).map { AceStepEncoderLayer(c, sliding: c.slidingLayers[$0]) }
        norm = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _projOut.wrappedValue = Linear(c.hiddenSize, latentChannels, bias: true)
        super.init()
    }

    /// `[1, N, hidden]` -> `[1, 5N, channels]`: each code is spread over 5 frames that attend to each other only.
    func callAsFunction(_ quantized: MLXArray) -> MLXArray {
        let n = quantized.dim(1), frames = AceStepDetokenizer.framesPerCode
        let embedded = embedTokens(quantized).reshaped(n, 1, config.hiddenSize)
        let h = aceStepRunEncoder(layers: layers, config: config, embedded: embedded + specialTokens.asType(embedded.dtype), keyMask: nil)
        return projOut(norm(h)).reshaped(1, n * frames, -1)
    }
}

nonisolated struct AceStepDetokenizer {
    static let framesPerCode = 5
    static let levels = [8, 8, 8, 5, 5, 5]
    static let projectionNames = ["tokenizer.quantizer.project_out.weight", "tokenizer.quantizer.project_out.bias"]
    static let prefix = "detokenizer."

    private let network: AceStepDetokenizerNetwork
    private let projection: Linear

    /// `weights` under the turbo file's names. Strict: a missing or unused tensor is named.
    init(configJSON: Data, weights: [String: MLXArray]) throws {
        var object = try JSONSerialization.jsonObject(with: configJSON) as? [String: Any] ?? [:]
        func int(_ key: String, _ fallback: Int) -> Int { (object[key] as? NSNumber)?.intValue ?? fallback }
        // The shared layer code reads its config from the condition encoder's; only the layer count is this network's own.
        let layers = int("num_attention_pooler_hidden_layers", 2), channels = int("audio_acoustic_hidden_dim", 64)
        for key in ["num_lyric_encoder_hidden_layers", "num_timbre_encoder_hidden_layers"] { object[key] = layers }
        let config = try AceStepConditionConfig(json: JSONSerialization.data(withJSONObject: object))
        let network = AceStepDetokenizerNetwork(config, layerCount: layers, latentChannels: channels)
        var detokenizer: [String: MLXArray] = [:]
        for (name, value) in weights where name.hasPrefix(Self.prefix) { detokenizer[String(name.dropFirst(Self.prefix.count))] = value }
        try AceStepWeights.checkStrict(actual: weights.keys, expected: network.parameters().flattened().map { Self.prefix + $0.0 } + Self.projectionNames)
        try network.update(parameters: ModuleParameters.unflattened(detokenizer), verify: [.all])
        guard let weight = weights[Self.projectionNames[0]], let bias = weights[Self.projectionNames[1]] else {
            throw AceStepWeightsError.missingTensor(Self.projectionNames[0])
        }
        projection = Linear(weight: weight, bias: bias)
        self.network = network
        eval(network, projection)
    }

    /// FSQ: a code's six digits, each spread evenly over -1 ... 1 (`ResidualFSQ` sets `preserve_symmetry`, so the top digit is exactly 1). Row-major `[codes.count, 6]`.
    static func values(_ codes: [Int]) throws -> [Float] {
        var out: [Float] = []
        out.reserveCapacity(codes.count * levels.count)
        for code in codes {
            guard (0 ..< AceStepPlannerVocabulary.codebookSize).contains(code) else { throw AceStepPlannerError.badCode(code) }
            var rest = code
            for level in levels {
                out.append(Float(rest % level) * (2 / Float(level - 1)) - 1)
                rest /= level
            }
        }
        return out
    }

    /// `[1, N, hidden]`.
    func quantized(_ codes: [Int]) throws -> MLXArray {
        guard !codes.isEmpty else { throw AceStepEngineError.emptyTokens("audio codes") }
        return projection(MLXArray(try Self.values(codes), [1, codes.count, Self.levels.count]).asType(projection.weight.dtype))
    }

    /// `[1, 5N, 64]`.
    func latents(_ codes: [Int]) throws -> MLXArray { network(try quantized(codes)) }

    /// Exactly `frames` frames `[frames, 64]`: cut when longer, continued with the start of the silence latent when shorter.
    static func fit(_ latents: MLXArray, frames: Int, silence: MLXArray) -> MLXArray {
        let have = latents.dim(1), flat = latents.reshaped(have, latents.dim(2))
        if have >= frames { return flat[0 ..< frames] }
        return concatenated([flat, AceStepSilenceLatent.slice(silence, length: frames - have).asType(flat.dtype)], axis: 0)
    }
}

extension AceStepWeights {
    /// The two groups the planner path needs beyond `readTurbo`'s, which keeps refusing them for the no-planner path.
    nonisolated static func loadDetokenizer(directory: URL) throws -> [String: MLXArray] {
        let index = try SafetensorsIndex(url: url(turboPath, in: directory))
        for name in AceStepDetokenizer.projectionNames where index.entries[name] == nil { throw AceStepWeightsError.missingTensor(name) }
        return try index.read(index.names(withPrefixes: [AceStepDetokenizer.prefix], exact: AceStepDetokenizer.projectionNames))
    }
}
