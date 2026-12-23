import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// Lets Qwen3.5's full-attention layers see the whole text in both directions, as this model was trained. The package takes
/// the attention mask from the cache it is given, so this stores nothing and asks for no mask. The linear layers ignore it
/// and stay one-way, which is also how the model was trained.
nonisolated final class DeciderFlashTwoWayCache: BaseKVCache {
    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) { (keys, values) }

    override func makeMask(
        n: Int, windowSize: Int?, returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode { .none }
}

/// The Qwen3.5 text model with its vocabulary output replaced by a pass-through (`ClefIdentityHead`), so a call returns the
/// final hidden states.
nonisolated struct DeciderFlashBackbone {
    let model: Qwen35TextModel

    /// `weights` are named as in the checkpoint, without the `model.` prefix.
    init(textConfig: [String: Any], weights: [String: MLXArray], quantization: (groupSize: Int, bits: Int)?) throws {
        let model = try Self.emptyModel(textConfig)

        var named = Dictionary(uniqueKeysWithValues: weights.map { ("model.\($0.key)", $0.value) })
        if let quantization {
            quantize(model: model) { path, _ in
                named["\(path).scales"] != nil ? (quantization.groupSize, quantization.bits, .affine) : nil
            }
        }
        named["lm_head.weight"] = MLXArray.zeros([1, model.configuration.hiddenSize])
        try model.update(parameters: ModuleParameters.unflattened(named), verify: .all)
        eval(model)
        self.model = model
    }

    private static func emptyModel(_ textConfig: [String: Any]) throws -> Qwen35TextModel {
        var config = textConfig
        config["tie_word_embeddings"] = false   // a tied output can't be replaced
        let decoded = try JSONDecoder().decode(
            Qwen35TextConfiguration.self, from: JSONSerialization.data(withJSONObject: config))
        let model = Qwen35TextModel(decoded)
        model.update(modules: ModuleChildren.unflattened(["lm_head": ClefIdentityHead(hiddenSize: decoded.hiddenSize)]))
        return model
    }

    /// The parameters a checkpoint must hold, named as in one, before any quantization. For the tests.
    static func shapes(textConfig: [String: Any]) throws -> [(String, MLXArray)] {
        try emptyModel(textConfig).parameters().flattened()
            .filter { $0.0.hasPrefix("model.") }.map { (String($0.0.dropFirst(6)), $0.1) }
    }

    /// `[tokens, hidden size]`.
    func hiddenStates(_ ids: [Int], twoWay: Bool = true) -> MLXArray {
        let tokens = MLXArray(ids.map { Int32($0) }).reshaped(1, ids.count)
        let caches: [KVCache]? = twoWay ? model.kvHeads.map { _ in DeciderFlashTwoWayCache() } : nil
        return model(tokens, cache: caches).squeezed(axis: 0)
    }
}

/// Decider Flash 1.3: one forward pass per question, then a small answer head read at the last token.
///
/// `@unchecked Sendable`: the weights are evaluated at load, and each question's graph is built and read inside one call.
nonisolated final class DeciderFlashEngine: @unchecked Sendable {
    /// The official code allows 32,768. The lower limit keeps memory and waiting time reasonable on a small Mac. Longer text
    /// is refused, not cut, as in the official code.
    static let maxInputTokens = 8_192

    private let backbone: DeciderFlashBackbone
    private let readout: MLXArray
    private let temperature: Double
    private let input: DeciderFlashInput

    private init(backbone: DeciderFlashBackbone, readout: MLXArray, temperature: Double, input: DeciderFlashInput) {
        self.backbone = backbone
        self.readout = readout
        self.temperature = temperature
        self.input = input
    }

    static func load(from directory: URL) async throws -> DeciderFlashEngine {
        guard FileManager.default.fileExists(atPath: directory.path) else {
            throw StageError.modelNotInstalled(id: directory.lastPathComponent)
        }
        let input = try await DeciderFlashInput.load(from: directory)
        let file = { (name: String) in directory.appendingPathComponent(name) }
        let config = try JSONSerialization.jsonObject(with: Data(contentsOf: file("config.json"))) as? [String: Any]
        guard let text = config?["text_config"] as? [String: Any], let readout = try MLX.loadArrays(url: file("readout.safetensors"))["weight"],
              readout.dim(0) == DeciderFlashPrompt.maxOptions else { throw DeciderFlashError.unexpectedFiles }
        let backbone = try DeciderFlashBackbone(
            textConfig: text, weights: MLX.loadArrays(url: file("weights.safetensors")),
            quantization: DeciderFlashCheckpoint.quantization)
        let head = readout.asType(.float32)
        eval(head)
        return DeciderFlashEngine(backbone: backbone, readout: head, temperature: input.config.temperature, input: input)
    }

    func answer(state: String, question: DeciderFlashQuestion) throws -> LayaAnswer {
        let ids = try input.tokenIDs(state: state, question: question)
        let hidden = backbone.hiddenStates(ids)
        let last = hidden[(ids.count - 1) ..< ids.count].asType(.float32)
        let logits = matmul(last, readout[0 ..< question.options.count].transposed())
        let probabilities = softmax(logits / Float(temperature), axis: -1)
        return question.answer(try MLXErrorGuard.read(probabilities, as: Float.self).map(Double.init))
    }
}

/// Turns a text and a question into the model's tokens. Needs no weights, so the tests can check it on its own.
nonisolated struct DeciderFlashInput {
    struct Config: Decodable {
        /// The letters an answer can have, in the order of the answer head's rows.
        let codes: [String]
        /// Divides the logits, so the percentages are calibrated.
        let temperature: Double
    }

    let config: Config
    private let tokenizer: any MLXLMCommon.Tokenizer
    private let separator: Int
    private let marker: Int

    static func load(from directory: URL) async throws -> DeciderFlashInput {
        let config = try JSONDecoder().decode(
            Config.self, from: Data(contentsOf: directory.appendingPathComponent("decision_config.json")))
        let tokenizer = try await HFTokenizerLoader().load(from: directory)
        guard config.codes.count == DeciderFlashPrompt.maxOptions, config.temperature > 0, let separator = tokenizer.convertTokenToId(DeciderFlashPrompt.separator),
              let marker = tokenizer.convertTokenToId(DeciderFlashPrompt.marker) else { throw DeciderFlashError.unexpectedFiles }
        return DeciderFlashInput(config: config, tokenizer: tokenizer, separator: separator, marker: marker)
    }

    func tokenIDs(state: String, question: DeciderFlashQuestion) throws -> [Int] {
        guard !state.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw DeciderFlashError.emptyText }
        let ids = tokenizer.encode(text: DeciderFlashPrompt.context(state), addSpecialTokens: false) + [separator]
            + tokenizer.encode(text: DeciderFlashPrompt.question(question, codes: config.codes), addSpecialTokens: false) + [marker]
        guard ids.count <= DeciderFlashEngine.maxInputTokens else { throw DeciderFlashError.inputTooLong(tokens: ids.count) }
        return ids
    }
}
