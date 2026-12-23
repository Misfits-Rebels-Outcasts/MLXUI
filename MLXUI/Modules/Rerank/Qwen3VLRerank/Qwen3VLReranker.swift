import CoreGraphics
import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

/// What a query is compared with: a text, an image, or an image with its caption.
nonisolated struct Qwen3VLRerankDocument: Sendable {
    var text: String?
    var image: CGImage?

    static func text(_ text: String) -> Self { Self(text: text, image: nil) }
    static func image(_ image: CGImage) -> Self { Self(text: nil, image: image) }
}

nonisolated enum Qwen3VLRerankError: LocalizedError, Equatable {
    case emptyQuery
    case emptyDocument
    case inputTooLong(tokens: Int)
    case unexpectedTokenizer

    var errorDescription: String? {
        switch self {
        case .emptyQuery: "Type a question or a search first."
        case .emptyDocument: "There is nothing to rank in this item."
        case .inputTooLong(let tokens):
            "This model reads up to \(Qwen3VLReranker.maxInputTokens.formatted()) tokens at a time, and this item needs "
                + "\(tokens.formatted()). Shorten it and try again."
        case .unexpectedTokenizer: "This model's tokenizer doesn't match its weights. Uninstall the model and install it again."
        }
    }
}

/// The prompt of the official `scripts/qwen3_vl_reranker.py` (Apache-2.0, Qwen) as its chat template renders it: no newline
/// before `<Query>:`, one before `<Document>:`, and the image before its caption.
nonisolated enum Qwen3VLRerankPrompt {
    static let defaultInstruction = "Given a search query, retrieve relevant candidates that answer the query."
    static let imagePlaceholder = "<|vision_start|><|image_pad|><|vision_end|>"
    private static let system = "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
        + "Note that the answer can only be \"yes\" or \"no\"."

    static func render(query: String, document: String?, hasImage: Bool, instruction: String = defaultInstruction) -> String {
        "<|im_start|>system\n\(system)<|im_end|>\n<|im_start|>user\n<Instruct>: \(plain(instruction))<Query>:\(plain(query))"
            + "\n<Document>:\(hasImage ? imagePlaceholder : "")\(plain(document ?? ""))<|im_end|>\n<|im_start|>assistant\n"
    }

    /// A document that spells out a control token (`<|im_end|>`, `<|image_pad|>`) must be read as text, not end the turn or
    /// claim the image's place.
    static func plain(_ text: String) -> String { text.replacingOccurrences(of: "<|", with: "< |") }
}

/// Qwen3-VL-Reranker 2B: one forward pass per (query, document) pair through the app's Qwen3-VL backbone (`Qwen3VLForward`),
/// then `sigmoid(logit("yes") - logit("no"))` at the last prompt position, as in the official script.
///
/// `@unchecked Sendable`: the weights are evaluated at load, and each pair's graph is built and read inside one `score` call.
nonisolated final class Qwen3VLReranker: @unchecked Sendable {
    /// The official script's `MAX_LENGTH`. It cuts longer input; this refuses, so a score always covers the whole document.
    static let maxInputTokens = 8_192
    static let yesTokenID = 9_693
    static let noTokenID = 2_152

    private let model: Qwen3VLEmbedModel
    private let input: Qwen3VLRerankInput

    private init(model: Qwen3VLEmbedModel, input: Qwen3VLRerankInput) {
        self.model = model
        self.input = input
    }

    static func load(from directory: URL) async throws -> Qwen3VLReranker {
        guard FileManager.default.fileExists(atPath: directory.path) else {
            throw StageError.modelNotInstalled(id: directory.lastPathComponent)
        }
        let input = try await Qwen3VLRerankInput.load(from: directory)
        return Qwen3VLReranker(model: try Qwen3VLEmbedModel.load(from: directory), input: input)
    }

    /// The relevance of `document` to `query`, 0 to 1.
    func score(query: String, document: Qwen3VLRerankDocument,
               instruction: String = Qwen3VLRerankPrompt.defaultInstruction) throws -> Double {
        let prepared = try input.prepare(query: query, document: document, instruction: instruction)
        let ids = MLXArray(prepared.tokenIDs.map { Int32($0) }).reshaped(1, prepared.tokenIDs.count)
        let hidden = try model.hiddenStates(inputIds: ids, imagePixels: prepared.pixels, imageFrames: prepared.frames)
        let last = hidden[0..., hidden.dim(1) - 1].asType(.float32)
        let logits = model.languageModel.model.embedTokens.asLinear(last)   // the checkpoint ties its output head
        let margin = logits[0, Self.yesTokenID] - logits[0, Self.noTokenID]
        return Double(try MLXErrorGuard.item(sigmoid(margin), as: Float.self))
    }
}

/// Turns a pair into the model's tokens and pixels. Needs no weights, so the tests can check it on its own.
nonisolated struct Qwen3VLRerankInput {
    struct Prepared {
        let tokenIDs: [Int]
        let pixels: MLXArray?
        let frames: [THW]?
    }

    private let tokenizer: any MLXLMCommon.Tokenizer
    private let processor: Qwen3VLProcessor
    private let configuration: Qwen3VLConfiguration

    static func load(from directory: URL) async throws -> Qwen3VLRerankInput {
        let tokenizer = try await HFTokenizerLoader().load(from: directory)
        guard tokenizer.convertTokenToId("yes") == Qwen3VLReranker.yesTokenID,
              tokenizer.convertTokenToId("no") == Qwen3VLReranker.noTokenID else { throw Qwen3VLRerankError.unexpectedTokenizer }
        func decode<T: Decodable>(_ type: T.Type, _ file: String) throws -> T {
            try JSONDecoder().decode(type, from: Data(contentsOf: directory.appendingPathComponent(file)))
        }
        return Qwen3VLRerankInput(
            tokenizer: tokenizer,
            processor: Qwen3VLProcessor(
                try decode(Qwen3VLProcessorConfiguration.self, "preprocessor_config.json"), tokenizer: tokenizer),
            configuration: try decode(Qwen3VLConfiguration.self, "config.json"))
    }

    func prepare(query: String, document: Qwen3VLRerankDocument,
                 instruction: String = Qwen3VLRerankPrompt.defaultInstruction) throws -> Prepared {
        guard !query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw Qwen3VLRerankError.emptyQuery }
        let hasText = !(document.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        guard hasText || document.image != nil else { throw Qwen3VLRerankError.emptyDocument }

        var ids = tokenizer.encode(
            text: Qwen3VLRerankPrompt.render(query: query, document: hasText ? document.text : nil,
                                             hasImage: document.image != nil, instruction: instruction),
            addSpecialTokens: false)
        var pixels: MLXArray?
        var frames: [THW]?
        if let image = document.image {
            let (processed, frame) = try processor.preprocess(images: [CIImage(cgImage: image)], processing: nil)
            pixels = processed
            frames = [frame]
            ids = try Qwen3VLEmbedder.expandImagePlaceholders(
                ids, frames: [frame], mergeSize: configuration.visionConfiguration.spatialMergeSize,
                visionStart: configuration.visionStartTokenId, imageToken: configuration.imageTokenIndex,
                visionEnd: configuration.visionEndTokenId)
        }
        guard ids.count <= Qwen3VLReranker.maxInputTokens else { throw Qwen3VLRerankError.inputTooLong(tokens: ids.count) }
        return Prepared(tokenIDs: ids, pixels: pixels, frames: frames)
    }
}
