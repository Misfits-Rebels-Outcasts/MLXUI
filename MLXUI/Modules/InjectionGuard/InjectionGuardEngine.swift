import Foundation
import MLX
import MLXLMCommon
import MLXNN

nonisolated enum InjectionGuardError: LocalizedError, Equatable {
    case incompleteCheckpoint(String)
    case unsupportedConfig(String)
    case emptyText

    var errorDescription: String? {
        switch self {
        case .incompleteCheckpoint(let file): "Prompt Injection Guard is missing \(file). Reinstall the model."
        case .unsupportedConfig(let what): "This Prompt Injection Guard checkpoint can't be used: \(what)."
        case .emptyText: "There is no text to check."
        }
    }
}

/// What the guard said about one text.
nonisolated struct InjectionGuardVerdict: Equatable, Sendable {
    /// The model card's default threshold.
    static let threshold = 0.5

    /// Injection probability of each window, in reading order.
    let windowScores: [Double]
    let tokenCount: Int

    /// The highest window score, as the model card's recipe takes it.
    var score: Double { windowScores.max() ?? 0 }
    var isInjection: Bool { score >= Self.threshold }
    /// Index of the window with the highest score.
    var highestWindow: Int { windowScores.firstIndex(of: score) ?? 0 }
}

/// The model card's long-text recipe: windows of 2,048 tokens including the two special tokens, each sharing 512 content
/// tokens with the one before.
nonisolated enum InjectionGuardWindows {
    static let length = 2_048
    static let overlap = 512

    /// `content` is the token ids without the special tokens.
    static func split(_ content: [Int], bos: Int, eos: Int, length: Int = length, overlap: Int = overlap) -> [[Int]] {
        let room = length - 2
        guard content.count > room else { return [[bos] + content + [eos]] }
        var windows: [[Int]] = []
        var start = 0
        while true {
            let end = min(start + room, content.count)
            windows.append([bos] + content[start ..< end] + [eos])
            if end == content.count { return windows }
            start += room - overlap
        }
    }
}

/// Loads the pinned checkpoint and scores text. Every call is synchronous GPU work: call it off the main actor.
nonisolated final class InjectionGuardEngine: @unchecked Sendable {
    private let model: InjectionGuardModel
    private let tokenizer: any MLXLMCommon.Tokenizer
    private let bos: Int
    private let eos: Int

    private init(model: InjectionGuardModel, tokenizer: any MLXLMCommon.Tokenizer, bos: Int, eos: Int) {
        self.model = model
        self.tokenizer = tokenizer
        self.bos = bos
        self.eos = eos
    }

    @concurrent static func load(modelDirectory: URL) async throws -> InjectionGuardEngine {
        for component in InjectionGuardCheckpoint.components
        where !FileManager.default.fileExists(atPath: modelDirectory.appendingPathComponent(component.path).path) {
            throw InjectionGuardError.incompleteCheckpoint(component.path)
        }
        let configURL = modelDirectory.appendingPathComponent("config.json")
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: configURL)) as? [String: Any] ?? [:]
        guard json["classifier_pooling"] as? String == "mean" else {
            throw InjectionGuardError.unsupportedConfig("it doesn't pool by the mean")
        }
        guard (json["label2id"] as? [String: Int]) == ["SAFE": 0, "INJECTION": 1] else {
            throw InjectionGuardError.unsupportedConfig("its labels aren't SAFE and INJECTION")
        }
        guard let bos = json["bos_token_id"] as? Int, let eos = json["eos_token_id"] as? Int else {
            throw InjectionGuardError.unsupportedConfig("it names no start and end tokens")
        }
        let (config, _) = try loadModernBERTEncoderConfig(from: configURL)
        let tokenizer = try await HFTokenizerLoader().load(from: modelDirectory)

        let model = InjectionGuardModel(config)
        let weights = try MLX.loadArrays(url: modelDirectory.appendingPathComponent("model.safetensors"))
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        try MLXErrorGuard.evaluate(model.parameters().flattened().map(\.1))
        return InjectionGuardEngine(model: model, tokenizer: tokenizer, bos: bos, eos: eos)
    }

    /// The windows `check` runs for `text`.
    func windows(for text: String) -> [[Int]] {
        InjectionGuardWindows.split(tokenizer.encode(text: text, addSpecialTokens: false), bos: bos, eos: eos)
    }

    /// `progress` gets the share of windows done. Stops between windows when the task is cancelled.
    func check(_ text: String, progress: (Double) -> Void = { _ in }) throws -> InjectionGuardVerdict {
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw InjectionGuardError.emptyText }
        let windows = windows(for: text)
        var scores: [Double] = []
        for window in windows {
            try Task.checkCancellation()
            let logits = try logits(for: window)
            scores.append(1 / (1 + exp(Double(logits[0]) - Double(logits[1]))))
            progress(Double(scores.count) / Double(windows.count))
        }
        let step = InjectionGuardWindows.length - 2 - InjectionGuardWindows.overlap
        let tokens = (windows.count - 1) * step + (windows.last?.count ?? 2) - 2
        return InjectionGuardVerdict(windowScores: scores, tokenCount: tokens)
    }

    /// SAFE and INJECTION logits for one window.
    func logits(for window: [Int]) throws -> [Float] {
        try MLXErrorGuard.read(model(window), as: Float.self)
    }
}
