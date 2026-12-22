import Foundation
import MLXLMCommon

/// IK-4: Inkling reads at most `InklingPrompt.maxInputTokens`, and the tool declarations share that window with the
/// conversation. This builds the `ChatToolSet.ToolTokenBudget` that keeps the declarations inside what is left.
nonisolated enum InklingToolBudget {
    /// Kept free for the reply's tool results and the turn's own framing.
    static let reserveTokens = 512
    /// The most an image can cost: its grid is at most (maxEdge / patch)^2 patches (InklingVision).
    static let imageTokens = (InklingVision.maxEdge / InklingVision.patch) * (InklingVision.maxEdge / InklingVision.patch)

    /// Tokens for `text`: the real tokenizer's, else a conservative estimate (rounded up, never under).
    typealias Counter = @Sendable (String) -> Int

    static func estimate(_ text: String) -> Int { (text.utf8.count + 2) / 3 }

    /// What the declarations may use: the window, less the reserve, the conversation as rendered (system block, history,
    /// the new prompt) and one image if the turn carries one. Never negative.
    static func declarationLimit(messages: [Chat.Message], hasImage: Bool, count: Counter) -> Int {
        let conversation = (try? InklingPrompt.render(messages, tools: nil)).map(count) ?? Int.max / 2
        let fixed = conversation + (hasImage ? imageTokens : 0)
        return max(0, InklingPrompt.maxInputTokens - reserveTokens - fixed)
    }

    static func budget(messages: [Chat.Message], hasImage: Bool, count: @escaping Counter)
        -> ChatToolSet.ToolTokenBudget {
        ChatToolSet.ToolTokenBudget(
            limit: declarationLimit(messages: messages, hasImage: hasImage, count: count),
            declarationTokens: { tools in
                guard let block = try? InklingPrompt.declarationBlock(tools.map(\.toolSpec)) else { return Int.max }
                return count(block)
            })
    }

    /// The counter for the model in `directory`: its own tokenizer (loaded once per directory), else the estimate.
    static func counter(directory: URL) async -> Counter {
        guard let tokenizer = await TokenizerCache.shared.tokenizer(for: directory) else { return { estimate($0) } }
        return { tokenizer.encode(text: $0, addSpecialTokens: false).count }
    }

    private actor TokenizerCache {
        static let shared = TokenizerCache()
        private var loaded: [URL: any Tokenizer] = [:]

        func tokenizer(for directory: URL) async -> (any Tokenizer)? {
            if let hit = loaded[directory] { return hit }
            guard let tokenizer = try? await HFTokenizerLoader().load(from: directory) else { return nil }
            loaded[directory] = tokenizer
            return tokenizer
        }
    }
}
