import Foundation

/// IK-Q1: Inkling honours only temperature and max tokens (max tokens clamped to `InklingPrompt.maxOutputTokens`).
/// One place decides what reaches `InklingEngine`, so the Generation section's labels and the run agree.
nonisolated enum InklingGeneration {
    /// What runs when nothing is set.
    static let defaultTemperature: Float = 0
    static let maxTokensRange = 1...InklingPrompt.maxOutputTokens

    /// True when `hfModelID` is the Inkling repository (compare HF ids, never slugs).
    static func isInkling(hfModelID: String) -> Bool { hfModelID == InklingEngine.repository }

    /// The temperature and token cap handed to `InklingEngine`. `fallbackMaxTokens` is the caller's own default.
    static func parameters(
        from settings: ChatGenerationSettings?, fallbackMaxTokens: Int = InklingPrompt.maxOutputTokens
    ) -> (temperature: Float, maxTokens: Int) {
        let requested = settings?.maxTokens ?? fallbackMaxTokens
        let clamped = min(max(requested, maxTokensRange.lowerBound), maxTokensRange.upperBound)
        return (settings?.temperature ?? defaultTemperature, clamped)
    }
}
