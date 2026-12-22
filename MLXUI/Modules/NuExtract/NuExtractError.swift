import Foundation

/// The errors NuExtract3 raises, each one plain sentence a person can act on. A flow row wraps it as "Row N failed: …"; the
/// Run screen shows it in its error bar.
nonisolated enum NuExtractError: Error, CustomStringConvertible, LocalizedError, Equatable {
    case emptyInput
    case invalidTemplate
    case inputTooLong(tokens: Int, limit: Int)
    case unreadableTemplate
    case replyCutOff(limit: Int)
    case replyNotJSON
    case missingTemplate
    case unreadableImage
    /// A caller passed a template to a model that doesn't extract.
    case notAnExtractionModel(String)

    var description: String {
        switch self {
        case .emptyInput:
            return "There's nothing to extract from. Add some text or choose an image."
        case .invalidTemplate:
            return "The template isn't valid JSON. It must be an object such as {\"total\": \"number\"}."
        case .inputTooLong(let tokens, let limit):
            return "The document is too long: this request is \(tokens) tokens and the limit is \(limit). Shorten it and try again."
        case .unreadableTemplate:
            return "The model's chat template couldn't be read. Reinstall the model and try again."
        case .replyCutOff(let limit):
            return "The answer was longer than \(limit) tokens and was cut off, so nothing was kept. Ask for fewer fields or use a shorter document."
        case .replyNotJSON:
            return "The model's answer wasn't valid JSON, so nothing was kept. Try again with a simpler template."
        case .missingTemplate:
            return "Add a template that lists the fields to extract."
        case .unreadableImage:
            return "That image couldn't be opened. Choose a PNG, JPEG, HEIC or TIFF file."
        case .notAnExtractionModel(let name):
            return "\(name) doesn't take an extraction template. Use NuExtract3."
        }
    }

    var errorDescription: String? { description }
}
