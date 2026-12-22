import Foundation
import MLX
import MLXLMCommon

nonisolated enum InklingError: LocalizedError {
    case checkpoint, invalidImage, unsupportedInput, inputTooLong, incomplete, invalidToolCall, toolLimit

    var errorDescription: String? {
        switch self {
        case .checkpoint: "Inkling needs the complete pinned 2-bit checkpoint."
        case .invalidImage: "Inkling could not read this image."
        case .unsupportedInput: "Inkling accepts text and one still image per request."
        case .inputTooLong: "Inkling needs a shorter conversation or fewer tools to fit this request."
        case .incomplete: "Inkling reached its output limit before finishing its answer."
        case .toolLimit: "Inkling reached the tool-call limit for this turn."
        case .invalidToolCall: "Inkling returned a tool call with invalid arguments."
        }
    }
}

nonisolated enum InklingPrompt {
    static let imageToken = 200054
    static let stopToken = 200006
    static let maxInputTokens = 2048
    static let maxOutputTokens = 256

    static let modelRole = "<|message_model|>"
    static let end = "<|end_message|>"
    static let text = "<|content_text|>"
    static let thinking = "<|content_thinking|>"
    static let invoke = "<|content_invoke_tool_json|>"
    static let image = "<|content_image|><|unused_200054|>"
    static let stop = "<|content_model_end_sampling|>"

    static func message(_ role: String, content: String, recipient: String = "", kind: String = text) -> String {
        "<|message_\(role)|>" + recipient + kind + content + end
    }

    /// The `tool_declare` system message for `tools`, or "" when there are none. `render` and the tool-token
    /// budget (IK-4) both build it here, so what is counted is exactly what is tokenized.
    static func declarationBlock(_ tools: [ToolSpec]) throws -> String {
        guard !tools.isEmpty else { return "" }
        let definitions: [[String: Any]] = try tools.map { tool in
            let function = tool["function"] as? [String: any Sendable] ?? tool
            guard let name = function["name"] as? String else { throw InklingError.invalidToolCall }
            return [
                "name": name, "type": tool["type"] as? String ?? "function",
                "description": function["description"] as? String ?? "",
                "parameters": function["parameters"] ?? [String: String](),
            ]
        }
        return message("system", content: try json(definitions), recipient: "tool_declare",
                       kind: "<|content_xml|>")
    }

    /// Render the pinned template's short-conversation subset. The template uses
    /// Hugging Face's generation block and keyword arguments to tojson.
    static func render(_ messages: [Chat.Message], tools: [ToolSpec]?) throws -> String {
        var prompt = try declarationBlock(tools ?? [])
        let effort = message("system", content: "Thinking effort level: 0.1")
        var addedEffort = false
        for turn in messages {
            if turn.role != .system, !addedEffort {
                prompt += effort
                addedEffort = true
            }
            let role = turn.role == .assistant ? "model" : turn.role.rawValue
            guard turn.images.isEmpty || turn.role == .user || turn.role == .tool else {
                throw InklingError.unsupportedInput
            }
            for _ in turn.images { prompt += "<|message_\(role)|>" + image + end }
            prompt += message(role, content: safeText(turn.content))
            if turn.role == .assistant { prompt += stop }
        }
        if !addedEffort { prompt += effort }
        return prompt
    }

    static func safeText(_ content: String) -> String {
        content.replacingOccurrences(of: "<|", with: "< |")
    }

    static func json(_ value: Any) throws -> String {
        let encoded = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .withoutEscapingSlashes])
        return String(decoding: encoded, as: UTF8.self)
    }

    struct Response {
        var visible = ""
        var reasoning = ""
        var calls: [ToolCall] = []
        var history = ""
    }

    /// Accept only fully framed messages. The recipient must agree with the
    /// function name before the existing tool registry sees the call.
    static func parse(_ raw: String, reachedStop: Bool) throws -> Response {
        var response = Response()
        var output = raw[...]
        while let start = output.range(of: modelRole), let close = output[start.upperBound...].range(of: end) {
            let body = output[start.upperBound..<close.lowerBound]
            if body.hasPrefix(text) {
                response.visible = append(String(body.dropFirst(text.count)), to: response.visible)
            } else if body.hasPrefix(thinking) {
                response.reasoning = append(String(body.dropFirst(thinking.count)), to: response.reasoning)
            } else if let header = body.range(of: invoke),
                      !body[..<header.lowerBound].contains("<") {
                guard let data = String(body[header.upperBound...]).data(using: .utf8),
                      let call = try? JSONDecoder().decode(Invocation.self, from: data),
                      !call.name.isEmpty, body[..<header.lowerBound] == call.name else {
                    throw InklingError.invalidToolCall
                }
                response.calls.append(ToolCall(function: .init(name: call.name, arguments: call.args)))
            }
            output = output[close.upperBound...]
        }
        guard reachedStop else { throw InklingError.incomplete }
        guard !response.visible.isEmpty || !response.calls.isEmpty else { throw InklingError.incomplete }
        response.history = raw + stop
        return response
    }

    private struct Invocation: Decodable {
        let name: String
        let args: [String: JSONValue]
    }

    private static func append(_ piece: String, to text: String) -> String {
        text.isEmpty ? piece : text + "\n" + piece
    }
}

nonisolated struct InklingInputProcessor: UserInputProcessor {
    let tokenizer: any Tokenizer

    func prepare(input: UserInput) async throws -> LMInput {
        guard input.images.count <= 1, input.videos.isEmpty, input.audios.isEmpty else {
            throw InklingError.unsupportedInput
        }
        let raw: String
        switch input.prompt {
        case .text(let prompt):
            raw = try InklingPrompt.render([.user(prompt, images: input.images)], tools: input.tools)
        case .chat(let messages):
            raw = try InklingPrompt.render(messages, tools: input.tools)
        case .messages(let messages):
            // Already-rendered prompt for Inkling's native tool continuation.
            guard messages.count == 1, let framed = messages.first?["inkling_prompt"] as? String else {
                throw InklingError.unsupportedInput
            }
            raw = framed
        }
        var ids = tokenizer.encode(text: raw, addSpecialTokens: false)
        let marker = ids.firstIndex(of: InklingPrompt.imageToken)
        var processed: LMInput.ProcessedImage?
        if let image = input.images.first {
            guard let marker, ids.lastIndex(of: InklingPrompt.imageToken) == marker else {
                throw InklingError.invalidImage
            }
            processed = try InklingVision.patches(image, start: marker)
            if let grid = processed?.frames?.first {
                ids.replaceSubrange(marker...marker, with: repeatElement(InklingPrompt.imageToken, count: grid.h * grid.w))
            }
        } else if marker != nil {
            throw InklingError.invalidImage
        }
        guard !ids.isEmpty, ids.count <= InklingPrompt.maxInputTokens else { throw InklingError.inputTooLong }
        return LMInput(text: .init(tokens: MLXArray(ids, [1, ids.count])), image: processed)
    }
}
