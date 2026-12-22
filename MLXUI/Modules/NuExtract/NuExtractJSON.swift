import Foundation

/// The JSON NuExtract3 is given and gives back.
nonisolated enum NuExtractJSON {

    /// A template must be a non-empty JSON object: the reply mirrors its shape.
    static func validateTemplate(_ template: String) throws {
        guard !template.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw NuExtractError.missingTemplate }
        guard let object = try? JSONSerialization.jsonObject(with: Data(template.utf8)) as? [String: Any],
              !object.isEmpty else { throw NuExtractError.invalidTemplate }
    }

    /// The model's reply as JSON text, or an error. The card notes that a reply can arrive inside a code fence, so one
    /// wrapping fence is removed; anything else that isn't exactly one JSON object or array is refused, never repaired.
    static func validatedReply(_ reply: String) throws -> String {
        var text = reply.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.hasPrefix("```"), text.hasSuffix("```"), text.count > 6 {
            text = String(text.dropFirst(3).dropLast(3))
            if text.hasPrefix("json") { text = String(text.dropFirst(4)) }
            text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard (try? JSONSerialization.jsonObject(with: Data(text.utf8))) != nil else { throw NuExtractError.replyNotJSON }
        return text
    }

    /// `text` as a JSON string literal, quotes included. Slashes and non-ASCII letters stay as they are.
    static func quoted(_ text: String) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .withoutEscapingSlashes
        guard let data = try? encoder.encode(text) else { return "\"\"" }
        return String(decoding: data, as: UTF8.self)
    }

    /// Valid JSON with every number written as a string, so `JSONSerialization` can't change its digits (`12.40` stays
    /// `12.40`, a 20-digit reference keeps every digit).
    static func quotingNumbers(_ json: String) -> String {
        var out: [UInt8] = []
        var inString = false, escaped = false, inNumber = false
        for byte in json.utf8 {
            if inString {
                out.append(byte)
                if escaped { escaped = false } else if byte == 0x5C { escaped = true } else if byte == 0x22 { inString = false }
                continue
            }
            let startsNumber = byte == 0x2D || (0x30...0x39).contains(byte)
            let continuesNumber = startsNumber || byte == 0x2B || byte == 0x2E || byte == 0x45 || byte == 0x65
            if inNumber, !continuesNumber { out.append(0x22); inNumber = false }
            if !inNumber, startsNumber { out.append(0x22); inNumber = true }
            if byte == 0x22 { inString = true }
            out.append(byte)
        }
        if inNumber { out.append(0x22) }
        return String(decoding: out, as: UTF8.self)
    }
}
