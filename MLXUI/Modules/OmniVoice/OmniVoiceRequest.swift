import Foundation
import MLXAudioTTS

/// One run of OmniVoice: what to say, in which voice, and how carefully.
nonisolated struct OmniVoiceRequest: Sendable, Equatable {
    enum Voice: Sendable, Equatable {
        case standard
        case clone(clip: AudioBuffer, transcript: String)
        case design(String)
    }

    enum Quality: String, CaseIterable, Identifiable, Sendable {
        case fast = "Fast"
        case high = "High quality"
        var id: String { rawValue }

        var parameters: OmniVoiceGenerateParameters { self == .fast ? .fast : .highQuality }
    }

    static let maxCharacters = 2_000
    static let clipSeconds: ClosedRange<Double> = 3 ... 30

    var text: String
    var voice: Voice = .standard
    /// A language id from `OmniVoiceLanguages`, or nil to let the model work it out.
    var language: String?
    var quality: Quality = .fast
    var seed: UInt64 = 0

    /// Refuses what the model can't use, before anything is loaded, and returns the request with its text trimmed.
    func validated() throws -> OmniVoiceRequest {
        var request = self
        request.text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !request.text.isEmpty else { throw OmniVoiceError.emptyText }
        guard request.text.count <= Self.maxCharacters else { throw OmniVoiceError.textTooLong(request.text.count) }
        if let language, !OmniVoiceLanguages.contains(language) { throw OmniVoiceError.unknownLanguage(language) }
        switch voice {
        case .standard: break
        case let .clone(clip, transcript):
            let transcript = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !transcript.isEmpty else { throw OmniVoiceError.missingTranscript }
            guard clip.sampleRate > 0, Self.clipSeconds.contains(Double(clip.samples.count) / Double(clip.sampleRate)) else {
                throw OmniVoiceError.clipLength
            }
            guard clip.samples.contains(where: { abs($0) > 1e-4 }) else { throw OmniVoiceError.silentClip }
            request.voice = .clone(clip: clip, transcript: transcript)
        case let .design(description):
            request.voice = .design(try OmniVoiceDesign.normalized(description))
        }
        return request
    }
}

nonisolated enum OmniVoiceError: LocalizedError, Equatable {
    case emptyText, textTooLong(Int), unknownLanguage(String), missingTranscript, clipLength, silentClip
    case emptyDescription, unknownTrait(String), conflictingTraits(String, String), notInstalled, noAudio

    var errorDescription: String? {
        switch self {
        case .emptyText: "Type the text to speak."
        case let .textTooLong(count): "The text has \(count) characters. The limit is \(OmniVoiceRequest.maxCharacters)."
        case let .unknownLanguage(id): "OmniVoice doesn't know the language \"\(id)\"."
        case .missingTranscript: "Type exactly what is said in the voice clip."
        case .clipLength: "The voice clip must be between 3 and 30 seconds long."
        case .silentClip: "The voice clip is silent."
        case .emptyDescription: "Describe the voice, for example \"female, low pitch\"."
        case let .unknownTrait(word):
            "OmniVoice doesn't know \"\(word)\" as a voice description. Use words from the Add menu, separated by commas."
        case let .conflictingTraits(first, second): "Choose either \"\(first)\" or \"\(second)\", not both."
        case .notInstalled: "OmniVoice isn't installed completely. Uninstall it and install it again."
        case .noAudio: "OmniVoice returned no usable audio. Try another seed."
        }
    }
}

/// The voice descriptions the model was trained on (`docs/voice-design.md`, k2-fsa/OmniVoice e3c7218). It understands these
/// words, at most one per group, and Chinese dialect names, which are left out here.
nonisolated enum OmniVoiceDesign {
    struct Group: Identifiable, Sendable {
        let id: String
        let traits: [String]
    }

    static let groups: [Group] = [
        Group(id: "Gender", traits: ["male", "female"]),
        Group(id: "Age", traits: ["child", "teenager", "young adult", "middle-aged", "elderly"]),
        Group(id: "Pitch", traits: ["very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch"]),
        Group(id: "Style", traits: ["whisper"]),
        Group(id: "Accent (English text)", traits: [
            "american accent", "british accent", "australian accent", "canadian accent", "indian accent", "chinese accent",
            "korean accent", "japanese accent", "portuguese accent", "russian accent",
        ]),
    ]

    static func normalized(_ description: String) throws -> String {
        let words = description.split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }.filter { !$0.isEmpty }
        guard !words.isEmpty else { throw OmniVoiceError.emptyDescription }
        var chosen: [String: String] = [:]
        var result: [String] = []
        for word in words {
            guard let group = groups.first(where: { $0.traits.contains(word) }) else { throw OmniVoiceError.unknownTrait(word) }
            if let earlier = chosen[group.id] {
                if earlier == word { continue }
                throw OmniVoiceError.conflictingTraits(earlier, word)
            }
            chosen[group.id] = word
            result.append(word)
        }
        return result.joined(separator: ", ")
    }

    /// `description` with `trait` added, replacing another trait of the same group.
    static func adding(_ trait: String, to description: String) -> String {
        let siblings = groups.first { $0.traits.contains(trait) }?.traits ?? []
        let kept = description.split(separator: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty && !siblings.contains($0.lowercased()) }
        return (kept + [trait]).joined(separator: ", ")
    }
}

/// Text rules taken from the original model (`omnivoice/models/omnivoice.py` and `utils/text.py`, e3c7218, Apache-2.0).
nonisolated enum OmniVoiceText {
    static let tags = ["laughter", "sigh", "confirmation-en", "question-en", "question-ah", "question-oh", "question-ei",
                       "question-yi", "surprise-ah", "surprise-oh", "surprise-wa", "surprise-yo", "dissatisfaction-hnn"]

    /// The text in order, with each known tag as a piece of its own.
    static func splitAtTags(_ text: String) -> [String] {
        var pieces: [String] = []
        var rest = text[...]
        while let match = tags.compactMap({ rest.range(of: "[\($0)]") }).min(by: { $0.lowerBound < $1.lowerBound }) {
            if match.lowerBound > rest.startIndex { pieces.append(String(rest[..<match.lowerBound])) }
            pieces.append(String(rest[match]))
            rest = rest[match.upperBound...]
        }
        if !rest.isEmpty { pieces.append(String(rest)) }
        return pieces
    }

    static func combine(refText: String?, text: String) -> String {
        let spoken = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let reference = refText?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        var full = reference.isEmpty ? spoken : reference + " " + spoken
        // The original drops line breaks, which glues the last word of a line to the next one; a space reads correctly.
        full = full.replacingOccurrences(of: "[\\r\\n]+", with: " ", options: .regularExpression)
            .replacingOccurrences(of: "\u{FF08}", with: "(").replacingOccurrences(of: "\u{FF09}", with: ")")
        full = full.replacingOccurrences(of: "[ \\t]+", with: " ", options: .regularExpression)
        let han = "[\\u4e00-\\u9fff]"
        return full.replacingOccurrences(of: "(?<=\(han))\\s+|\\s+(?=\(han))", with: "", options: .regularExpression)
    }

    /// A transcript that ends in punctuation, so the model hears where the clip stops.
    static func punctuated(_ transcript: String) -> String {
        let text = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let last = text.unicodeScalars.last, !CharacterSet.punctuationCharacters.contains(last) else { return text }
        return text + (text.unicodeScalars.contains { (0x4E00 ... 0x9FFF).contains($0.value) } ? "\u{3002}" : ".")
    }

    private static let breaks = Set<Character>(".,;:!?\u{3002}\u{FF0C}\u{FF1B}\u{FF1A}\u{FF01}\u{FF1F}")
    private static let closing = Set<Character>("\"'\u{201C}\u{201D}\u{2018}\u{2019}\u{FF09}]\u{300B}>\u{300D}\u{3011}")
    private static let abbreviations: Set<String> = ["Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "Rev.", "Hon.", "Gen.",
                                                     "St.", "No.", "vs.", "etc.", "e.g.", "i.e."]

    /// Splits long text at punctuation into parts of about `limit` characters. A sentence longer than that is split at a
    /// space, and text without spaces at the limit, so no part is ever much longer than the model was trained on.
    static func parts(of text: String, limit: Int) -> [String] {
        let limit = max(1, limit)
        var sentences: [String] = []
        var current = ""
        for character in text {
            if current.isEmpty, !sentences.isEmpty, breaks.contains(character) || closing.contains(character) {
                sentences[sentences.count - 1].append(character)
                continue
            }
            current.append(character)
            guard breaks.contains(character) else { continue }
            let lastWord = current.split(whereSeparator: \.isWhitespace).last.map(String.init) ?? ""
            if character == ".", abbreviations.contains(lastWord) { continue }
            sentences.append(current)
            current = ""
        }
        if !current.isEmpty { sentences.append(current) }

        var parts: [String] = []
        var part = ""
        for piece in sentences.flatMap({ divided($0, limit: limit) }) {
            if !part.isEmpty, part.count + piece.count > limit {
                parts.append(part)
                part = ""
            }
            part += piece
        }
        if !part.isEmpty { parts.append(part) }
        // A part of one or two characters joins the one before it.
        return parts.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }.reduce(into: []) { result, next in
            if next.count < 3, let last = result.last { result[result.count - 1] = last + " " + next } else { result.append(next) }
        }
    }

    private static func divided(_ sentence: String, limit: Int) -> [String] {
        var pieces: [String] = []
        var rest = sentence[...]
        while rest.count > limit {
            let end = rest.index(rest.startIndex, offsetBy: limit)
            let cut = rest[..<end].lastIndex(where: \.isWhitespace).map { rest.index(after: $0) } ?? end
            pieces.append(String(rest[..<cut]))
            rest = rest[cut...]
        }
        if !rest.isEmpty { pieces.append(String(rest)) }
        return pieces
    }
}
