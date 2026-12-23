import Foundation
import Hub
import Tokenizers

// MC6-4 / MC6-5: the planner's text side, a port of `ace-step/ACE-Step-1.5` @ ca1e85f (`acestep/llm_inference.py`: `build_formatted_prompt`,
// `build_formatted_prompt_with_cot`, `_build_unconditional_prompt`, `parse_lm_output`, `_format_metadata_as_cot`). Reference: `Fixtures/MC6/mc6_planner.json`.

nonisolated enum AceStepPlannerError: Error, Equatable, CustomStringConvertible, LocalizedError {
    case unexpectedTokenizer(String)
    case stuck(String)
    case badCode(Int)

    var description: String {
        switch self {
        case .unexpectedTokenizer(let why): return "The ACE-Step planner's tokenizer is not the expected one (\(why))."
        case .stuck(let state): return "The ACE-Step planner could not continue its plan (\(state))."
        case .badCode(let code): return "The ACE-Step planner produced an audio code outside its range (\(code))."
        }
    }
    var errorDescription: String? { description }
}

// MARK: - Token ids

nonisolated enum AceStepPlannerVocabulary {
    static let endOfTurn = 151_645        // <|im_end|>, the planner's EOS
    static let pad = 151_643              // <|endoftext|>
    static let firstAudioCode = 151_669   // <|audio_code_0|>
    /// The vocabulary holds codes up to 65,534; the codebook has 64,000 entries (8*8*8*5*5*5) and only those are ever generated.
    static let codebookSize = 64_000
    static let addedCodes = 65_535

    static func code(for token: Int) -> Int? {
        let code = token - firstAudioCode
        return (0 ..< codebookSize).contains(code) ? code : nil
    }

    /// `<|audio_code_N|>` for any audio-code id, also the unusable ones past the codebook.
    static func codeText(_ token: Int) -> String? {
        let code = token - firstAudioCode
        return (0 ..< addedCodes).contains(code) ? "<|audio_code_\(code)|>" : nil
    }
}

nonisolated protocol AceStepPlannerTokenizing: Sendable {
    func encode(_ text: String) -> [Int]
    func decode(_ tokens: [Int]) -> String
}

/// The planner's `tokenizer.json`. Its 65,535 audio-code tokens are left out while loading (their ids are contiguous, so `AceStepPlannerVocabulary` maps them):
/// swift-transformers would otherwise build one regular expression with 65,000 alternatives.
nonisolated struct AceStepPlannerTokenizer: AceStepPlannerTokenizing, @unchecked Sendable {
    private let tokenizer: any Tokenizer

    init(file: URL) throws {
        guard FileManager.default.fileExists(atPath: file.path) else {
            throw AceStepWeightsError.missingFile("\(AceStepPlannerAddOn.folderName)/\(file.lastPathComponent)")
        }
        let data = try HubApi.shared.configuration(fileURL: file)   // reads the local file; no network
        var root = data.dictionary(or: [:])
        var kept: [Config] = []
        var codes = 0
        for token in data["addedTokens"].array(or: []) {
            guard let content = token["content"].string(), content.hasPrefix("<|audio_code_") else { kept.append(token); continue }
            guard let id = token["id"].integer(), AceStepPlannerVocabulary.codeText(id) == content else {
                throw AceStepPlannerError.unexpectedTokenizer("\(content) has an unexpected id")
            }
            codes += 1
        }
        guard codes == AceStepPlannerVocabulary.addedCodes else { throw AceStepPlannerError.unexpectedTokenizer("\(codes) audio codes") }
        root["added_tokens"] = Config(kept)
        let config = Config(["tokenizer_class": Config("Qwen2Tokenizer"), "eos_token": Config("<|im_end|>"),
                             "pad_token": Config("<|endoftext|>"), "clean_up_tokenization_spaces": Config(false)] as [String: Config])
        tokenizer = try AutoTokenizer.from(tokenizerConfig: config, tokenizerData: Config(root))
        guard encode("<|im_end|>") == [AceStepPlannerVocabulary.endOfTurn] else { throw AceStepPlannerError.unexpectedTokenizer("no <|im_end|>") }
    }

    func encode(_ text: String) -> [Int] { tokenizer.encode(text: text, addSpecialTokens: false) }

    func decode(_ tokens: [Int]) -> String {
        var out = "", run: [Int] = []
        func flush() { if !run.isEmpty { out += tokenizer.decode(tokens: run, skipSpecialTokens: false); run = [] } }
        for token in tokens {
            if let text = AceStepPlannerVocabulary.codeText(token) { flush(); out += text } else { run.append(token) }
        }
        flush()
        return out
    }
}

// MARK: - Prompts

nonisolated enum AceStepPlannerPrompt {
    /// Upstream's `DEFAULT_LM_INSTRUCTION`. The DiT's text prompt carries it too once there are codes (readme T26).
    static let instruction = "Generate audio semantic tokens based on the given conditions:"
    static let negativePrompt = "NO USER INPUT"

    private static func chat(user: String) -> String {
        "<|im_start|>system\n# Instruction\n\(instruction)\n\n<|im_end|>\n<|im_start|>user\n\(user)<|im_end|>\n<|im_start|>assistant\n"
    }

    /// Phase 1: write the plan.
    static func plan(caption: String, lyrics: String) -> String { chat(user: "# Caption\n\(caption)\n\n# Lyric\n\(lyrics)\n") }

    /// Phase 2: write the audio codes that follow `cot`.
    static func codes(caption: String, lyrics: String, cot: String) -> String { plan(caption: caption, lyrics: lyrics) + cot + "\n\n" }

    /// Phase 2's unconditional side.
    static let unconditional = chat(user: negativePrompt) + "<think>\n\n</think>\n\n"
}

// MARK: - Plan metadata

/// What the planner decided about the song. Values are the planner's own text; `bpm` and `duration` are digits when it wrote a number.
nonisolated struct AceStepPlanMetadata: Sendable, Equatable {
    var bpm: String?
    var caption: String?
    var duration: String?
    var keyscale: String?
    var language: String?
    var timesignature: String?

    /// `parse_lm_output`. The planner ends its turn in place of `</think>` (readme T27), so the text usually has no closing tag.
    init(parsing output: String) {
        self.init()
        var text = output
        if let open = output.range(of: "<think>"), let close = output.range(of: "</think>", range: open.upperBound ..< output.endIndex) {
            text = String(output[open.upperBound ..< close.lowerBound])
        }
        if text.trimmed.isEmpty || text == output {
            text = output.range(of: "<|audio_code_").map { String(output[..<$0.lowerBound]) } ?? output
        }
        var key: String?, lines: [String] = []
        func save() {
            if let key, !lines.isEmpty { set(key, lines.joined(separator: "\n")) }
            key = nil
            lines = []
        }
        for line in text.trimmed.newlineSeparated {
            guard !line.trimmed.hasPrefix("<"), let first = line.unicodeScalars.first else { continue }
            if !CharacterSet.whitespacesAndNewlines.contains(first), let colon = line.unicodeScalars.firstIndex(of: ":") {
                save()
                key = String(line[..<colon]).trimmed.lowercased()
                let value = String(line.unicodeScalars[line.unicodeScalars.index(after: colon)...])
                if !value.trimmed.isEmpty { lines.append(value) }
            } else if first == " " || first == "\t", key != nil {
                lines.append(line)
            }
        }
        save()
    }

    init() {}

    private mutating func set(_ key: String, _ raw: String) {
        let value = raw.trimmed
        switch key {
        case "bpm": bpm = Int(value).map(String.init) ?? value
        case "caption": caption = raw.newlineSeparated.map(\.trimmed).filter { !$0.isEmpty }.joined(separator: " ")
        case "duration": duration = Int(value).map(String.init) ?? value
        case "keyscale": keyscale = value
        case "language": language = value
        case "timesignature": timesignature = value
        default: break   // genres and unknown fields are not used
        }
    }

    /// `_format_metadata_as_cot`: the plan written back as YAML, the form the planner was trained on (readme T28). Phase 2 reads this, not the planner's own text.
    var cotText: String {
        var lines: [String] = []
        func add(_ key: String, _ value: String?, number: Bool = false) {
            guard let value else { return }
            lines.append(PlannerYAML.line(key: key, value: value, isNumber: number && Int(value) != nil))
        }
        add("bpm", bpm, number: true)
        add("caption", caption)
        add("duration", duration, number: true)
        add("keyscale", keyscale)
        add("language", language)
        add("timesignature", timesignature.map { $0.hasSuffix("/4") ? String($0.prefix { $0 != "/" }) : $0 })
        return "<think>\n\(lines.joined(separator: "\n"))\n</think>"
    }
}

private extension String {
    nonisolated var trimmed: String { trimmingCharacters(in: .whitespacesAndNewlines) }
    /// Python's `split("\n")`: by scalar, so a `\r\n` (one Swift `Character`) splits too.
    nonisolated var newlineSeparated: [String] { unicodeScalars.split(separator: "\n", omittingEmptySubsequences: false).map(String.init) }
}

// MARK: - YAML

/// PyYAML 6's `dump(allow_unicode=True)` for one `key: scalar` line of a block mapping: same quoting rules, same folding at 80 columns with a 2-space indent.
/// Values never hold line breaks (captions are joined into one line first; stray Unicode line separators become spaces).
nonisolated enum PlannerYAML {
    private static let width = 80, indent = "  "

    static func line(key: String, value: String, isNumber: Bool) -> String {
        if isNumber { return "\(key): \(value)" }
        // Upstream turns a digits-only string into an int.
        if !value.isEmpty, value.unicodeScalars.allSatisfy({ ("0" ... "9").contains($0) }) {
            let digits = String(value.drop { $0 == "0" })
            return "\(key): \(digits.isEmpty ? "0" : digits)"
        }
        let text = value.unicodeScalars.map { "\n\u{85}\u{2028}\u{2029}".unicodeScalars.contains($0) ? " " : $0 }
        var writer = Writer(out: "\(key): ".unicodeScalars.map { $0 }, column: key.unicodeScalars.count + 1)
        switch style(text) {
        case .plain: writer.plain(text)
        case .single: writer.single(text)
        case .double: writer.double(text)
        }
        var out = String.UnicodeScalarView()
        out.append(contentsOf: writer.out)
        return String(out)
    }

    private enum Style { case plain, single, double }

    private static func isBlank(_ s: Unicode.Scalar) -> Bool { s == " " || s == "\t" || s == "\r" || s == "\0" }

    private static func isPrintable(_ s: Unicode.Scalar) -> Bool {
        let v = s.value
        return (0x20 ... 0x7E).contains(v) || (((0xA0 ... 0xD7FF).contains(v) || (0xE000 ... 0xFFFD).contains(v) || (0x10000 ..< 0x10FFFF).contains(v)) && v != 0xFEFF)
    }

    /// `analyze_scalar` + `choose_scalar_style` for a block mapping value.
    private static func style(_ t: [Unicode.Scalar]) -> Style {
        guard let first = t.first, let last = t.last else { return .single }
        if !t.allSatisfy(isPrintable) { return .double }
        func blank(at i: Int) -> Bool { i >= t.count || isBlank(t[i]) }
        var indicator = t.starts(with: "---".unicodeScalars) || t.starts(with: "...".unicodeScalars)
        if "#,[]{}&*!|>'\"%@`".unicodeScalars.contains(first) { indicator = true }
        if first == "?" || first == ":" || first == "-", blank(at: 1) { indicator = true }
        for i in t.indices.dropFirst() where (t[i] == ":" && blank(at: i + 1)) || (t[i] == "#" && isBlank(t[i - 1])) { indicator = true }
        var scalars = String.UnicodeScalarView()
        scalars.append(contentsOf: t)
        return indicator || first == " " || last == " " || resolvesToAnotherType(String(scalars)) ? .single : .plain
    }

    /// The YAML 1.1 implicit types PyYAML would read an unquoted value as.
    private static let otherTypes = [
        "yes|Yes|YES|no|No|NO|true|True|TRUE|false|False|FALSE|on|On|ON|off|Off|OFF",
        #"[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?|\.[0-9][0-9_]*(?:[eE][-+][0-9]+)?|[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN)"#,
        "[-+]?0b[0-1_]+|[-+]?0[0-7_]+|[-+]?(?:0|[1-9][0-9_]*)|[-+]?0x[0-9a-fA-F_]+|[-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+",
        "<<|~|null|Null|NULL|=|!|&|\\*",
        #"[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]|[0-9][0-9][0-9][0-9]-[0-9][0-9]?-[0-9][0-9]?(?:[Tt]|[ \t]+)[0-9][0-9]?:[0-9][0-9]:[0-9][0-9](?:\.[0-9]*)?(?:[ \t]*(?:Z|[-+][0-9][0-9]?(?::[0-9][0-9])?))?"#,
    ].map { "\\A(?:\($0))\\z" }

    private static func resolvesToAnotherType(_ s: String) -> Bool { otherTypes.contains { s.range(of: $0, options: .regularExpression) != nil } }

    /// The emitter's scalar writers. `column` counts code points, as Python does.
    private struct Writer {
        var out: [Unicode.Scalar]
        var column: Int

        mutating func put(_ s: some Sequence<Unicode.Scalar>) { for c in s { out.append(c); column += 1 } }

        mutating func newLine() {
            out.append("\n")
            column = 0
            put(indent.unicodeScalars)
        }

        /// Words and runs of spaces: a single space past the width becomes a line break.
        mutating func plain(_ t: [Unicode.Scalar]) {
            column += 1   // the space after the colon, already in `out`
            words(t, quoted: false)
        }

        mutating func single(_ t: [Unicode.Scalar]) {
            column += 1
            put("'".unicodeScalars)
            words(t, quoted: true)
            put("'".unicodeScalars)
        }

        private mutating func words(_ t: [Unicode.Scalar], quoted: Bool) {
            var i = 0
            while i < t.count {
                var j = i
                if t[i] == " " {
                    while j < t.count, t[j] == " " { j += 1 }
                    if j == i + 1, column > width, i != 0, j != t.count { newLine() } else { put(t[i ..< j]) }
                } else {
                    while j < t.count, t[j] != " " { put(quoted && t[j] == "'" ? [t[j], t[j]] : [t[j]]); j += 1 }
                }
                i = j
            }
        }

        mutating func double(_ t: [Unicode.Scalar]) {
            column += 1
            put("\"".unicodeScalars)
            var start = 0, end = 0
            while end <= t.count {
                let ch: Unicode.Scalar? = end < t.count ? t[end] : nil
                if ch.map({ needsEscape($0) }) ?? true {
                    if start < end { put(t[start ..< end]); start = end }
                    if let ch { put(escape(ch).unicodeScalars); start = end + 1 }
                }
                if end > 0, end < t.count - 1, ch == " " || start >= end, column + (end - start) > width {
                    if start < end { put(t[start ..< end]); start = end }
                    put("\\".unicodeScalars)
                    newLine()
                    if t[start] == " " { put("\\".unicodeScalars) }
                }
                end += 1
            }
            put("\"".unicodeScalars)
        }

        private func needsEscape(_ s: Unicode.Scalar) -> Bool {
            let v = s.value
            if s == "\"" || s == "\\" || v == 0xFEFF { return true }
            return !((0x20 ... 0x7E).contains(v) || (0xA0 ... 0xD7FF).contains(v) || (0xE000 ... 0xFFFD).contains(v))
        }

        private func escape(_ s: Unicode.Scalar) -> String {
            let named: [UInt32: String] = [0: "0", 7: "a", 8: "b", 9: "t", 10: "n", 11: "v", 12: "f", 13: "r", 27: "e", 0x22: "\"", 0x5C: "\\"]
            if let n = named[s.value] { return "\\" + n }
            switch s.value {
            case ...0xFF: return String(format: "\\x%02X", s.value)
            case ...0xFFFF: return String(format: "\\u%04X", s.value)
            default: return String(format: "\\U%08X", s.value)
            }
        }
    }
}
