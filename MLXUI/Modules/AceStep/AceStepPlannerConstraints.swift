import Foundation

// MC6-5: which tokens the planner may write next, a port of `MetadataConstrainedLogitsProcessor` (`acestep/constrained_logits_processor.py` @ ca1e85f) for the two
// phases the app runs. Genres are always skipped there too, so that field has no state here. Pure token logic: no MLX.

/// What the sampler may pick from.
nonisolated enum AceStepPlannerChoice: Equatable, Sendable {
    case any
    /// Everything but the backtick and the audio codes (free caption text).
    case text
    case only([Int])
}

/// Phase 1, the plan:
///
///     <think>
///     bpm: 30-300
///     caption: free text, folded over indented lines
///     duration: 10-600
///     keyscale: A-G, optional accidental, major or minor
///     language: one of 51 codes
///     timesignature: 2, 3, 4 or 6
///
/// and then the end of the turn, in the place of `</think>` (readme T27).
nonisolated struct AceStepPlannerConstraints {
    enum Field: String, CaseIterable, Sendable { case bpm, caption, duration, keyscale, language, timesignature }

    enum State: Equatable, Sendable {
        case thinkTag, newlineAfterThink
        case name(Field), value(Field)
        case thinkEndTag, completed
    }

    private(set) var state = State.thinkTag
    private var position = 0
    private var valueTokens: [Int] = []
    private var captionStarted = false

    private var captionTokens = 0
    private var captionAfterNewline = false
    private var captionEnding = false
    private var pendingFieldName = ""

    private var userTokens: [Int] = []

    private let vocabulary: AceStepPlannerFieldVocabulary
    private let user: [Field: String]
    private let fields: [Field]

    /// `user` fixes a field's value (the app fixes the duration). `skipping` leaves fields out of the plan.
    init(vocabulary: AceStepPlannerFieldVocabulary, user: [Field: String] = [:], skipping: Set<Field> = []) {
        self.vocabulary = vocabulary
        self.user = user
        fields = Field.allCases.filter { !skipping.contains($0) }
    }

    static let captionLimit = 512

    // MARK: Next choice

    /// `top` is the model's own favourite token; `best` its favourite among some. Both are asked only when the answer matters.
    mutating func next(top: () throws -> Int, best: ([Int]) throws -> Int) throws -> AceStepPlannerChoice {
        if let first = userTokens.first { return .only([first]) }
        switch state {
        case .completed: return .any
        case .thinkEndTag: return .only([AceStepPlannerVocabulary.endOfTurn])
        case .thinkTag, .newlineAfterThink, .name:
            guard let token = vocabulary.longestToken(of: fixedText, from: position) else { throw AceStepPlannerError.stuck("\(state)") }
            return .only([token])
        case .value(let field):
            if let value = user[field], valueTokens.isEmpty, !captionStarted {
                userTokens = vocabulary.encode(" \(value)\n")
                if let first = userTokens.first { return .only([first]) }
            }
            return field == .caption ? try caption(top: top) : try fieldValue(field, best: best)
        }
    }

    private mutating func caption(top: () throws -> Int) throws -> AceStepPlannerChoice {
        if captionAfterNewline {
            captionAfterNewline = false
            // An unindented line is the next field, not more caption.
            if let first = vocabulary.decode(try top()).unicodeScalars.first, first != " ", first != "\t" {
                captionEnding = true
                pendingFieldName = ""
            }
        }
        if captionEnding { return .any }
        return captionTokens >= Self.captionLimit ? .only([vocabulary.newline]) : .text
    }

    private func fieldValue(_ field: Field, best: ([Int]) throws -> Int) throws -> AceStepPlannerChoice {
        guard let allowed = vocabulary.trees[field]?[valueTokens], !allowed.isEmpty else {
            if field == .keyscale || field == .language { return .only([vocabulary.newline]) }
            throw AceStepPlannerError.stuck("\(state)")
        }
        switch field {
        case .bpm, .duration:
            return .only(allowed.sorted())   // a complete number may still grow: 30 -> 300
        case .language where valueTokens.isEmpty:
            return .only([try best(allowed.sorted())])
        default:
            return .only(allowed.contains(vocabulary.newline) ? [vocabulary.newline] : allowed.sorted())
        }
    }

    private var fixedText: String {
        switch state {
        case .thinkTag: return "<think>"
        case .newlineAfterThink: return "\n"
        case .name(let field): return field.rawValue + ":"
        case .thinkEndTag: return "</think>"
        case .value, .completed: return ""
        }
    }

    // MARK: Advance

    mutating func advance(with token: Int) {
        if state == .completed { return }
        if !userTokens.isEmpty {
            userTokens.removeFirst()
            if userTokens.isEmpty, case .value(let field) = state { enter(after(field)) }
            return
        }
        switch state {
        case .thinkTag, .newlineAfterThink, .name, .thinkEndTag:
            position += vocabulary.decode(token).unicodeScalars.count
            guard position >= fixedText.unicodeScalars.count else { return }
            switch state {
            case .thinkTag: enter(.newlineAfterThink)
            case .newlineAfterThink: enter(.name(.bpm))
            case .name(let field): enter(.value(field))
            default: enter(.completed)
            }
        case .value(.caption): advanceCaption(vocabulary.decode(token))
        case .value(let field):
            if token == vocabulary.newline { enter(after(field)) } else { valueTokens.append(token) }
        case .completed: break
        }
    }

    private mutating func advanceCaption(_ text: String) {
        captionTokens += 1
        captionStarted = captionStarted || !text.isEmpty
        captionAfterNewline = text.unicodeScalars.contains("\n")
        guard captionEnding else { return }
        pendingFieldName += text
        guard text.unicodeScalars.contains(":") else { return }
        let whitespace = CharacterSet.whitespacesAndNewlines
        let name = pendingFieldName.trimmingCharacters(in: whitespace).trimmingSuffix(":").trimmingCharacters(in: whitespace).lowercased()
        switch Field(rawValue: name) {
        case .duration?, .keyscale?, .language?, .timesignature?: enter(.value(Field(rawValue: name) ?? .duration))
        default: enter(after(.caption))   // an unknown field: write the expected one's name instead
        }
    }

    private func after(_ field: Field) -> State {
        let order = Field.allCases
        guard let here = order.firstIndex(of: field), let next = order[(here + 1)...].first(where: fields.contains) else { return .thinkEndTag }
        return .name(next)
    }

    private mutating func enter(_ next: State) {
        state = next
        position = 0
        valueTokens = []
        captionStarted = false
        captionTokens = 0
        captionAfterNewline = false
        captionEnding = false
        pendingFieldName = ""
    }
}

private extension String {
    /// Python's `rstrip(chars)` for one character.
    nonisolated func trimmingSuffix(_ character: Character) -> String {
        var s = self
        while s.last == character { s.removeLast() }
        return s
    }
}

/// The token sequences of every value the plan's fields may hold, read from the tokenizer once per run.
nonisolated struct AceStepPlannerFieldVocabulary: Sendable {
    /// For each field, the tokens written so far -> the tokens that may follow (a newline where the value is complete).
    typealias Tree = [[Int]: Set<Int>]

    let newline: Int
    let backtick: Int
    let trees: [AceStepPlannerConstraints.Field: Tree]
    private let tokenizer: any AceStepPlannerTokenizing

    /// `acestep/constants.py` `VALID_LANGUAGES`.
    static let languages = ["ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en", "es", "fa", "fi", "fr", "he", "hi", "hr", "ht", "hu", "id", "is", "it", "ja", "ko", "la",
                            "lt", "ms", "ne", "nl", "no", "pa", "pl", "pt", "ro", "ru", "sa", "sk", "sr", "sv", "sw", "ta", "te", "th", "tl", "tr", "uk", "ur", "vi", "yue", "zh", "unknown"]
    /// `VALID_KEYSCALES`: 7 notes x 5 accidentals x 2 modes.
    static let keyscales = "ABCDEFG".flatMap { note in ["", "#", "b", "♯", "♭"].flatMap { a in ["major", "minor"].map { "\(note)\(a) \($0)" } } }

    init(tokenizer: any AceStepPlannerTokenizing) throws {
        guard let newline = tokenizer.encode("\n").last, let backtick = tokenizer.encode("`").last else {
            throw AceStepPlannerError.unexpectedTokenizer("no newline token")
        }
        self.tokenizer = tokenizer
        self.newline = newline
        self.backtick = backtick
        let values: [AceStepPlannerConstraints.Field: [String]] = [
            .bpm: (30 ... 300).map(String.init), .duration: (10 ... 600).map(String.init), .keyscale: Self.keyscales,
            .language: Self.languages, .timesignature: ["2", "3", "4", "6"],
        ]
        trees = values.reduce(into: [:]) { trees, entry in
            // The space after the colon may merge into the value's first token, so each value is tokenized in place and the name's tokens are cut off.
            let name = tokenizer.encode(entry.key.rawValue + ":")
            var tree: Tree = [:]
            for value in entry.value {
                let whole = tokenizer.encode("\(entry.key.rawValue): \(value)")
                guard whole.starts(with: name), whole.count > name.count else { continue }
                let tokens = Array(whole[name.count...])
                for i in 0 ... tokens.count { tree[Array(tokens[..<i]), default: []].insert(i < tokens.count ? tokens[i] : newline) }
            }
            trees[entry.key] = tree
        }
    }

    func encode(_ text: String) -> [Int] { tokenizer.encode(text) }
    func decode(_ token: Int) -> String { tokenizer.decode([token]) }

    /// The longest start of `text`'s rest that is one token.
    func longestToken(of text: String, from position: Int) -> Int? {
        let rest = Array(text.unicodeScalars.dropFirst(position))
        for end in stride(from: rest.count, to: 0, by: -1) {
            var view = String.UnicodeScalarView()
            view.append(contentsOf: rest[..<end])
            let tokens = tokenizer.encode(String(view))
            if tokens.count == 1 { return tokens[0] }
        }
        return nil
    }
}
