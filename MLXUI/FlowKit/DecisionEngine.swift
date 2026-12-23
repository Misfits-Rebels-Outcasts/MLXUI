import Foundation

/// CL-6 (`RSI/DelegateCLMBacklog.md` §CL-0 gate C, ruled (1) — one shared decider path): the
/// seam `RealExecutor.runDecisionDecider` (LY-7's `runLayaDecider`, generalised) calls after
/// picking a conformer by `modelEntry.family`. Extracted now that there are two conformers to
/// shape it against (`LayaDecisionEngine`, `CLMDecisionEngine`) — the gate's own words: "the
/// refactor happens once there are two conformers to shape it (not one guessed-at)."
///
/// Question-*building* stays inside each conformer, not here — Laya and CLM's wire shapes
/// genuinely differ (CL-5-FIX-1: CLM's `choice` criteria must be a JSON *object*, `{tag: ""}`
/// per declared tag; Laya's stays a bare array). What's shared is everything `DecisionAsk`
/// carries (the plain, engine-agnostic question: type, tag-clause-stripped instructions, and
/// the declared tags in order) and the call itself — `runDecisionDecider` builds one
/// `DecisionAsk` and every step around it (refusals, tag firing, the pass-through payload,
/// the run-log detail, the truncation flag) unchanged, regardless of which engine answers.
nonisolated struct DecisionAsk: Sendable {
    let type: LayaQuestionType
    /// The criterion with any `tags: a, b, c` clause already stripped
    /// (`RealExecutor.layaInstructions`) — computed once, shared by both engines.
    let instructions: String
    /// `RealExecutor.declaredTags(row)`, in declared order.
    let tags: [String]
}

nonisolated protocol DecisionEngine: Sendable {
    /// `directory` is the installed model's root (`ModelStore.shared.directory(forModelID:)`).
    /// `state` is the gathered input text (`DeciderFrame.flatTexts`). Throws `LayaPromptError`
    /// on a validation failure — `runDecisionDecider` wraps it as `FlowError.stageFailure`
    /// with the row's own path, the same sentence LY-7 already produced for Laya.
    func decide(directory: URL, state: String, ask: DecisionAsk) async throws -> LayaAnswer
}

/// LY-7's body, moved as-is (gate C, option 1): builds Laya's own `LayaQuestion` — criteria as
/// a bare label array (`dict.fromkeys`-shaped, matching `LayaRunView`'s own Choice criteria)
/// — then calls the injected `askLaya` closure. `LayaQuestionDefinition.resolve()` is where
/// Laya's own "too many options for the token budget" validation lives
/// (`LayaPromptError.tooManyOptions`) — CLM has no equivalent ceiling, so that check must stay
/// here, not move to the shared `DecisionAsk` step.
nonisolated struct LayaDecisionEngine: DecisionEngine {
    let askLaya: @Sendable (URL, String, [LayaQuestion]) async throws -> [LayaAnswer]

    func decide(directory: URL, state: String, ask: DecisionAsk) async throws -> LayaAnswer {
        let criteria = LayaJSON.array(ask.tags.map { .string($0) })
        let question = try LayaQuestionDefinition(
            type: ask.type, instructions: .string(ask.instructions), criteria: criteria
        ).resolve()
        guard let first = try await askLaya(directory, state, [question]).first else {
            throw LayaPromptError.invalidCriteria("Laya produced no answer")
        }
        return first
    }
}

/// CF-7 — the third conformer, Clef Flash. The `CLMDecisionEngine` shape: question *building* stays
/// here, the call is injected so a test can fake `ClefEngine` without loading a 6 GB checkpoint.
///
/// Classify/Gate send a `choice` whose criteria are a JSON **object** `{tag: ""}` per declared tag,
/// in declared order — the same shape CLM sends and for the same reason (`ClefPrompt.questionOptions`
/// keys the options by that id, and `""` means "the option text is the tag itself"). Score sends a
/// `score` whose criteria are the declared tags as an **ordered array** of levels, low → high
/// (`:83`, `:146` — the reference sorts only a *choice*'s options by id; a score's list is ordered).
nonisolated struct ClefDecisionEngine: DecisionEngine {
    /// The only call into the real engine, injected like `askCLM`. The default calls
    /// `ClefEngineCache`/`ClefEngine.answer` for a single question.
    let askClef: @Sendable (URL, ClefJSON, ClefQuestionType, ClefJSON, ClefJSON) async throws -> LayaAnswer

    func decide(directory: URL, state: String, ask: DecisionAsk) async throws -> LayaAnswer {
        let criteria: ClefJSON
        switch ask.type {
        case .choice:
            criteria = .object(ask.tags.map { ClefJSONField(key: $0, value: .string("")) })
        case .score:
            criteria = .array(ask.tags.map { .string($0) })
        case .noul:
            criteria = .object([])   // unreachable — Classify/Gate/Score never build .noul here
        }
        return try await askClef(
            directory, .string(state), ClefQuestionType(ask.type), .string(ask.instructions), criteria)
    }
}

/// Decider Flash. The same question Clef gets: tags as bare options for Classify and Gate, tags as ordered levels for Score.
// SPEC-Q234 (`catflow-mlx/SPEC_QUESTIONS.md`): the fifth non-generative decision engine.
nonisolated struct DeciderFlashDecisionEngine: DecisionEngine {
    /// The one call into the real engine, injected so a test needs no weights.
    let askDeciderFlash: @Sendable (URL, String, DeciderFlashQuestion) async throws -> LayaAnswer

    func decide(directory: URL, state: String, ask: DecisionAsk) async throws -> LayaAnswer {
        let criteria: ClefJSON = ask.type == .score
            ? .array(ask.tags.map { .string($0) })
            : .object(ask.tags.map { ClefJSONField(key: $0, value: .string("")) })
        return try await askDeciderFlash(directory, state, DeciderFlashQuestion(
            type: ClefQuestionType(ask.type), instructions: .string(ask.instructions), criteria: criteria))
    }
}

extension ClefQuestionType {
    /// The shared decider question type → this engine's (`LayaQuestionType` is the wire type
    /// `DecisionAsk` carries; the two enums have the same three cases).
    nonisolated init(_ type: LayaQuestionType) {
        switch type {
        case .choice: self = .choice
        case .score: self = .score
        case .noul: self = .noul
        }
    }
}

/// CL-6 — builds CLM's own question the way CL-5-FIX-1 learned the hard way (`CLMRunView`'s
/// own copy of this same choice made the identical mistake first): `Classify`/`Gate` send
/// `choice` criteria as a JSON **object**, `{tag: ""}` per declared tag, in order — an empty
/// description per `CLMSchema.candidates`' `isEmptyValue` check means "the candidate text is
/// the tag itself." `Score` sends `score` criteria as a JSON **array** of the declared tags,
/// in order — the ordered levels `CLMSchema.answer`'s `.score` case reads back for
/// `scoreLevels`. No option-count ceiling: each option is embedded on its own (CLM's action
/// head, not a slice of a fixed token budget), so this builds no equivalent to Laya's
/// `LayaQuestionDefinition.resolve()` validation.
// SPEC-Q234 (`catflow-mlx/SPEC_QUESTIONS.md`, filed 2026-09-29: "a decider may be served by a
// non-generative decision engine") — CL-7 (`RSI/DelegateCLMBacklog.md`), marked here the same
// way LY-8 marked Laya's own path: CLM is this spec question's second conformer, not a new one.
nonisolated struct CLMDecisionEngine: DecisionEngine {
    /// CL-6 — `CLMDecisionEngine`'s only call into the actual engine, injected like `askLaya`
    /// so a test can fake `CLMEngine` without loading a real checkpoint. The default calls the
    /// real `CLMEngineCache`/`CLMEngine.answer` for a single question.
    let askCLM: @Sendable (URL, CLMJSON, LayaQuestionType, CLMJSON, CLMJSON) async throws -> LayaAnswer

    func decide(directory: URL, state: String, ask: DecisionAsk) async throws -> LayaAnswer {
        let criteria: CLMJSON
        switch ask.type {
        case .choice:
            criteria = .object(ask.tags.map { CLMJSONField(key: $0, value: .string("")) })
        case .score:
            criteria = .array(ask.tags.map { .string($0) })
        case .noul:
            criteria = .object([])   // unreachable — Classify/Gate/Score never build .noul here
        }
        return try await askCLM(directory, .string(state), ask.type, .string(ask.instructions), criteria)
    }
}

/// Prompt Injection Guard on a `Gate` row. It answers one built-in question and can't read the row's own, so it takes only
/// the tags `safe` and `injection` and refuses every other row by name (owner ruling, Boo, 2026-12-23).
// SPEC-Q234 (`catflow-mlx/SPEC_QUESTIONS.md`): the fourth non-generative decision engine.
nonisolated struct InjectionGuardDecisionEngine: DecisionEngine {
    static let safeTag = "safe"
    static let injectionTag = "injection"

    /// The one call into the real engine, injected so a test needs no weights.
    let askGuard: @Sendable (URL, String) async throws -> InjectionGuardVerdict

    /// Why a row can't use the guard, or `nil` when it can.
    static func refusal(task: String, tags: [String]) -> String? {
        guard task == "Gate" else {
            return "\(InjectionGuardCheckpoint.display) works only in Gate rows. Pick another model for this row."
        }
        guard tags.count == 2, Set(tags) == [safeTag, injectionTag] else {
            return "\(InjectionGuardCheckpoint.display) only answers whether text holds a prompt injection. "
                + "Use the tags safe and injection, or pick another model for this row."
        }
        return nil
    }

    func decide(directory: URL, state: String, ask: DecisionAsk) async throws -> LayaAnswer {
        let verdict = try await askGuard(directory, state)
        let probabilities = ask.tags.map { $0 == Self.injectionTag ? verdict.score : 1 - verdict.score }
        var answer = LayaAnswer(
            type: .choice, confidence: max(verdict.score, 1 - verdict.score), probabilities: probabilities,
            optionLabels: ask.tags, stateTruncated: false)
        answer.choiceLabel = verdict.isInjection ? Self.injectionTag : Self.safeTag
        return answer
    }
}
