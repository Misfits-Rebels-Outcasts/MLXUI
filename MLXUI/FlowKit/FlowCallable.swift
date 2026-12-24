import Foundation

/// S4-1 — whether something other than a person at the editor can call a flow: hand it one text, get text back.
/// One pure predicate for every door (the Local Server's `/mcp` now, Home chat later:
/// `RSI/plan-home-chat-rows-flows-2026-11.md` names it), so two doors can't drift apart.
///
/// Text in, text out only (Boo, 2026-12-24). Anything else is a reason, in a sentence the UI can show as it is.
nonisolated enum FlowCallable {
    /// What the caller supplies.
    enum Input: Equatable, Sendable {
        case none
        /// The flow's first row reads this file; the caller's text takes its place.
        case file(task: String, path: String)
    }

    enum Verdict: Equatable, Sendable {
        case callable(Input)
        case refused([String])

        var input: Input? { if case .callable(let input) = self { return input } else { return nil } }
        var reasons: [String] { if case .refused(let reasons) = self { return reasons } else { return [] } }
    }

    static let textInputTasks: Set<String> = ["Read Text", "Read CSV", "Read JSON"]

    /// - Parameters:
    ///   - issues: what the flow check found; any problem refuses.
    ///   - refusal: why this Mac or edition can't run the flow at all (`FlowRunnability`), or nil.
    ///   - missingModels: display names of models that still have to be installed.
    static func verdict(for doc: FlowDocument, issues: [String] = [], refusal: String? = nil,
                        missingModels: [String] = []) -> Verdict {
        if let first = issues.first { return .refused(["The workflow has a problem to fix first: \(first)"]) }

        var reasons: [String] = []
        let flags = doc.flags
        let rows = allRows(doc.rows) + doc.definitions.values.flatMap { allRows($0.rows) }
        let classes = Set(rows.compactMap { $0.task.flatMap(TaskCatalog.get)?.taskClass })
        if classes.contains(.human) { reasons.append("It waits for a person to answer.") }
        if flags.contains(.events) || classes.contains(.trigger) {
            reasons.append("It starts on its own, from a schedule or a new file.")
        }
        if flags.contains(.offdevice) { reasons.append("It sends its text to an online model.") }
        if flags.contains(.network) || classes.contains(.net) { reasons.append("It uses the internet.") }
        if flags.contains(.code) || flags.contains(.improvise) || classes.contains(.agent) || !doc.transforms.isEmpty {
            reasons.append("It runs code.")
        }
        if classes.contains(.staged) { reasons.append("It prepares something to send, post or print.") }
        if !doc.uses.isEmpty { reasons.append("It uses another workflow.") }

        let input = Self.input(of: doc, rows: rows, reasons: &reasons)
        if rows.contains(where: { ($0.task?.hasPrefix("Save ") ?? false) && $0.task != "Save Text" }) {
            reasons.append("It saves something other than text.")
        } else if !endsInText(doc, rows: rows) {
            reasons.append("It doesn't end in text.")
        }
        if let refusal, reasons.isEmpty { reasons.append(refusal) }      // a reason above already says why
        if !missingModels.isEmpty { reasons.append("Install its models first: \(missingModels.joined(separator: ", ")).") }
        return reasons.isEmpty ? .callable(input) : .refused(reasons)
    }

    /// Every `Save Text` row, wherever it sits: what the run wrote is the result.
    static func saveTextRows(in doc: FlowDocument) -> [Row] {
        (allRows(doc.rows) + doc.definitions.values.flatMap { allRows($0.rows) }).filter { $0.task == "Save Text" }
    }

    static func allRows(_ rows: [Row]) -> [Row] { rows.flatMap { [$0] + allRows($0.children) } }

    /// None, or one first row that reads a text, CSV or JSON file it names itself.
    private static func input(of doc: FlowDocument, rows: [Row], reasons: inout [String]) -> Input {
        let reads = rows.filter { $0.task.map(SampleSeed.readTaskNames.contains) ?? false }
        guard let first = reads.first else { return .none }
        guard reads.count == 1 else { reasons.append("It reads more than one file."); return .none }
        guard let task = first.task, textInputTasks.contains(task) else {
            reasons.append("It starts from something other than text."); return .none
        }
        guard doc.rows.first?.id == first.id, let path = FlowSettings(first.settings).pathValue() else {
            reasons.append("It reads a file partway through."); return .none
        }
        return .file(task: task, path: path)
    }

    private static func endsInText(_ doc: FlowDocument, rows: [Row]) -> Bool {
        if rows.contains(where: { $0.task == "Save Text" }) { return true }
        guard let task = doc.rows.last?.task, let gives = TaskCatalog.get(task)?.gives else { return false }
        return Shape.baseKind(gives) == .text
    }
}
