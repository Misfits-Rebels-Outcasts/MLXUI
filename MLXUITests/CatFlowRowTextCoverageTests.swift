import Testing
import Foundation
@testable import MLXUIKit

/// RT-0 (`RSI/DelegateRowTextBacklog.md`) — the audit turned into a gate.
///
/// A row's settings string can carry a **quoted bare token** — author-written prose with no
/// `key=` label. §0 scopes the count to exactly that: `firstBareQuotedToken(_:)` below only
/// counts a row whose `FlowSettings.firstBare()` token (i.e. genuinely bare — the parser already
/// routed any `key="value"` pair, quotes included, into `pairs`, never `bare`) was *also*
/// written as a quoted span in the source. That excludes two things the naive "any bare token"
/// or "any quoted span" reading would wrongly sweep in: unquoted single-word/path/literal bare
/// tokens (`FlowSettings.firstBare()` alone is wider — voice ids, watched-folder paths, `Range`
/// literals, `Store Index` names, and one stray `Web Search` row whose settings tail is a
/// shape-signature comment, `31-ResearchBrief.cat:4`'s `text -> [url]`, none of them prose), and
/// a quoted `key="value"` pair like `Join Text`'s `separator="\n"` (`FlowSettingsEditor
/// .firstQuotedToken` alone is wider — it matches any quoted span, key-labelled or not; those
/// are §0's Tier-2 rows, already reachable as a labelled Settings field, just poorly presented —
/// RT-4's job, not RT-0's count). Today the Properties tab is blind to most quoted bare tokens —
/// the owner's report was a `Template` row whose entire meaning (its pattern) has no control at
/// all (`RSI/DelegateRowTextBacklog.md` §0–§2). This walks the bundled gallery + workspace
/// corpus and checks, per row with a quoted bare token, whether *some* Properties-tab surface
/// reaches it: one of the four `promptControl` shapes (`FlowRowInspectorView.promptControl`),
/// the file/folder path picker (`hasPathSetting`), or a `Save *` row's filename field
/// (`task.hasPrefix("Save")`). `RSI/DelegateRowTextBacklog.md` §0 hand-counted **78** against
/// the RT-0 tree; RT-0's mechanical walk measured **80** on that same tree instead — all 8
/// non-`Template` task counts matched §0 exactly, but `Template` was 63, not 61 (two more
/// genuine rows, inspected individually — real authored pattern text, no parse artifact or
/// double-count; see journal `2026-284`). RT-1 (journal `2026-285`) gave `Template` a Pattern
/// editor (ceiling 80 → 17). RT-2 gave `Ask Human`/`Human Input` their question back (an
/// `.instructionBox`) — ceiling 17 → 8. RT-3's diffusion-prompt and `Compare` sub-commits
/// (journal `2026-287`) give `Generate Image`/`Generate Sound`/`Generate Video` an
/// `.instructionBox` and `Compare` a `.singleLineField` — ceiling 8 → 5. RT-3's `Embed` and
/// `Improvise` sub-commits are deliberately **not** built (see that journal: `Embed` hits a
/// confirmed parity bug, `catflow-mlx/SPEC_QUESTIONS.md` Q228; `Improvise` was ruled "agent
/// goal" but the fix is an out-of-scope `FencedRunner` rewrite, Q227); `Web Search`'s bare
/// query was never RT-3's to fix (§3 rule 3 — already a known Settings key, Tier-2/RT-4
/// material). RT-4 (journal `2026-288`) doesn't move this number — its shadowing warning only
/// fires when a row carries *both* the key and the bare token, and the one bundled `Web
/// Search` row has only the bare token.
///
/// **RT-5 changes what this number means.** `FlowRowInspectorView.rowTextDisclosure` (the
/// "Row text" backstop, `RSI/DelegateRowTextBacklog.md` RT-5) is a **universal** fallback —
/// every editable row gets it, unconditionally, regardless of task. Per RT-0's own framing
/// ("a prompt control, a rendered settings key, a path field, or … the raw disclosure"), the
/// backstop is itself a valid answer to "does some control reach this row" — so from RT-5
/// onward *every* row is covered by that broader definition, which is the whole point ("no
/// row … is uneditable in the UI"). Re-auditing "is every row reachable at all" would now be
/// vacuously true forever and catch nothing. What's still worth tracking — and what
/// `hasADedicatedControlFor` below measures — is **dedicated, task-shaped** coverage: does the
/// row get a purpose-built editor (an instruction box, a pattern box, a single-line field …),
/// or does it fall through to the generic raw-text box. `Embed` (3), `Improvise` (1), and
/// `Web Search` (1) — 5 rows — still fall through today; the ceiling below tracks exactly
/// that, as a non-regression signal for future dedicated-control work, not as "is this row a
/// dead end" (RT-5's own tests, `CatFlowRowTextBackstopTests`, plus the owner's manual
/// confirmation on the running app, are what verify *that*). This test itself fixes nothing
/// (RT-0's own rule) — it only ever reflects what the surfaces above already do.
struct CatFlowRowTextCoverageTests {

    private struct UncoveredRow {
        let flow: String
        let task: String
        let token: String
    }

    /// Mirrors `FlowRowInspectorView.promptControl` + `hasPathSetting` + the `Save *` filename
    /// field's `task.hasPrefix("Save")` gate — the **dedicated, task-shaped** surfaces, not
    /// counting the RT-5 universal backstop (every row gets that regardless of this function's
    /// answer — see the type doc comment). Task-level, not row-level: none of the three read
    /// anything but the task's own `TaskDescriptor`, except `engines.vlm.ocr`, whose actual
    /// control (instruction box vs. mode picker vs. nothing) depends on the row's *named
    /// model*. No bare-token `OCR` row exists in the bundled corpus today (verified: every
    /// `OCR` row's `settings` is `nil`), so this treats it as covered without resolving a
    /// model — narrowing that would need the same registry wiring `CatFlowR9Tests
    /// .loadedCatalogAndClaimable()` uses, for zero rows it would currently affect.
    private func hasADedicatedControlFor(task: String) -> Bool {
        if task.hasPrefix("Save") { return true }                            // saveFilenameField
        guard let desc = TaskCatalog.get(task) else { return false }
        switch desc.accepts {
        case .single(.file), .single(.folder): return true                  // chooseFileButton
        default: break
        }
        if desc.refName.hasPrefix("frames/") { return true }                // instructionBox
        if desc.refName == "engines.vlm.describe_image" { return true }     // instructionBox
        if desc.refName == "engines.llm.extract_structured" { return true } // schemaEditor (ES-UI-1)
        if desc.refName == "tools.text.template" { return true }           // patternEditor (RT-1)
        if desc.refName == "tools.human.ask_human" { return true }         // instructionBox (RT-2)
        if desc.refName == "tools.human.human_input" { return true }       // instructionBox (RT-2)
        if desc.refName.hasPrefix("engines.diffusion.generate_") { return true } // instructionBox (RT-3)
        if desc.refName == "tools.compare.compare" { return true }         // singleLineField (RT-3)
        if desc.refName == "engines.vlm.ocr" { return true }                // model-dependent; see above
        return false
    }

    private func allRows(_ rows: [Row]) -> [Row] {
        rows.flatMap { [$0] + allRows($0.children) }
    }

    /// The row's first bare token, but only when it was *also* written as a quoted span in the
    /// source — see the type doc comment for why both halves are needed. Returns the unquoted
    /// text (matching what `FlowSettings.firstBare()` already returns).
    private func firstBareQuotedToken(_ settings: String?) -> String? {
        guard let bare = FlowSettings(settings).firstBare(),
              let quoted = FlowSettingsEditor.firstQuotedToken(in: settings ?? ""),
              FlowSettings.unquote(quoted.token) == bare
        else { return nil }
        return bare
    }

    /// Every row in the bundled gallery + workspace corpus — 71 `.cat` files, 598 numbered rows
    /// as of `RSI/DelegateRowTextBacklog.md` §0 (nested `<each>`/`<list>`/`<parallel>` children
    /// included, unnumbered here — the audit only needs the task and the settings string).
    private func corpusRows() throws -> [(flow: String, row: Row)] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent()
        let dirs = [
            root.appendingPathComponent("MLXUI/Resources/Gallery"),
            root.appendingPathComponent("MLXUI/Resources/Workspaces"),
        ]
        var out: [(String, Row)] = []
        for dir in dirs {
            for file in try FileManager.default.contentsOfDirectory(atPath: dir.path)
                .filter({ $0.hasSuffix(".cat") }).sorted() {
                let text = try String(contentsOf: dir.appendingPathComponent(file), encoding: .utf8)
                let doc = try CatParser.parse(text)
                for row in allRows(doc.rows) {
                    out.append((file, row))
                }
            }
        }
        return out
    }

    /// RT-0's original gate: is every bare-quoted-token row *dedicatedly* covered. Since RT-5,
    /// this is a non-regression tracker for task-shaped coverage, not "is this row reachable
    /// at all" — see the type doc comment. Every row named here still has a real,
    /// general-purpose editor (`CatFlowRowTextBackstopTests` covers that surface directly).
    @Test func everyBareTokenRowHasADedicatedPropertiesControl() throws {
        let rows = try corpusRows()
        #expect(rows.count >= 500, "expected the bundled corpus to be substantial (got \(rows.count))")

        var uncovered: [UncoveredRow] = []
        for (flow, row) in rows {
            guard let task = row.task else { continue }
            guard let token = firstBareQuotedToken(row.settings) else { continue }
            if !hasADedicatedControlFor(task: task) {
                uncovered.append(UncoveredRow(flow: flow, task: task, token: token))
            }
        }

        var byTask: [String: Int] = [:]
        for u in uncovered { byTask[u.task, default: 0] += 1 }
        let summary = byTask.sorted { $0.key < $1.key }
            .map { "\($0.key): \($0.value)" }
            .joined(separator: ", ")

        // 5 is what this walk measures after RT-4 (see the type doc comment): `Embed` (3),
        // `Improvise` (1), `Web Search` (1) — all deliberately still generic-box-only. A drop
        // is welcome (a future phase giving one of these a dedicated control); a rise is a
        // regression in existing routing and should fail here.
        #expect(uncovered.count <= 5,
                "regression: \(uncovered.count) rows now lack a dedicated control (ceiling 5) — \(summary)")
    }
}
