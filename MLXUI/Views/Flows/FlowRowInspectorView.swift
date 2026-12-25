import SwiftUI
import UniformTypeIdentifiers

/// FILE-2 — "Create a folder here"'s failure modes. Kept separate from `FlowError` (that one
/// names a *row*; this names a *user action* in the inspector, before any row runs).
nonisolated enum FlowFolderCreateError: Error, CustomStringConvertible, Equatable {
    case invalidName
    case alreadyExists(String)

    var description: String {
        switch self {
        case .invalidName:
            return "Give the folder a name."
        case .alreadyExists(let name):
            return "A folder named '\(name)' already exists in this flow."
        }
    }
}

/// CFM-R9 — the row inspector: edit a row's details without touching text. Bound to one
/// selected row of the flow editor.
///
/// - **Model picker** (R9-2): the task's pool of runnable models, RAM-sorted, the ones that
///   exceed this Mac's RAM dimmed; the raw id and the `CatalogBridge` substitution note sit
///   behind an Advanced disclosure (answer `a4`).
/// - **Instruction textbox** (R9-3): the quoted "What should it do?" text, multiline, with
///   per-task suggested defaults that fill the box (answer `a5`).
/// - **Input pickers** (R9-4): one per input slot, listing the actual rows whose output
///   matches — "2 Transcribe — text" — never bare numbers (answers `d2`, `d4`).
/// - **Settings** (R9-1): the row's existing `key=value` pairs as fields, spliced back
///   byte-preservingly (the QR9 round-trip); unknown keys addable from a short list.
/// - **Decisions & budget** (R9-5): `[tag | target]` pairs plus `max_visits` and `on_budget`
///   (answer `g1`).
struct FlowRowInspectorView: View {
    let model: FlowEditorModel
    let rowID: UUID
    let catalog: [ModelEntry]
    let totalRAMGB: Double
    /// CFM-R14-3 — catalog ids already installed on disk. The Model menu sections on this:
    /// Installed first, then Available to download (with the total size). Passed at both call
    /// sites from `AppState.installedModelIDs` (`@Observable`, so an install re-renders live).
    var installedModelIDs: Set<String> = []
    /// CFM-R14-2 — catalog ids the registry can claim; the Model menu's derived pool filter.
    var claimableModelIDs: Set<String> = []
    /// OCP-2-2 — how the row's named model's stage varies with a per-run prompt. **Unlike the
    /// Run UI** (`2026-229`), the inspector has registry access, so `FlowEditorView` passes a
    /// resolver that goes `ModelEntry → SDK → promptSupport`. Default `.none` keeps the
    /// read-only / preview call sites and previews working without a registry.
    var resolvePromptSupport: @MainActor (ModelEntry) -> PromptSupport = { _ in .none }
    /// Whether the row's details are editable. The flow editor edits in place; the read-only
    /// flow list passes `false`, so the properties tab is browsable but never mutable.
    var editable: Bool = true
    /// Whether the pane is "frozen" — a bundled gallery flow's properties are read-only
    /// *and* dimmed with a lock badge, while a user flow's stay at full opacity.
    var isFrozen: Bool = false

    private var row: Row? { model.row(withID: rowID) }

    @State private var showAdvanced = false
    /// RT-1 — the Pattern box's "Edit…" sheet.
    @State private var showPatternSheet = false
    /// INPUTS-1 — the owner's ruling on the open UX question: the add-input control is
    /// present but quiet, a small `+` under the last picker rather than a labelled button.
    /// This counts the empty pickers the `+` has revealed beyond what's actually bound
    /// (`model.slotsToDraw`) — purely view state, never touches the row until the user picks
    /// a target from one of them, so clicking `+` and walking away leaves the document
    /// exactly as it was.
    @State private var pendingExtraInputSlots = 0
    /// SH-1 — which help popover is open: one field's "?" (its key), or the *Settings* header's list.
    @State private var helpKey: String?
    @State private var showsRowHelp = false
    /// RT-5 — the "Raw settings" box's own draft (FV-1: relabelled from "Row text" — the box
    /// is the settings string, not the row's text; the identifiers below keep the RT- name),
    /// decoupled from `row.settings` while the user is mid-edit (and left showing the rejected
    /// text — "dirty" — after a refusal). `nil` means "not being edited right now; show the
    /// committed value."
    /// R3 (2026-11-24): the draft and its refusal now live on `FlowEditorModel` (`rawSettingsDraft`), keyed by the row they belong
    /// to, so Run / Save / a row change / leaving the tab can commit it; only the focus flag stays view state.
    @FocusState private var rowTextFocused: Bool

    /// The draft for *this* row, if the box is mid-edit on it.
    private var rowTextDraft: String? {
        guard let draft = model.rawSettingsDraft, draft.rowID == rowID else { return nil }
        return draft.text
    }
    private var rowTextRefusal: String? {
        guard let refusal = model.rawSettingsRefusal, refusal.rowID == rowID else { return nil }
        return refusal.message
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            if let row {
                header(row)
                if let warning = model.warning(for: rowID) {
                    VStack(alignment: .leading, spacing: 6) {
                        Label(warning, systemImage: "exclamationmark.triangle.fill")
                            .font(.caption)
                            .foregroundStyle(.orange)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        // FIX-1 — the message names a fix ("fmt will do this for you"); this
                        // app has no `fmt`, so offer the one-flag repair directly, only where
                        // the document is writable (`editable`) and the flag can run in this
                        // edition (`headerRepair` already excludes App-Store-refused flags).
                        if editable, let flag = model.headerRepair(for: rowID) {
                            Button("Add `\(flag.rawValue)` to line one") {
                                model.applyHeaderRepair(flag)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                    }
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 6))
                }
                Divider()
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        // Read-only (the flow list): every editing control is disabled — the pane becomes a browse-only
                        // inspection, the row's values still fully visible. Disabled section by section, never as a whole,
                        // so the "?" help stays live (owner ruling SH-Q11, Boo, 2026-11-30). The Advanced disclosure
                        // stays toggleable (it only holds informational labels).
                        Group {
                            if let task = row.task, isModelClass(task) {
                                modelPicker(task, row: row)
                            }
                            if let warning = strandedPromptWarning(row) {
                                Label(warning, systemImage: "exclamationmark.triangle")
                                    .font(.caption2)
                                    .foregroundStyle(.orange)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            if let task = row.task {
                                switch promptControl(task: task, row: row) {
                                case .instructionBox:
                                    instructionBox(task, row: row)
                                case .modePicker(let values, let defaultValue):
                                    modePicker(row: row, values: values, defaultValue: defaultValue)
                                case .schemaEditor:
                                    schemaEditor(row: row)
                                case .patternEditor:
                                    patternEditor(row: row)
                                case .singleLineField(let label):
                                    singleLineField(label: label, row: row)
                                case .none:
                                    EmptyView()
                                }
                            }
                            // FV-3 — the five framed tasks whose frame never reads {settings} at
                            // all (Answer, Revise, Verify, Think, Translate). `promptControl` still
                            // gives them the instruction box above (fact 3, unchanged) — this says
                            // so when the row actually has quoted text sitting in it unused.
                            if let warning = strandedInstructionWarning(row) {
                                Label(warning, systemImage: "exclamationmark.triangle")
                                    .font(.caption2)
                                    .foregroundStyle(.orange)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            // FV-2 — the frame view. Directly below the instruction box, since it
                            // explains that box (R-FV-c: the frame with the row's known values
                            // filled in). Shown whether or not `isFrozen` (§5 Q1) — unlike
                            // `Raw settings` below, a read-only preview has nothing to hide on a
                            // bundled flow, and the most useful moment to read the prompt is
                            // before deciding to duplicate one.
                            if let task = row.task {
                                framePreviewSection(task, row: row)
                            }
                            // CFM — a `Save *` row's filename is its path token; let the user
                            // type it (or a subfolder) instead of hunting in the file list.
                            if let task = row.task, task.hasPrefix("Save") {
                                saveFilenameField(row)
                            }
                            // RP-5: while "Use my prompt" is ticked nothing feeds the row, so the picker is off.
                            inputs(row)
                                .disabled(model.usesOwnPrompt(for: rowID) == true)
                            if let task = row.task, isHumanClass(task) {
                                humanWaitPolicySection(task, row: row)
                            }
                        }
                        .disabled(!editable)
                        // RT-1 (§6 Q1): a `Template` row's Pattern box owns the *entire*
                        // settings string (fact 11 — the runtime reads it whole, not as
                        // `key=value` pairs), so the generic Settings list — and its Add menu,
                        // which would otherwise offer a way to silently corrupt the pattern
                        // with an unrelated token — is hidden for `Template` rows.
                        if row.task != "Template" {
                            if let warning = shadowingWarning(row) {
                                Label(warning, systemImage: "exclamationmark.triangle")
                                    .font(.caption2)
                                    .foregroundStyle(.orange)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .disabled(!editable)
                            }
                            settingsSection(row)   // disables its own editing controls
                        }
                        Group {
                            if let task = row.task, Self.hasPathSetting(task) {
                                chooseFileButton(task: task)
                            }
                            decisionsSection(row)
                            // RT-5 — the no-dead-ends backstop: after this, no row in any flow,
                            // present or future, is uneditable in the UI. A frozen gallery flow's
                            // raw text is already visible in the row list itself; the box adds
                            // nothing there but a false invitation to edit read-only bytes, so
                            // it's hidden (not just disabled) when `isFrozen`.
                            if !isFrozen {
                                rowTextDisclosure(row)
                            }
                        }
                        .disabled(!editable)
                    }
                    .padding(4)
                }
            } else {
                Text(editable ? "Select a row to edit it." : "Select a row to inspect its properties.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
        }
        .opacity(isFrozen ? 0.85 : 1)
        // RT-5 fix (reviewer-caught defect): neither call site gives this view `.id(rowID)`,
        // so SwiftUI keeps `@State` across a row-selection change — without this, a pending
        // "Raw settings" draft (and its refusal banner) would survive onto the newly selected
        // row, and a blur that fires after `rowID` has already moved would write the old
        // row's draft onto the new row via `setRowText(draft, for: rowID)`. Discarding is
        // deliberate here, not incidental: switching rows away from an uncommitted raw-text
        // edit abandons it, the same way navigating away from an unsaved form field would.
        .onChange(of: rowID) { _, _ in
            // R3: an accepted edit is kept (the draft carries its own row id, so it lands on the row it was typed in, never on the
            // newly selected one); one the backstop refuses is abandoned, as before.
            model.endRawEditSession()
            if model.commitRawSettingsDraft() != nil { model.discardRawSettingsDraft() }
            pendingExtraInputSlots = 0
            helpKey = nil
            showsRowHelp = false
        }
        // R3: leaving the tab / closing the pane is not a blur either.
        .onDisappear { model.commitRawSettingsDraft() }
        // R3-FIX-3: the red banner must not outlive the edit it describes — any other change to the document (a structured control,
        // Undo, a successful Run's commit) with no draft pending clears it.
        .onChange(of: model.document) { _, _ in
            if model.rawSettingsDraft == nil { model.rawSettingsRefusal = nil }
        }
    }

    // MARK: - Header

    private func header(_ row: Row) -> some View {
        HStack(spacing: 6) {
            Image(systemName: "slider.horizontal.3")
                .foregroundStyle(.secondary)
            Text(model.displayNumber(of: rowID) ?? "?")
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
            Text(FlowRowSummary.taskName(for: row))
                .font(.headline)
            if isFrozen {
                Image(systemName: "lock.fill")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .help("This flow's properties are read-only — Duplicate & Edit to change them")
            }
            Spacer()
        }
    }

    // MARK: - R9-2 model picker

    private func modelPicker(_ task: String, row: Row) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Model")
                .font(.subheadline.weight(.semibold))
            let sections = FlowEditorModel.sectionedModelCandidates(
                for: task, catalog: catalog, installedModelIDs: installedModelIDs,
                claimableModelIDs: claimableModelIDs)
            Menu {
                Button("None") { model.setModel(nil, for: rowID) }
                Divider()
                if !sections.installed.isEmpty {
                    Section("Installed") {
                        ForEach(sections.installed, id: \.id) { slot in
                            modelButton(slot, row: row)
                        }
                    }
                }
                // MS-2: empty until Phase AFM/RM populate a system/provider slot — never
                // rendered today, so this changes nothing visible.
                if !sections.builtIn.isEmpty {
                    Section("Built in") {
                        ForEach(sections.builtIn, id: \.id) { slot in
                            modelButton(slot, row: row)
                        }
                    }
                }
                if !sections.available.isEmpty {
                    Section("Available to download — \(String(format: "%.1f GB", sections.availableTotalGB))") {
                        ForEach(sections.available, id: \.id) { slot in
                            modelButton(slot, row: row)
                        }
                    }
                }
            } label: {
                HStack {
                    Text(row.model ?? "No model")
                        .foregroundStyle(row.model == nil ? .secondary : .primary)
                    Spacer()
                    Image(systemName: "chevron.up.chevron.down")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .padding(8)
                .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
            }
            if let display = row.model {
                if let notice = Self.licenseNotice(for: display, catalog: catalog) {
                    Label(notice, systemImage: "exclamationmark.triangle")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                DisclosureGroup("Advanced", isExpanded: $showAdvanced) {
                    VStack(alignment: .leading, spacing: 4) {
                        // FIX-7: "Catalog id" is the pinned HF id, not the friendly name.
                        Text("Catalog id: \(CatalogBridge.entry(for: display)?.pinnedID ?? display)")
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                        if let note = substitutionNote(for: display) {
                            Label(note, systemImage: "arrow.triangle.swap")
                                .font(.caption2)
                                .foregroundStyle(.orange)
                        }
                    }
                    .padding(.vertical, 4)
                }
                .font(.caption)
                // The Advanced disclosure holds only informational labels — it stays
                // toggleable even in read-only mode, so its note is browsable.
                .disabled(false)
            }
        }
    }

    /// One row of the Model menu: the friendly name, the resource note (a cataloged model's
    /// RAM figure, orange when it exceeds this Mac's RAM), disabled when `isModelButtonEnabled`
    /// says no. Shared by every section (CFM-R14-3 + MS-2).
    private func modelButton(_ slot: ModelSlot, row: Row) -> some View {
        let overRAM = (slot.modelEntry?.ramGB ?? 0) > totalRAMGB
        return Button {
            model.setModel(slot.displayName, for: rowID)
        } label: {
            HStack {
                Text(slot.displayName)
                Spacer()
                if let needs = slot.modelEntry.flatMap({ ModelSupport.osRequirement(for: $0) }) {
                    Text(needs).foregroundStyle(.orange)                    // WW2-3-7: shown dimmed, not offered
                } else if let note = slot.resourceNote {
                    Text(note)
                        .foregroundStyle(overRAM ? .orange : .secondary)
                }
            }
        }
        .disabled(!Self.isModelButtonEnabled(slot, installedModelIDs: installedModelIDs, totalRAMGB: totalRAMGB))
    }

    /// MS-4 — whether a Model-menu row for `slot` should be selectable. `.unavailable`
    /// disables it; **`.needsSetup` stays selectable** — a flow may legitimately name a model
    /// whose key you're about to paste in, and refusing at pick time would be a lie. A
    /// cataloged model that doesn't fit this Mac's RAM disables too (CFM-R14-3, unchanged).
    /// `nonisolated static` so it's unit-testable with a fixture slot, without a View.
    nonisolated static func isModelButtonEnabled(
        _ slot: ModelSlot, installedModelIDs: Set<String>, totalRAMGB: Double,
        osVersion: OperatingSystemVersion = ProcessInfo.processInfo.operatingSystemVersion
    ) -> Bool {
        if case .unavailable = slot.readiness(installedModelIDs: installedModelIDs) { return false }
        if (slot.modelEntry?.ramGB ?? 0) > totalRAMGB { return false }
        // WW2-3-7: a model that needs a newer macOS (Kokoro on < 15) is dimmed, not selectable.
        if let entry = slot.modelEntry, ModelSupport.osRequirement(for: entry, osVersion: osVersion) != nil { return false }
        return true
    }

    /// The license limit of the model this row runs, such as OmniVoice's non-commercial weights.
    nonisolated static func licenseNotice(for display: String, catalog: [ModelEntry]) -> String? {
        guard case .runnable(let slot, _, _) = CatalogBridge.resolve(display, catalog: catalog) else { return nil }
        return slot.modelEntry?.licenseNotice
    }

    private func substitutionNote(for display: String) -> String? {
        guard let entry = CatalogBridge.entry(for: display) else { return nil }
        for candidate in entry.candidates where catalog.contains(where: { $0.hfModelId == candidate }) {
            return entry.equivalence.note(display: display, substitutedID: candidate)
        }
        return nil
    }

    // MARK: - R9-3 instruction textbox

    /// RT-2/RT-3 (§8 copy table) — the instruction-box labels that aren't "What should it do?":
    /// the human rows ask a person a question, not a model; the diffusion rows' whole point is
    /// the prompt.
    private static func instructionBoxLabel(for task: String) -> String {
        switch task {
        case "Ask Human", "Human Input": return "What should the person be asked?"
        case "Generate Image", "Generate Sound", "Generate Video": return "Prompt"
        default: return "What should it do?"
        }
    }

    private func instructionBox(_ task: String, row: Row) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(Self.instructionBoxLabel(for: task))
                .font(.subheadline.weight(.semibold))
            let instruction = quotedInstruction(row.settings)
            let fedBy = model.generatePromptSource(for: rowID)
            TextField("…", text: Binding(
                get: { instruction ?? "" },
                set: { model.setInstruction($0.isEmpty ? nil : $0, for: rowID) }
            ), axis: .vertical)
            .plainCatTextInput()   // R3-FIX-1: no smart quotes/dashes in .cat text
            .lineLimit(2...5)
            .textFieldStyle(.roundedBorder)
            .foregroundStyle(fedBy == nil ? .primary : .secondary)
            // RP-5: "Use my prompt" is derived from the file (ticked = nothing feeds the row);
            // unticking picks a text source and keeps the typed prompt.
            if let own = model.usesOwnPrompt(for: rowID) {
                let canUntick = model.canUseUpstreamPrompt(for: rowID)
                Toggle("Use my prompt", isOn: Binding(
                    get: { own },
                    set: { model.setUsesOwnPrompt($0, for: rowID) }
                ))
                .toggleStyle(.checkbox)
                .disabled(own && !canUntick)
                if own && !canUntick {
                    Text("No earlier row makes text.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            // RP-3: a fed Generate row ignores its typed prompt — say which row gives it the
            // prompt (the box above is greyed, still editable).
            if let fedBy {
                Text(fedBy.note)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
            } else if let chain = model.startsNewChainNote(for: rowID) {
                Text(chain)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            let suggestions = FlowEditorModel.suggestedInstructions(for: task)
            if !suggestions.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Suggested")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    ForEach(suggestions, id: \.self) { suggestion in
                        Button {
                            model.setInstruction(suggestion, for: rowID)
                        } label: {
                            Text(suggestion)
                                .font(.caption)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(.quaternary.opacity(0.5), in: Capsule())
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
    }

    // MARK: - RT-3: a short, structured value (not prose)

    /// RT-3 (§3 rule 4) — `Compare`'s criterion today. Reads and writes the same first-quoted
    /// token as `instructionBox` (`quotedInstruction`/`setInstruction`); the only difference is
    /// a true single-line field, since a multi-line box would misrepresent a short expression
    /// like `"> 50"` as prose.
    private func singleLineField(label: String, row: Row) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(label)
                .font(.subheadline.weight(.semibold))
            TextField("…", text: Binding(
                get: { quotedInstruction(row.settings) ?? "" },
                set: { model.setInstruction($0.isEmpty ? nil : $0, for: rowID) }
            ))
            .textFieldStyle(.roundedBorder)
        }
    }

    // MARK: - RT-1: Template's Pattern box

    /// RT-1 — a `Template` row's pattern *is* its entire settings string (fact 11:
    /// `TextTools.unquoteWhole`, not a single spliced token), so this reads and writes the
    /// whole thing through `FlowEditorModel.setPattern` / `FlowSettingsEditor
    /// .replaceWholeSettings`, never `setInstruction`'s first-quoted-token splice — a second
    /// token would desync what the box shows from what the runtime renders (§6 Q1). The
    /// generic Settings list is hidden for `Template` rows for the same reason (see `body`).
    /// SPEC-Q229 — built to the backlog's own recommended reading (whole string); no owner
    /// quote on record for this specific call, so implementer's call, pending confirmation.
    private func patternEditor(row: Row) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Pattern")
                .font(.subheadline.weight(.semibold))
            TextField("…", text: Binding(
                get: { TextTools.unquoteWhole(row.settings ?? "") },
                set: { model.setPattern($0.isEmpty ? nil : $0, for: rowID) }
            ), axis: .vertical)
            .plainCatTextInput()   // R3-FIX-1: no smart quotes/dashes in .cat text
            .lineLimit(4...12)
            .font(.caption.monospaced())
            .textFieldStyle(.roundedBorder)
            Text("Placeholders pull in this row's inputs. {1} is the first input, {2} the second, {input} all of them.")
                .font(.caption2)
                .foregroundStyle(.secondary)
            placeholderChips(row: row)
            Button("Edit…") { showPatternSheet = true }
                .buttonStyle(.bordered)
                .controlSize(.small)
        }
        .sheet(isPresented: $showPatternSheet) {
            patternEditSheet(row: row)
        }
    }

    /// The full-size editor — the pane itself is 260–320 pt (fact 15) and a real pattern runs
    /// 600+ characters, too cramped for the inline box alone.
    private func patternEditSheet(row: Row) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Edit pattern")
                .font(.headline)
            TextEditor(text: Binding(
                get: { TextTools.unquoteWhole(model.row(withID: rowID)?.settings ?? "") },
                set: { model.setPattern($0.isEmpty ? nil : $0, for: rowID) }
            ))
            .font(.body.monospaced())
            .plainCatTextInput()   // R3-FIX-1: no smart quotes/dashes in .cat text
            .frame(minWidth: 420, minHeight: 320)
            .overlay(RoundedRectangle(cornerRadius: 6).stroke(.quaternary))
            // E207 (fact 13) reaches this sheet the same way it reaches the header banner
            // underneath it — both read `model.warning(for:)`, which recomputes whenever
            // `setPattern` mutates the document. The sheet occludes that banner, so it's
            // repeated here rather than left invisible until the sheet closes.
            if let warning = model.warning(for: rowID) {
                Label(warning, systemImage: "exclamationmark.triangle.fill")
                    .font(.caption)
                    .foregroundStyle(.orange)
            }
            HStack {
                Spacer()
                Button("Done") { showPatternSheet = false }
                    .buttonStyle(.borderedProminent)
            }
        }
        .padding()
        .frame(minWidth: 460)
    }

    /// `{1}`, `{2}`, … for `model.slotsToDraw(for:)`, `{input}`, and — only inside an
    /// `<each>` block, where they're legal (`FlowValidator.reTemplateToken` / `checkTemplate
    /// Placeholders`'s `inEach`, hazard 9) — `{index}`/`{item}`. Tapping one appends it to the
    /// pattern: this box has no reliable cursor-position API at the app's macOS 14.0 floor, so
    /// "insert" here means "append", not a mid-string splice.
    private func placeholderChips(row: Row) -> some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 4) {
                ForEach(placeholderTokens(row: row), id: \.self) { token in
                    Button {
                        let current = TextTools.unquoteWhole(row.settings ?? "")
                        model.setPattern(current + token, for: rowID)
                    } label: {
                        Text(token)
                            .font(.caption2.monospaced())
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(.quaternary.opacity(0.5), in: Capsule())
                    }
                    .buttonStyle(.plain)
                }
            }
        }
    }

    private func placeholderTokens(row: Row) -> [String] {
        // INPUTS-1: bound refs only, never `pendingExtraInputSlots` — an empty picker the
        // `+` revealed but nothing has been chosen for yet must not offer a `{n}` chip with
        // no input behind it.
        let slots = model.slotsToDraw(for: rowID)
        var tokens = slots >= 1 ? (1...slots).map { "{\($0)}" } : []
        tokens.append("{input}")
        if model.isInsideEach(rowID) {
            tokens.append(contentsOf: ["{index}", "{item}"])
        }
        return tokens
    }

    // MARK: - ES-UI-1: Extract Structured column list

    /// The `Extract Structured` schema editor. The row's settings string is a bare quoted
    /// column list (`"merchant, date, total"`) — the same first-quoted-span `setInstruction`
    /// reads and writes — so this reuses those helpers with a label that fits a column list.
    /// Clearing writes an empty settings string; `FlowEditorModel.warning(for:)` then flags the
    /// row so the failure surfaces in the editor, not only when `parseSchema` raises at run time.
    private func schemaEditor(row: Row) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Columns to extract")
                .font(.subheadline.weight(.semibold))
            let columns = quotedInstruction(row.settings)
            TextField("merchant, date, total, category", text: Binding(
                get: { columns ?? "" },
                set: { model.setInstruction($0.isEmpty ? nil : $0, for: rowID) }
            ), axis: .vertical)
            .plainCatTextInput()   // R3-FIX-1: no smart quotes/dashes in .cat text
            .lineLimit(1...3)
            .textFieldStyle(.roundedBorder)
            Text("Comma-separated — one name per field. A column name can't contain a comma.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    // MARK: - CFM: Save-row filename

    /// A `Save *` row's output file name, edited in place as the path token (a `path=` value
    /// or the first bare token). Clearing the box leaves the current name alone — an empty
    /// path would make the row's save fail, so nothing is written instead.
    private func saveFilenameField(_ row: Row) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(row.task == "Save Images" ? "Folder" : "File name")
                .font(.subheadline.weight(.semibold))
            TextField(FlowEditorModel.defaultSavePath(forTask: row.task ?? "") ?? "output.txt", text: Binding(
                get: { FlowSettings(row.settings).pathValue() ?? "" },
                set: { newValue in
                    guard !newValue.isEmpty else { return }
                    model.setPath(newValue, for: rowID)
                }
            ))
            .textFieldStyle(.roundedBorder)
        }
    }

    // MARK: - R9-4 input pickers

    @ViewBuilder
    private func inputs(_ row: Row) -> some View {
        let base = model.slotsToDraw(for: rowID)
        let canAdd = model.canAddInput(for: rowID)
        let slots = canAdd ? base + pendingExtraInputSlots : base
        if slots > 0 {
            VStack(alignment: .leading, spacing: 6) {
                Text(slots > 1 ? "Inputs" : "Input")
                    .font(.subheadline.weight(.semibold))
                ForEach(1...slots, id: \.self) { slot in
                    inputPicker(slot: slot)
                }
                // INPUTS-1 — the owner's ruling: present but quiet, a small `+` under the
                // last picker rather than a labelled button, offered only when the task's
                // shape actually takes another ref (`canAddInput`; `Diff`'s two fixed slots
                // never see this). `−` only retracts a pending, still-unbound `+` reveal —
                // it never deletes an already-bound ref from an unlabelled icon; a bound
                // slot's own picker already has an honest "None" for that (review note: an
                // icon with no label is the wrong place to put a destructive action).
                if canAdd {
                    HStack(spacing: 10) {
                        Button {
                            pendingExtraInputSlots += 1
                        } label: {
                            Image(systemName: "plus.circle")
                        }
                        .buttonStyle(.plain)
                        .foregroundStyle(.secondary)
                        if pendingExtraInputSlots > 0 {
                            Button {
                                pendingExtraInputSlots -= 1
                            } label: {
                                Image(systemName: "minus.circle")
                            }
                            .buttonStyle(.plain)
                            .foregroundStyle(.secondary)
                        }
                    }
                }
            }
        }
    }

    private func inputPicker(slot: Int) -> some View {
        Menu {
            Button("None") {
                model.setReference(to: nil, slot: slot, for: rowID)
                pendingExtraInputSlots = 0
            }
            Divider()
            ForEach(model.validInputs(for: rowID, slot: slot), id: \.rowID) { input in
                Button("\(input.number) — \(input.task)") {
                    model.setReference(to: input.rowID, slot: slot, for: rowID)
                    // A pick always leaves `model.slotsToDraw` accounting for this slot on
                    // its own — carrying a stale `pendingExtraInputSlots` forward would draw
                    // one extra empty picker past whatever's now genuinely bound.
                    pendingExtraInputSlots = 0
                }
            }
        } label: {
            HStack {
                Text(inputLabel(slot: slot))
                    .foregroundStyle(.secondary)
                Spacer()
                Text(currentInputLabel(slot: slot))
                Image(systemName: "chevron.up.chevron.down")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .padding(8)
            .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
        }
    }

    private func inputLabel(slot: Int) -> String {
        let count = model.slotsToDraw(for: rowID) + (model.canAddInput(for: rowID) ? pendingExtraInputSlots : 0)
        return count > 1 ? "Input \(slot)" : "Input"
    }

    private func currentInputLabel(slot: Int) -> String {
        if slot == 1, row?.refs.isEmpty == true, let auto = model.autoChainInputLabel(for: rowID) { return auto }   // RP-5
        guard let row = row, slot >= 1, slot <= row.refs.count,
              case .rowRef(let id) = row.refs[slot - 1] else {
            return "None"
        }
        // INPUTS-1: a slot `setReference` marked "nothing chosen yet" (hazard 2's fix, and
        // hazard 1's "clear in place") dangles exactly like a reference to a deleted row —
        // `isSlotUnset` is what tells the picker which honest word to use.
        if model.isSlotUnset(for: rowID, slot: slot) { return "None" }
        guard let target = model.row(withID: id) else { return "(?)" }
        let number = model.displayNumber(of: id) ?? "?"
        return "\(number) — \(FlowRowSummary.taskName(for: target))"
    }

    // MARK: - R9-1 settings fields

    private func settingsSection(_ row: Row) -> some View {
        // AS-1: the row's keys in source order (RT-4), merged with this selection's pending and cleared fields, in places that
        // don't move while the row is selected.
        let keys = model.settingFieldKeys(for: row.id)
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Text("Settings")
                    .font(.subheadline.weight(.semibold))
                rowHelpButton(row)
            }
            ForEach(keys, id: \.self) { key in
                settingField(key: key, row: row)
            }
            if keys.isEmpty {
                Text("No settings on this row yet.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            addSettingMenu(row: row)
        }
        // AS-1: another row gets new fields, so a field can never report its text to a row it wasn't drawn for.
        .id(row.id)
    }

    /// RT-4 — the per-key control shape: a prose key gets a short multi-line field, a
    /// `separator` gets the escape-visible field (below), everything else stays single-line.
    @ViewBuilder
    private func settingField(key: String, row: Row) -> some View {
        if key == "separator" {
            separatorField(row: row)
        } else {
            let settings = FlowSettings(row.settings)
            HStack(alignment: .top, spacing: 6) {
                Text(key)
                    .font(.caption.monospaced())
                    .frame(width: 90, alignment: .trailing)
                settingHelpButton(key: key, row: row)
                if Self.proseSettingKeys.contains(key) {
                    TextField("value", text: Binding(
                        // FIX-7 / AS-1: select-all-and-retype must not make the field vanish
                        // mid-edit — a cleared token is removed (SP-2), the model keeps the field.
                        get: { settings.value(for: key) ?? "" },
                        set: { model.typeSettingField(key, text: $0, for: row.id) }   // R8, AS-R10
                    ), axis: .vertical)
                    .plainCatTextInput()   // R3-FIX-1: no smart quotes/dashes in .cat text
                    .lineLimit(1...4)
                    .textFieldStyle(.roundedBorder)
                    .font(.caption)
                    .disabled(!editable)
                } else {
                    TextField("value", text: Binding(
                        get: { settings.value(for: key) ?? "" },
                        set: { model.typeSettingField(key, text: $0, for: row.id) }   // R8, AS-R10
                    ))
                    .plainCatTextInput()   // R3-FIX-1: no smart quotes/dashes in .cat text
                    .textFieldStyle(.roundedBorder)
                    .font(.caption)
                    .disabled(!editable)
                }
                removeSettingButton(key: key, row: row)
            }
        }
    }

    /// AS-1 (AS-R1) // SPEC-Q262 — only the fields where clearing writes `key=""` need a way to take the setting off the row.
    @ViewBuilder
    private func removeSettingButton(key: String, row: Row) -> some View {
        if FlowSettingsEditor.keepsEmptyValue(task: row.task, key: key) {
            Button {
                model.removeSettingField(key, for: row.id)
            } label: {
                Image(systemName: "minus.circle")
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
            .help("Remove the \(key) setting")
            .accessibilityLabel("Remove the \(key) setting")
            .disabled(!editable)
        }
    }

    // MARK: - SH-1: setting help

    private static let helpButtonWidth: CGFloat = 16

    /// SH-Q1 — the "?" after a setting's name; it opens that setting's help.
    private func settingHelpButton(key: String, row: Row) -> some View {
        Button {
            helpKey = key
        } label: {
            Image(systemName: "questionmark.circle")
                .frame(width: Self.helpButtonWidth)
        }
        .buttonStyle(.plain)
        .foregroundStyle(.secondary)
        .help("Explain \(key)")
        .accessibilityLabel("Explain the \(key) setting")
        .popover(isPresented: Binding(get: { helpKey == key },
                                      set: { if !$0, helpKey == key { helpKey = nil } }),
                 arrowEdge: .bottom) {
            if let help = SettingHelpCatalog.help(for: row, key: key, catalog: catalog) {
                SettingHelpPopover(help: help,
                                   onUse: editable ? { useExample($0, key: key, rowID: row.id) } : nil)
            } else {
                SettingHelpMessagePopover(message: SettingHelpCatalog.missingSentence(for: row, key: key))
            }
        }
    }

    /// SH-Q4 — the "?" after the *Settings* title: every setting the row can take, added or not.
    private func rowHelpButton(_ row: Row) -> some View {
        Button {
            showsRowHelp = true
        } label: {
            Image(systemName: "questionmark.circle")
                .frame(width: Self.helpButtonWidth)
        }
        .buttonStyle(.plain)
        .foregroundStyle(.secondary)
        .help("Explain this row's settings")
        .accessibilityLabel("Explain this row's settings")
        .popover(isPresented: $showsRowHelp, arrowEdge: .bottom) {
            SettingsHelpListPopover(
                rowNote: SettingHelpCatalog.rowNote(for: row, catalog: catalog),
                entries: RowSettingKeys.menu(for: row, catalog: catalog).compactMap { key in
                    SettingHelpCatalog.help(for: row, key: key, catalog: catalog).map { .init(key: key, help: $0) }
                },
                emptyMessage: RowSettingKeys.needsModelChoice(for: row)
                    ? RowSettingKeys.chooseModelMessage : SettingHelpText.noSettingsMessage,
                onUse: editable ? { useExample($1, key: $0, rowID: row.id) } : nil)
        }
    }

    /// SH-Q3 — *Use* fills the field the way its binding would (the separator field is shown escaped), then the popover
    /// closes (SH-L5, lead's call).
    private func useExample(_ example: String, key: String, rowID: UUID) {
        let text = key == "separator" ? Self.unescapedFromDisplay(example) : example
        model.useSettingSample(key, text: text, for: rowID)
        helpKey = nil
        showsRowHelp = false
    }

    /// RT-4 (§3 rule 4) — a string value, not a mode or number: `query`/`contains`/`expected`/
    /// `text`/`naming` get room to wrap rather than a cramped one-line field. `separator` is
    /// excluded (`settingField` routes it to `separatorField` instead) — its value is a short
    /// symbolic string, not prose, and needs to stay visibly escaped (below), which a real
    /// multi-line box would defeat by rendering `\n` as an actual, easy-to-miss blank line.
    private static let proseSettingKeys: Set<String> = ["query", "contains", "expected", "text", "naming"]

    /// RT-4 (escape-visibility) — `separator`'s value round-trips through the same `\n`/`\t`
    /// escapes a quoted settings value does (`FlowSettingsEditor.quote` / `FlowSettings
    /// .unquote`), so it's shown and edited as that escaped literal — `\n`, two characters —
    /// rather than the real, invisible control character `FlowSettings.value(for:)` already
    /// decoded it to. "Do not silently normalise": what's on screen is what's on disk.
    private func separatorField(row: Row) -> some View {
        let settings = FlowSettings(row.settings)
        return VStack(alignment: .leading, spacing: 2) {
            HStack(alignment: .top, spacing: 6) {
                Text("separator")
                    .font(.caption.monospaced())
                    .frame(width: 90, alignment: .trailing)
                settingHelpButton(key: "separator", row: row)
                TextField("value", text: Binding(
                    get: { Self.escapedForDisplay(settings.value(for: "separator") ?? "") },
                    set: { model.editSettingField("separator", text: Self.unescapedFromDisplay($0), for: row.id) }
                ))
                .plainCatTextInput()   // R3-FIX-1: no smart quotes/dashes in .cat text
                .textFieldStyle(.roundedBorder)
                .font(.caption.monospaced())
                .disabled(!editable)
                removeSettingButton(key: "separator", row: row)
            }
            Text("Shown escaped — \\n is a newline, \\t is a tab.")
                .font(.caption2)
                .foregroundStyle(.secondary)
                .padding(.leading, 96 + Self.helpButtonWidth + 6)   // under the field, past its "?"
        }
    }

    /// The exact inverse pair `FlowSettingsEditor.quote`/`FlowSettings.unquote` already
    /// implement, reused rather than re-derived — stripped of (added back for) the surrounding
    /// quote marks those two assume, since a settings *value* (not a whole quoted token) has
    /// none. Not `private`: `CatFlowSettingsListEditorTests` asserts against these directly.
    static func escapedForDisplay(_ value: String) -> String {
        String(FlowSettingsEditor.quote(value).dropFirst().dropLast())
    }

    static func unescapedFromDisplay(_ text: String) -> String {
        FlowSettings.unquote("\"\(text)\"")
    }

    @ViewBuilder
    private func addSettingMenu(row: Row) -> some View {
        if RowSettingKeys.needsModelChoice(for: row) {
            // AS-3: the keys come from the model, so there is no menu until one is chosen.
            Text(RowSettingKeys.chooseModelMessage)
                .font(.caption)
                .foregroundStyle(.secondary)
        } else {
            let known = Self.knownSettingKeys(for: row, catalog: catalog)
            Menu {
                ForEach(known, id: \.self) { key in
                    Button(key) { model.chooseSetting(key, for: row.id) }
                }
            } label: {
                Label("Add a setting…", systemImage: "plus")
                    .font(.caption)
            }
            .disabled(!editable || known.isEmpty)
        }
    }

    /// The keys *Add a setting…* offers for a row, in menu order: `RowSettingKeys` (AS-R3), which takes
    /// them from the code that reads them.
    nonisolated static func knownSettingKeys(for row: Row, catalog: [ModelEntry]) -> [String] {
        RowSettingKeys.menu(for: row, catalog: catalog)
    }

    // MARK: - FILE-2: the File section (an in-flow list, a panel only for something new)

    /// Whether this row's task takes a path (a `Read *`/`Save *` of a file or folder).
    nonisolated static func hasPathSetting(_ task: String) -> Bool {
        guard let desc = TaskCatalog.get(task) else { return false }
        switch desc.accepts {
        case .single(.file), .single(.folder): return true
        default: return false
        }
    }

    @State private var creatingFolder = false
    @State private var newFolderName = ""

    /// FILE-2 (owner-ruled 2026-09-11, widened 2026-09-12): the "In this flow" list is never
    /// shown *empty*, but it is no longer gated on "something already chosen" — it shows
    /// whenever there is something real to offer: a current pick (even a flagged one) **or**
    /// the flow folder already holding a matching candidate. A genuinely fresh row in a
    /// genuinely empty flow still shows nothing to list, just "Create a folder here" (+ "Add
    /// from my Mac…" for a `.file` task).
    ///
    /// **Why the widening:** the original two-state design left a real row-2 flow with no way
    /// to point a *second*, still-unset `Read Images` row at a folder `Read Images` row 1
    /// already created — "Create a folder here" only makes a *new* one, and there was no list
    /// to pick the existing one from until the row already had *a* path. Owner-reported
    /// 2026-09-12; fixed by widening the list's gate rather than adding a separate affordance.
    ///
    /// **A `.folder` task drops "Add from my Mac…" entirely** (owner, 2026-09-12): Create a
    /// folder here + the in-flow list's per-row Reveal in Finder already cover bringing
    /// content in (create, then drag files into the revealed folder), and the panel's own
    /// "browse an existing folder in from elsewhere" motion doesn't fit that model as
    /// cleanly. A `.file` task keeps the panel — there's no folder/create equivalent for a
    /// single new file, so removing it there would leave no way to add one.
    private func chooseFileButton(task: String) -> some View {
        let wantsFolder = (task == "Read Images" || task == "Read Files")
        let flowDir = model.workspace.directory(for: model.flowID)
        let currentToken = row.flatMap { FlowSettings($0.settings).pathValue() }
        let entries = Self.inFlowEntries(task: task, flowDir: flowDir, wantsFolder: wantsFolder)

        return VStack(alignment: .leading, spacing: 6) {
            Text("File")
                .font(.subheadline.weight(.semibold))

            if Self.shouldShowInFlowList(currentToken: currentToken, entries: entries) {
                inFlowList(entries: entries, currentToken: currentToken, flowDir: flowDir, task: task)
            }

            if wantsFolder {
                createFolderControl(flowDir: flowDir)
            } else {
                Button {
                    chooseFile(task: task)
                } label: {
                    Label(Self.addFromMacLabel(for: task), systemImage: "folder.badge.plus")
                }
                .buttonStyle(.plain)
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
            }
        }
    }

    /// The "In this flow" box: one row per flat entry the task accepts, plus — per the
    /// owner's ruling on a stored path that isn't one of them (a nested path from before FILE-2,
    /// or a since-deleted one) — the current token shown anyway, flagged, never silently
    /// dropped. Never rendered with zero rows: the caller only shows it when `currentToken` is
    /// set (always ≥1 row, in the list or flagged) or `entries` is non-empty (≥1 real
    /// candidate, none marked current — a fresh row picking its first path from what's already
    /// there).
    ///
    /// Matching is **slash-insensitive** (`Self.tokensMatch`): the `Read Images`/`Read Files`
    /// sample seed (and any flow written before FILE-2) can carry a bare folder name with no
    /// trailing `/`, which is the same folder a listed entry names *with* one — comparing the
    /// raw strings would wrongly flag it as "not in this list" (owner-reported, 2026-09-11).
    private func inFlowList(entries: [FlowRowInspectorView.InFlowEntry], currentToken: String?,
                            flowDir: URL, task: String) -> some View {
        var rows = entries
        if let currentToken {
            let currentIsListed = entries.contains { Self.tokensMatch($0.token, currentToken) }
            if !currentIsListed {
                // Owner ruling, 2026-09-11 (open question 2): a stored path that isn't one of
                // the flat entries — nested from before FILE-2, or since-deleted — is still
                // shown, as its own row, flagged, never silently dropped.
                let status = Self.currentPickStatus(token: currentToken, entries: entries, flowDir: flowDir)
                let note = (status == .missing) ? "missing" : "not in this list"
                rows.insert(.init(token: currentToken, isDirectory: currentToken.hasSuffix("/"),
                                  count: nil, note: note), at: 0)
            }
        }

        return VStack(alignment: .leading, spacing: 4) {
            Text("In this flow")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
            ForEach(rows, id: \.token) { entry in
                inFlowRow(entry, isCurrent: currentToken.map { Self.tokensMatch(entry.token, $0) } ?? false,
                         flowDir: flowDir, task: task)
            }
        }
        .padding(8)
        .background(.quaternary.opacity(0.3), in: RoundedRectangle(cornerRadius: 6))
    }

    /// One row of the "In this flow" list. The current pick is disabled — tapping it again is
    /// a no-op — everything else is a one-tap switch (no confirmation: it's a settings edit
    /// like any other in this pane, not a destructive one). Every **folder** row (owner,
    /// 2026-09-11) carries its own "Reveal in Finder" — the container is awkward to reach any
    /// other way, so every folder gets the same escape hatch a freshly-created one does, not
    /// only the current one when it happens to be empty.
    private func inFlowRow(_ entry: FlowRowInspectorView.InFlowEntry, isCurrent: Bool,
                           flowDir: URL, task: String) -> some View {
        HStack(spacing: 6) {
            Button {
                model.setPath(entry.token, for: rowID)
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: isCurrent ? "largecircle.fill.circle" : "circle")
                        .foregroundStyle(isCurrent ? Color.accentColor : .secondary)
                    Text(entry.token)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    if let count = entry.count {
                        Text("\(count) \(Self.countNoun(task: task, count: count))")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    if let note = entry.note {
                        Text(note)
                            .font(.caption)
                            .foregroundStyle(.orange)
                    }
                }
            }
            .buttonStyle(.plain)
            .disabled(isCurrent)
            Spacer()
            // A "missing" flagged row names nothing real to reveal; every other folder does.
            if Self.canReveal(entry) {
                Button("Reveal in Finder") {
                    NSWorkspace.shared.activateFileViewerSelecting([flowDir.appendingPathComponent(entry.token)])
                }
                .buttonStyle(.link)
                .font(.caption)
            }
        }
    }

    /// A directory token compares equal regardless of a trailing `/` — the `Read Images`/
    /// `Read Files` sample seed predates FILE-1's trailing-slash convention, and any flow
    /// written before FILE-2 could carry the same bare form. `nonisolated` so it's testable.
    nonisolated static func tokensMatch(_ a: String, _ b: String) -> Bool {
        func strip(_ s: String) -> String { s.hasSuffix("/") ? String(s.dropLast()) : s }
        return strip(a) == strip(b)
    }

    /// Whether an "In this flow" row gets a "Reveal in Finder" link (owner, 2026-09-11: every
    /// folder row, not only the current one when it's empty). A `"missing"`-flagged row names
    /// nothing real on disk to reveal.
    nonisolated static func canReveal(_ entry: InFlowEntry) -> Bool {
        entry.isDirectory && entry.note != "missing"
    }

    /// Whether the "In this flow" box renders at all. Widened 2026-09-12 (owner-reported gap):
    /// a fresh row — no `currentToken` yet — still shows the box when the flow folder already
    /// holds a real candidate, so a *second* `Read Images` row can pick the folder a first one
    /// already created instead of only being offered "Create a folder here" (which would make
    /// a colliding new one). A genuinely fresh row in a genuinely empty flow still shows
    /// nothing — the box is never rendered with zero rows either way.
    nonisolated static func shouldShowInFlowList(currentToken: String?, entries: [InFlowEntry]) -> Bool {
        currentToken != nil || !entries.isEmpty
    }

    /// "Create a folder here" (owner approved 2026-09-11): an empty subfolder in the flow,
    /// the row's path set to it with a trailing `/`, and a nudge to Reveal in Finder once it's
    /// picked (`inFlowList`'s empty-folder hint) — the container is awkward to reach by hand,
    /// so dragging files in via Finder is the honest way to fill it.
    private func createFolderControl(flowDir: URL) -> some View {
        Group {
            if creatingFolder {
                HStack(spacing: 6) {
                    TextField("Folder name", text: $newFolderName)
                        .textFieldStyle(.roundedBorder)
                        .font(.caption)
                        .onSubmit { createFolder(flowDir: flowDir) }
                    Button("Create") { createFolder(flowDir: flowDir) }
                        .disabled(newFolderName.trimmingCharacters(in: .whitespaces).isEmpty)
                    Button("Cancel") {
                        creatingFolder = false
                        newFolderName = ""
                    }
                }
                .font(.caption)
            } else {
                Button {
                    creatingFolder = true
                } label: {
                    Label("Create a folder here", systemImage: "folder.badge.plus")
                }
                .buttonStyle(.plain)
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 6))
            }
        }
    }

    private func createFolder(flowDir: URL) {
        do {
            let token = try Self.createFolder(named: newFolderName, in: flowDir)
            model.setPath(token, for: rowID)
            creatingFolder = false
            newFolderName = ""
        } catch {
            model.saveError = (error as CustomStringConvertible).description
        }
    }

    /// R11-0b's rule: the chooser **copies in** — it stores a bare filename, never a
    /// security-scoped bookmark or an absolute path, so the flow folder stays a
    /// self-contained thing that runs after a zip-and-send.
    ///
    /// **FILE-2:** no `directoryURL` is set. FILE-1-FIX-1 confirmed a sandboxed `NSOpenPanel`
    /// cannot be pointed inside the app's container — it runs out of process in Powerbox
    /// (`com.apple.appkit.xpc.openAndSavePanelService`), which has no access to it. This panel
    /// is now only for bringing in something *new*, so AppKit's own default location (where the
    /// user's files actually are) is exactly right, unmodified.
    private func chooseFile(task: String) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = (task == "Read Images" || task == "Read Files")
        panel.allowsMultipleSelection = false
        if let types = Self.utTypes(for: task) {
            panel.allowedContentTypes = types
        }
        guard panel.runModal() == .OK, let chosen = panel.url else { return }
        copyInAndSetPath(chosen)
    }

    private func copyInAndSetPath(_ chosen: URL) {
        let flowDir = model.workspace.directory(for: model.flowID)
        do {
            let stored = try Self.copyIn(chosen, toFlowDir: flowDir)
            model.setPath(stored, for: rowID)
        } catch {
            model.saveError = "Couldn't copy '\(chosen.lastPathComponent)' into the flow's folder — pick a file you can read."
        }
    }

    /// Copy `chosen` into `flowDir` (R11-0b — a bare name that survives a zip-and-send) and
    /// return the path token to store in the row's settings.
    ///
    /// **FILE-1:** when `chosen` is *already inside* `flowDir` (the Properties button now opens
    /// there), copy nothing — the per-item `removeItem` + `copyItem` loop would delete each
    /// file and then copy the file it just deleted. Store its **flow-relative** path instead:
    /// slash-separated (`FlowWorkspace.resolve` accepts that and rejects only absolute / `..`),
    /// with a directory's trailing `/` kept so `CatParser.splitModelSettings` reads
    /// `receipts/jan/` as a path, not an HF repo id (SPEC-Q96). *(A nested file with no
    /// extension — `receipts/scan1` — still parses as a model: DA-8's territory, not fixed
    /// here.)*
    ///
    /// `nonisolated static` so the copy/no-copy decision is unit-testable without a View.
    nonisolated static func copyIn(_ chosen: URL, toFlowDir flowDir: URL) throws -> String {
        let fm = FileManager.default
        try fm.createDirectory(at: flowDir, withIntermediateDirectories: true)

        if let relative = relativePath(of: chosen, under: flowDir) {
            return relative
        }

        if chosen.hasDirectoryPath {
            let destDir = flowDir.appendingPathComponent(chosen.lastPathComponent)
            try fm.createDirectory(at: destDir, withIntermediateDirectories: true)
            for url in try fm.contentsOfDirectory(at: chosen, includingPropertiesForKeys: nil) {
                let dest = destDir.appendingPathComponent(url.lastPathComponent)
                if fm.fileExists(atPath: dest.path) { try fm.removeItem(at: dest) }
                try fm.copyItem(at: url, to: dest)
            }
            return chosen.lastPathComponent
        }
        let dest = flowDir.appendingPathComponent(chosen.lastPathComponent)
        if fm.fileExists(atPath: dest.path) { try fm.removeItem(at: dest) }
        try fm.copyItem(at: chosen, to: dest)
        return chosen.lastPathComponent
    }

    /// `url`'s slash-separated path relative to `base`, or nil when `url` is not inside it.
    /// Both sides go through `resolvingSymlinksInPath()` — the app-container path is symlinked
    /// (`/var` ⇄ `/private/var`), the same reason `FlowWorkspace.resolve` does it. A directory
    /// keeps its trailing `/`.
    nonisolated static func relativePath(of url: URL, under base: URL) -> String? {
        let target = url.resolvingSymlinksInPath().pathComponents
        let root = base.resolvingSymlinksInPath().pathComponents
        guard target.count > root.count, Array(target.prefix(root.count)) == root else {
            return nil
        }
        let relative = target.dropFirst(root.count).joined(separator: "/")
        return url.hasDirectoryPath ? relative + "/" : relative
    }

    /// The open panel's allowed types for a task's sample-replaceable file (nil = any).
    nonisolated static func utTypes(for task: String) -> [UTType]? {
        switch task {
        case "Read Audio": return [.audio]
        case "Read Text": return [.plainText, .text]
        case "Read Image", "Read Images": return [.image]
        case "Read PDF": return [.pdf]
        case "Read CSV": return [.commaSeparatedText]
        case "Read JSON": return [.json]
        default: return nil
        }
    }

    /// A short button label naming the kind of thing the panel is for, per task.
    nonisolated static func addFromMacLabel(for task: String) -> String {
        switch task {
        case "Read Images": return "Add images from my Mac…"
        case "Read Files": return "Add files from my Mac…"
        case "Read Image": return "Add an image from my Mac…"
        case "Read Audio": return "Add an audio file from my Mac…"
        case "Read Text": return "Add a text file from my Mac…"
        case "Read PDF": return "Add a PDF from my Mac…"
        case "Read CSV": return "Add a CSV file from my Mac…"
        case "Read JSON": return "Add a JSON file from my Mac…"
        default: return "Add from my Mac…"
        }
    }

    private static func countNoun(task: String, count: Int) -> String {
        if task == "Read Images" { return count == 1 ? "image" : "images" }
        return count == 1 ? "file" : "files"
    }

    // MARK: - FILE-2: the flow-folder list (flat, task-filtered, no macOS involved)

    /// One entry the in-flow list offers: its flow-relative token — the exact one FILE-1's
    /// guard writes, trailing `/` on a directory — plus a count for directories and, only for
    /// the synthesized "current but not listed" row, a flagging note.
    nonisolated struct InFlowEntry: Equatable {
        let token: String
        let isDirectory: Bool
        let count: Int?
        var note: String?

        init(token: String, isDirectory: Bool, count: Int?, note: String? = nil) {
            self.token = token
            self.isDirectory = isDirectory
            self.count = count
            self.note = note
        }
    }

    /// Where a row's stored path stands relative to the flat list — resolves the owner's
    /// ruling that a stored path never goes unshown, even when it isn't one of the flat picks
    /// (a nested path from before FILE-2, or a folder/file since deleted).
    enum CurrentPickStatus: Equatable {
        case inList
        case notInList
        case missing
    }

    /// Names FILE-2 always skips regardless of task: the flow's own `.cat` (a flow folder
    /// holds exactly one), dotfiles/dirs (`.blobs`, `.trash`, `.improvise`, …), and the
    /// `uses:` snapshot directory.
    nonisolated static func isReservedFlowFolderName(_ name: String) -> Bool {
        name.hasPrefix(".") || name.hasSuffix(".cat") || name == "used"
    }

    /// FILE-2's in-flow list contents: directories for a `.folder` task (Read Images / Read
    /// Files), matching files for a `.file` task — **flat**, no recursion into subfolders
    /// (owner's ruling; `FlowWorkspace.resolve` supports nesting so this can grow later).
    /// `nonisolated static` so the filter is testable without a View.
    nonisolated static func inFlowEntries(task: String, flowDir: URL, wantsFolder: Bool) -> [InFlowEntry] {
        let fm = FileManager.default
        guard let contents = try? fm.contentsOfDirectory(
            at: flowDir, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles]
        ) else { return [] }
        let types = utTypes(for: task)
        var entries: [InFlowEntry] = []
        for url in contents {
            let name = url.lastPathComponent
            guard !isReservedFlowFolderName(name) else { continue }
            let isDir = (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false
            if wantsFolder {
                guard isDir else { continue }
                entries.append(InFlowEntry(token: name + "/", isDirectory: true,
                                           count: countMatchingFiles(in: url, task: task)))
            } else {
                guard !isDir else { continue }
                if let types, !matches(url, types) { continue }
                entries.append(InFlowEntry(token: name, isDirectory: false, count: nil))
            }
        }
        return entries.sorted { $0.token.localizedStandardCompare($1.token) == .orderedAscending }
    }

    private nonisolated static func matches(_ url: URL, _ types: [UTType]) -> Bool {
        guard let fileType = UTType(filenameExtension: url.pathExtension) else { return false }
        return types.contains { fileType.conforms(to: $0) }
    }

    /// The count shown beside a directory entry — an estimate for display, not the row's own
    /// matching logic (a `pattern=` setting on the actual row isn't consulted here).
    private nonisolated static func countMatchingFiles(in folder: URL, task: String) -> Int {
        let fm = FileManager.default
        guard let contents = try? fm.contentsOfDirectory(
            at: folder, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]
        ) else { return 0 }
        let files = contents.filter { !$0.hasDirectoryPath }
        guard task == "Read Images" else { return files.count }
        let imageExts: Set<String> = ["jpg", "jpeg", "png", "gif", "bmp", "webp", "tiff"]
        return files.filter { imageExts.contains($0.pathExtension.lowercased()) }.count
    }

    nonisolated static func currentPickStatus(token: String, entries: [InFlowEntry],
                                              flowDir: URL) -> CurrentPickStatus {
        if entries.contains(where: { tokensMatch($0.token, token) }) { return .inList }
        let url = flowDir.appendingPathComponent(token)
        return FileManager.default.fileExists(atPath: url.path) ? .notInList : .missing
    }

    /// "Create a folder here": a fresh, empty subfolder in the flow, named by the user.
    /// `nonisolated static` so name validation + the create-vs-refuse decision are testable
    /// without a View. Refuses a name that collides, rather than silently disambiguating one.
    nonisolated static func createFolder(named rawName: String, in flowDir: URL) throws -> String {
        let name = rawName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty, !name.contains("/"), name != ".", name != ".." else {
            throw FlowFolderCreateError.invalidName
        }
        let fm = FileManager.default
        try fm.createDirectory(at: flowDir, withIntermediateDirectories: true)
        let dest = flowDir.appendingPathComponent(name, isDirectory: true)
        guard !fm.fileExists(atPath: dest.path) else {
            throw FlowFolderCreateError.alreadyExists(name)
        }
        try fm.createDirectory(at: dest, withIntermediateDirectories: false)
        return name + "/"
    }

    // MARK: - RT-5: the no-dead-ends backstop

    /// The row's raw settings string, one monospaced `TextEditor`, committed on blur — not
    /// live per-keystroke like every other box here, because a commit re-validates the whole
    /// row, and validating mid-keystroke against an unterminated quote would refuse constantly
    /// while the user is still typing. Read-only when `!editable`: the outer `ScrollView`'s
    /// `.disabled(!editable)` already covers this (a disabled `TextEditor` can't be typed into
    /// or focused, so the commit-on-blur path simply never fires). Hidden entirely when
    /// `isFrozen` (the call site, `body`). FV-1 (R-FV-b): labelled "Raw settings", not "Row
    /// text" — the number, the task and the model aren't in this box and can't be edited here.
    private func rowTextDisclosure(_ row: Row) -> some View {
        DisclosureGroup("Raw settings") {
            VStack(alignment: .leading, spacing: 4) {
                TextEditor(text: Binding(
                    get: { rowTextDraft ?? row.settings ?? "" },
                    set: { model.typeRawSettings($0, for: rowID) }   // R8 straighten, R13 write what checks straight to the row
                ))
                .font(.caption.monospaced())
                .plainCatTextInput()   // R3-FIX-1: no smart quotes/dashes in .cat text
                .frame(minHeight: 60, maxHeight: 160)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(.quaternary))
                .focused($rowTextFocused)
                .onChange(of: rowTextFocused) { _, isFocused in
                    EditorLog.step("Raw settings focus changed; focused", isFocused)
                    if !isFocused { model.endRawEditSession(); commitRowTextAfterMouseUp() }
                }
                // §7 copy, verbatim.
                Text("The row's settings text, exactly as the file stores it — quote marks included.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                if let rowTextRefusal {
                    // §8 copy, verbatim — not invented at the call site.
                    Label("That change wouldn't check: \(rowTextRefusal). The row's text is unchanged until it does.",
                          systemImage: "exclamationmark.triangle.fill")
                        .font(.caption2)
                        .foregroundStyle(.orange)
                }
            }
            .padding(.top, 4)
        }
        .font(.caption)
    }

    /// A refusal leaves `rowTextDraft` exactly as typed ("left dirty" — never silently
    /// dropped back to the last-committed value); acceptance clears it, so the box falls back
    /// to reading `row.settings` (now equal to the draft) directly.
    private func commitRowText(_ row: Row) {
        model.commitRawSettingsDraft()
    }

    /// R3-FIX-2 (2026-11-24): losing focus is caused by the very click that landed on Run / Save / another row. Committing the draft
    /// *during* that click changes the document, which re-evaluates the toolbar (Run ↔ Install, enabled ↔ disabled) between
    /// mouse-down and mouse-up, so the first click only committed and the action needed a second. The blur commit therefore waits
    /// for the mouse button to come up — by then the click's own action has run (Run, Save and a row change each commit the draft
    /// themselves first, so this later commit finds nothing left to do).
    private func commitRowTextAfterMouseUp() {
        Task { @MainActor in
            var waited = 0
            while NSEvent.pressedMouseButtons != 0, waited < 100 {   // ≤ 5 s, in case a button is held
                try? await Task.sleep(for: .milliseconds(50))
                waited += 1
            }
            try? await Task.sleep(for: .milliseconds(60))            // let the click's action fire first
            EditorLog.step("blur commit fires after mouse-up; pending", model.rawSettingsDraft != nil)
            model.commitRawSettingsDraft()
        }
    }

    // MARK: - R9-5 decisions & budget

    @ViewBuilder
    private func decisionsSection(_ row: Row) -> some View {
        let edges = model.deciderEdges(for: rowID)
        if !edges.isEmpty || isDecider(row) {
            VStack(alignment: .leading, spacing: 6) {
                Text("Decisions")
                    .font(.subheadline.weight(.semibold))
                ForEach(Array(edges.enumerated()), id: \.offset) { index, edge in
                    HStack(spacing: 6) {
                        TextField("tag", text: Binding(
                            get: { edge.tag },
                            set: { model.setClauseEdge(tag: $0.isEmpty ? nil : $0, target: edge.target, at: index, for: rowID) }
                        ))
                        .textFieldStyle(.roundedBorder)
                        .font(.caption)
                        .frame(width: 90)
                        Text("→")
                            .foregroundStyle(.secondary)
                        targetPicker(slot: index)
                        Button {
                            model.setClauseEdge(tag: nil, target: nil, at: index, for: rowID)
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                    }
                }
                if edges.isEmpty {
                    Text("No tags yet — add one to branch this row.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Button {
                    model.setClauseEdge(tag: "tag", target: nil, at: edges.count, for: rowID)
                } label: {
                    Label("Add tag", systemImage: "plus")
                        .font(.caption)
                }
                .disabled(!isDecider(row))
            }
        }
        let hasBudget = row.visitsLeq != nil || row.onBudget != nil
        if hasBudget || isDecider(row) {
            Divider()
            VStack(alignment: .leading, spacing: 6) {
                Text("Budget")
                    .font(.subheadline.weight(.semibold))
                HStack(spacing: 8) {
                    Text("max_visits")
                        .font(.caption)
                    TextField("∞", text: Binding(
                        get: { row.visitsLeq.map(String.init) ?? "" },
                        set: { model.setVisitsLeq(Int($0), for: rowID) }
                    ))
                    .textFieldStyle(.roundedBorder)
                    .font(.caption)
                    .frame(width: 60)
                    Text("on_budget")
                        .font(.caption)
                    TextField("fail", text: Binding(
                        get: { row.onBudget ?? "" },
                        set: { model.setOnBudget($0.isEmpty ? nil : $0, for: rowID) }
                    ))
                    .textFieldStyle(.roundedBorder)
                    .font(.caption)
                    .frame(width: 80)
                }
            }
        }
    }

    private func targetPicker(slot: Int) -> some View {
        // FIX-5: the *slot's own* tag, never `.first` (editing the second edge's target must
        // not rewrite the first's tag into a duplicate).
        let edges = model.deciderEdges(for: rowID)
        let currentTag = slot < edges.count ? edges[slot].tag : ""
        return Menu {
            Button("done") {
                model.setClauseEdge(tag: currentTag, target: 0, at: slot, for: rowID)
            }
            Button("resume") {
                model.setClauseEdge(tag: currentTag, target: -1, at: slot, for: rowID)
            }
            Divider()
            // FIX-5: only top-level rows are offerable — clause targets are Int row numbers,
            // and a nested row's dotted path ("2.1") has no numeric form.
            ForEach(model.document.rows, id: \.id) { candidate in
                let number = model.displayNumber(of: candidate.id).flatMap(Int.init) ?? 0
                Button("Row \(number) — \(FlowRowSummary.taskName(for: candidate))") {
                    model.setClauseEdge(tag: currentTag, target: number, at: slot, for: rowID)
                }
            }
        } label: {
            Text(targetLabel(targetPickerTarget(slot: slot), slot: slot))
                .font(.caption)
                .padding(6)
                .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 5))
        }
    }

    private func targetPickerTarget(slot: Int) -> Int {
        let edges = model.deciderEdges(for: rowID)
        guard slot < edges.count else { return 0 }
        return edges[slot].target
    }

    /// QR9: a stale slot (its target row was deleted) renders `(?N)` — the number it still
    /// carries is not an honest label.
    private func targetLabel(_ target: Int, slot: Int) -> String {
        if model.staleClauseSlots(for: rowID).contains(slot) { return "(?)" }
        switch target {
        case 0: return "done"
        case -1: return "resume"
        default: return "Row \(target)"
        }
    }

    // MARK: - Helpers

    private func isModelClass(_ task: String) -> Bool {
        TaskCatalog.get(task)?.taskClass == .model
    }

    private func isHumanClass(_ task: String) -> Bool {
        TaskCatalog.get(task)?.taskClass == .human
    }

    // MARK: - HU-2: "If nobody answers"

    /// A human row's waiting policy, above the generic Settings section. The App Store build
    /// (Ruling 3, 2026-09-11: "Wait-forever only in App Store") gets a single read-only line —
    /// there is nothing to author, but an imported flow's own `timeout=`/`default=` still
    /// displays honestly (`FlowEditorModel.waitPolicyDescription`, HU-3). The Direct build gets
    /// a picker between parking forever and giving up after a duration.
    private func humanWaitPolicySection(_ task: String, row: Row) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("If nobody answers")
                .font(.subheadline.weight(.semibold))
            if CapabilityGate.isAppStoreBuild {
                Text(FlowEditorModel.waitPolicyDescription(settings: row.settings))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                directHumanWaitPolicyControl(task, row: row)
            }
        }
    }

    /// Direct-build-only: a segmented picker between the two policies, mutually exclusive
    /// (`FlowEditorModel.setHumanWaitPolicy` clears the other in the same commit). Switching
    /// to "Give up after…" reveals a duration field and, for `Ask Human`, a **picker over the
    /// row's declared tags** (never free text — a typed default outside the tag set is exactly
    /// what E502 exists to catch). `Human Input` doesn't branch, so the spec fixes its default
    /// to `unchanged` (§10.1) and this shows it as a fixed label, not a field.
    private func directHumanWaitPolicyControl(_ task: String, row: Row) -> some View {
        let settings = FlowSettings(row.settings)
        let isWaitForever = settings.value(for: "wait") == "forever"
        let tags = row.tags ?? []
        return VStack(alignment: .leading, spacing: 6) {
            Picker("", selection: Binding<Bool>(
                get: { isWaitForever },
                set: { waitForever in
                    if waitForever {
                        model.setHumanWaitPolicy(.waitForever, for: rowID)
                    } else {
                        let dflt = (task == "Human Input") ? "unchanged" : (tags.first ?? "")
                        model.setHumanWaitPolicy(
                            .giveUpAfter(timeout: settings.value(for: "timeout") ?? "", default: dflt),
                            for: rowID)
                    }
                }
            )) {
                Text("Wait until answered").tag(true)
                Text("Give up after…").tag(false)
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            if !isWaitForever {
                HStack(spacing: 6) {
                    Text("timeout")
                        .font(.caption.monospaced())
                        .frame(width: 90, alignment: .trailing)
                    TextField("e.g. 10m", text: Binding(
                        get: { settings.value(for: "timeout") ?? "" },
                        set: { model.setSetting(key: "timeout", value: $0, for: rowID) }
                    ))
                    .textFieldStyle(.roundedBorder)
                    .font(.caption)
                }
                HStack(spacing: 6) {
                    Text("default")
                        .font(.caption.monospaced())
                        .frame(width: 90, alignment: .trailing)
                    if task == "Human Input" {
                        Text("unchanged")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        Picker("", selection: Binding(
                            get: { settings.value(for: "default") ?? tags.first ?? "" },
                            set: { model.setSetting(key: "default", value: $0, for: rowID) }
                        )) {
                            ForEach(tags, id: \.self) { tag in
                                Text(tag).tag(tag)
                            }
                        }
                        .labelsHidden()
                        .disabled(tags.isEmpty)
                    }
                }
            }
        }
    }

    /// OCP-2-2 — which per-run prompt control (if any) this row gets.
    enum PromptControl: Equatable {
        case instructionBox
        case modePicker(values: [String], defaultValue: String)
        /// ES-UI-1 — `Extract Structured`'s whole settings string *is* its column list, a bare
        /// quoted span with no `key=` label, so neither the instruction box nor the generic
        /// settings section offers it. This is an instruction-box-shaped editor with the right
        /// label for a column list.
        case schemaEditor
        /// RT-1 — `Template`'s whole settings string *is* its pattern (fact 11), the same
        /// "bare quoted span, no `key=`" shape as `schemaEditor`, with its own multi-line box
        /// and placeholder chips instead of a column-list label.
        case patternEditor
        /// RT-3 (§3 rule 4) — a short, structured authored value that isn't prose: `Compare`'s
        /// criterion (`"> 50"`) today. Same first-quoted-token read/write as `.instructionBox`,
        /// but a true single-line field — a multi-line box would misrepresent the value's type.
        case singleLineField(label: String)
        case none
    }

    /// A frame-backed row keeps its instruction box (FIX-6). `engines.vlm.describe_image`
    /// now gets one too — a prompt is its whole point, and OCP-2-1 makes it reach the model.
    /// An `engines.vlm.ocr` row is driven by its **named model's** `promptSupport`:
    /// `.freeText` → the instruction box, `.modes` → a picker, `.none` → nothing. Keyed on
    /// the capability, never on a model name (`CatalogBridge` is the one table where names
    /// live).
    private func promptControl(task: String, row: Row) -> PromptControl {
        guard let desc = TaskCatalog.get(task) else { return .none }
        if desc.refName.hasPrefix("frames/") { return .instructionBox }
        if desc.refName == "engines.vlm.describe_image" { return .instructionBox }
        if desc.refName == "engines.llm.extract_structured" { return .schemaEditor }   // ES-UI-1
        if desc.refName == "tools.text.template" { return .patternEditor }             // RT-1
        // RT-2 — the question a person is actually asked at run time. Written with the same
        // `setInstruction` (first quoted token) as every other `.instructionBox`: these rows
        // also carry `timeout=`/`default=`/`wait=`, which the splice already leaves alone.
        if desc.refName == "tools.human.ask_human" { return .instructionBox }
        if desc.refName == "tools.human.human_input" { return .instructionBox }
        // RT-3 — the diffusion prompt, read the same way `RealExecutor.runModel` reads it
        // (`RealExecutor.swift:469-479`, `firstBare()`) when the row has no input: the same
        // `engines.diffusion.generate_*` prefix, so a future fourth generator inherits the
        // box the day it lands, matching that call site instead of re-deriving its own list.
        if desc.refName.hasPrefix("engines.diffusion.generate_") { return .instructionBox }
        if desc.refName == "tools.compare.compare" { return .singleLineField(label: "Criterion") }  // RT-3
        if desc.refName == "engines.vlm.ocr" {
            switch modelPromptSupport(for: row) {
            case .freeText: return .instructionBox
            case .modes(let values, let def): return .modePicker(values: values, defaultValue: def)
            case .none: return .none
            }
        }
        return .none
    }

    /// The `promptSupport` of the row's named model (`.none` when it names nothing, or nothing
    /// runnable). Resolved via `CatalogBridge` → the injected registry resolver.
    private func modelPromptSupport(for row: Row) -> PromptSupport {
        guard let display = row.model,
              case let .runnable(slot, _, _) = CatalogBridge.resolve(display, catalog: catalog),
              let model = slot.modelEntry
        else { return .none }
        return resolvePromptSupport(model)
    }

    /// OCP-2-2 — recognition-mode picker for a `.modes` OCR model (PaddleOCR-VL). Writes the
    /// mode as the row's first quoted token (`OCR PaddleOCR-VL; "table"`), the same token the
    /// runtime reads via `firstBare()`; the default mode writes **nothing** so `firstBare()`
    /// is nil and the SDK's own default applies.
    private func modePicker(row: Row, values: [String], defaultValue: String) -> some View {
        let current = FlowSettings(row.settings).firstBare() ?? defaultValue
        return VStack(alignment: .leading, spacing: 6) {
            Text("Recognition mode")
                .font(.subheadline.weight(.semibold))
            Picker("", selection: Binding(
                get: { values.contains(current) ? current : defaultValue },
                set: { model.setInstruction($0 == defaultValue ? nil : $0, for: rowID) }
            )) {
                ForEach(values, id: \.self) { Text(Self.modeLabel($0)).tag($0) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
        }
    }

    private static func modeLabel(_ id: String) -> String {
        switch id {
        case "ocr": return "Text"
        case "table": return "Table"
        case "formula": return "Formula"
        case "chart": return "Chart"
        default: return id.capitalized
        }
    }

    /// OCP-2-3 (RULED: validator warns, runtime ignores). The row carries a prompt token its
    /// named model cannot consume — a `.none` model that ignores it, or a `.modes` value
    /// outside the model's set. The flow still runs (the runtime drops the value); this is
    /// the warning that makes the hidden field honest. Surfaced like the `CatalogBridge`
    /// substitution note.
    private func strandedPromptWarning(_ row: Row) -> String? {
        guard let task = row.task, let desc = TaskCatalog.get(task),
              desc.refName == "engines.vlm.ocr",
              let token = FlowSettings(row.settings).firstBare(), !token.isEmpty,
              let display = row.model
        else { return nil }
        return Self.strandedPromptMessage(token: token, display: display,
                                          support: modelPromptSupport(for: row))
    }

    // MARK: - FV-2: the frame view

    /// R-FV-a/c — a read-only, collapsed-by-default preview of the prompt `task`'s frame
    /// actually sends, rendered through `FramePreview.render` (`FlowKit/FramePreview.swift`) —
    /// the same function `RealExecutor` calls to run the row, so this view and a real run
    /// cannot diverge (§6 "drift between preview and run"). `nil` (`EmptyView`) for any task
    /// that isn't `refKind == .frame` — `Decide`'s prompt box stays SPEC-Q230, untouched (§8).
    ///
    /// LY-7/CL-7: a decision-encoder-bound decider row (Laya, CLM) never renders a frame at
    /// all — `RealExecutor.runDecisionDecider` skips `FramePreview.render` entirely for every
    /// family it serves — so this replaces the section with a one-line explanation instead of
    /// previewing text the row will never actually send.
    @ViewBuilder
    private func framePreviewSection(_ task: String, row: Row) -> some View {
        if let desc = TaskCatalog.get(task), desc.refKind == .frame {
            if let translateModel = RealExecutor.translateBoundModel(for: row, catalog: catalog) {
                // MC2-6 / FV-2: a Translate row naming TranslateGemma sends **this model's structured request**, not the
                // shared task frame — the frame would be rejected by its template. Rendered through the same
                // `TranslateRowRequest` a run uses, so only the run-time data (the real input text and the language
                // detected from it) differs from what is shown here.
                switch Result(catching: { try translatedPreview(row: row) }) {
                case .success(let preview):
                    DisclosureGroup("Prompt request") {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("\(translateModel.displayName) takes a structured translation request, not the shared task frame. The target comes from to=; the source language is detected from this row's input when it runs.")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                            ScrollView {
                                Text(preview.rendered)
                                    .font(.caption.monospaced())
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            .frame(maxHeight: 160)
                            Text(preview.sourceWasDetected
                                 ? "From \(translateModel.displayName)'s chat template. The preview's sample text reads as \(TranslateGemmaLanguages.name(forTemplateCode: preview.sourceCode) ?? preview.sourceCode); a run detects the real source."
                                 : "From \(translateModel.displayName)'s chat template. The preview's stand-in text has no detectable language, so it shows English; a run detects the real source.")
                                .font(.caption2)
                                .foregroundStyle(.tertiary)
                        }
                        .padding(.top, 4)
                    }
                    .font(.caption)
                case .failure(let error):
                    Label("This row's translation request couldn't be rendered for preview — \(String(describing: error))",
                          systemImage: "exclamationmark.triangle")
                        .font(.caption2)
                        .foregroundStyle(.orange)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            } else if let decisionModel = RealExecutor.decisionEngineBoundModel(for: row, catalog: catalog) {
                if decisionModel.family == InjectionGuardCheckpoint.family {
                    let refusal = InjectionGuardDecisionEngine.refusal(task: task, tags: RealExecutor.declaredTags(row))
                    Text(refusal ?? "\(decisionModel.displayName) checks the input for planted instructions. It doesn't read the question.")
                        .font(.caption2)
                        .foregroundStyle(refusal == nil ? AnyShapeStyle(.secondary) : AnyShapeStyle(.orange))
                } else {
                    Text("\(decisionModel.displayName) reads the criterion, the tags and the input directly; there is no prompt frame.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            } else {
                switch Result(catching: { try renderedFramePreview(task: task, desc: desc, row: row) }) {
                case .success(let rendered):
                    DisclosureGroup("Prompt frame") {
                        VStack(alignment: .leading, spacing: 4) {
                            // §7 copy, verbatim.
                            Text("Fixed by the task and shared with every runtime — your text above goes where {settings} is. To write a whole prompt yourself, use Template + Generate.")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                            ScrollView {
                                Text(rendered)
                                    .font(.caption.monospaced())
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            .frame(maxHeight: 160)
                            // §7 copy (Q6), verbatim — names the source without the pane pretending
                            // to have invented the wording.
                            Text("From \(FramePreview.frameFileName(refName: desc.refName)).frame.txt, published in the catalog.")
                                .font(.caption2)
                                .foregroundStyle(.tertiary)
                        }
                        .padding(.top, 4)
                    }
                    .font(.caption)
                case .failure:
                    // FV-4-1: a render failure used to vanish behind `try?` — silently no section
                    // at all, which is exactly how the `Revise`/`Verify` slot-count bug shipped
                    // and passed its own tests. Say so instead; the row itself is unaffected — a
                    // real run passes the full reference bundle (B1), never the preview's
                    // edit-time stand-ins.
                    Label("This row's frame couldn't be rendered for preview. The row itself is unaffected.",
                          systemImage: "exclamationmark.triangle")
                        .font(.caption2)
                        .foregroundStyle(.orange)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
    }

    /// Builds `FramePreview.render`'s arguments from what is knowable at edit time (the
    /// backlog's §4.1 table): `{settings}`/`{settings.KEY}` and `{tags}` are real — the same
    /// row and `RealExecutor.declaredTags` a run would use; every bound-reference placeholder
    /// (`{asset}`, `{asset list}`, `{input[N]}`, `{candidates}`) gets a stand-in naming the
    /// bound row instead of that row's actual (not-yet-produced) output; `{tools}` is real
    /// (`DeciderFrame.renderThinkTools`, derivable from the row's own decide-clause edges);
    /// `{transcript}` and the `; ctx` splice are stand-ins, since both only exist mid-run.
    private func renderedFramePreview(task: String, desc: TaskDescriptor, row: Row) throws -> String {
        let slots = model.slotsToDraw(for: rowID)
        let assets = (1...slots).map { slot in
            // §7: Judge's `{candidates}` gets its own stand-in — "the text from row N" would
            // misname a slot whose content is a future *candidate*, not a value to read as-is.
            let text = task == "Judge"
                ? "⟨the candidates, once the rows above run⟩"
                : standInInputText(slot: slot)
            return Asset(items: [Item(kind: .text, value: text, path: nil, sourceText: nil)])
        }
        let tags = RealExecutor.declaredTags(row)
        let tools = task == "Think" ? DeciderFrame.renderThinkTools(edges: row.clause?.edges ?? []) : []
        // §7 stand-ins — Think's transcript only exists mid-run; the `; ctx` splice only
        // fires when the row's own settings carry a `· ctx`/`; ctx` read marker (fact 14,
        // `FlowInterpreter.rowCtxMarkers` — deterministic from `row.settings` alone).
        let transcript = "⟨what the agent has tried so far, once it runs⟩"
        let context = FlowInterpreter.rowCtxMarkers(row).reads
            ? "⟨the shared context so far, once it runs⟩" : nil
        return try FramePreview.render(task: task, refName: desc.refName, settings: row.settings,
                                       assets: assets, tags: tags, tools: tools,
                                       transcript: transcript, context: context)
    }

    /// MC2-6: the preview of a `.translate` row's request. The slots become the same §7 stand-ins the frame previews
    /// use; `TranslateRowRequest` resolves `to=` strictly and detects the source from that stand-in text (falling back to
    /// the documented preview code when the stand-in has no detectable language).
    private func translatedPreview(row: Row) throws -> TranslateRowRequest.Preview {
        let slots = max(model.slotsToDraw(for: rowID), 1)
        let assets = (1...slots).map { slot in
            Asset(items: [Item(kind: .text, value: standInInputText(slot: slot), path: nil, sourceText: nil)])
        }
        return try TranslateRowRequest.preview(settings: row.settings,
                                               inputText: DeciderFrame.flatTexts(assets).joined(separator: "\n"))
    }

    /// The `{asset}`/`{input[N]}` stand-in for one input slot — §7's copy, built the same way
    /// `currentInputLabel(slot:)` builds its own "N — Task" label (fact 24), so the two can
    /// never disagree about which row a slot names.
    private func standInInputText(slot: Int) -> String {
        let label = currentInputLabel(slot: slot)
        return label == "None" ? "⟨no input bound yet⟩" : "⟨the text from row \(label)⟩"
    }

    /// RT-4 (fact 23, Tier-2 "key/bare shadowing") — `Web Search`/`Rerank` read
    /// `value(for: "query") ?? firstBare()` (`Tools/WebSearchTool.swift:154`,
    /// `RealExecutor.swift`'s `engines.rerank.` branch): when a row carries **both**, the key
    /// silently wins and the pane said nothing. Same amber `Label` shape `strandedPromptWarning`
    /// uses. Copy from §8, not invented here.
    ///
    /// Fact 23 names `Retrieve` too, but `RetrieveTool.run` (`Tools/IndexStoreTools.swift:288`)
    /// never reads a `query` setting at all — its query is the bound **vector** input, not
    /// text, and since AS-2 the Add menu doesn't offer `query` there either. Scoped here to
    /// the two tasks actually verified to read it this way.
    private func shadowingWarning(_ row: Row) -> String? {
        guard let task = row.task, task == "Web Search" || task == "Rerank"
        else { return nil }
        let settings = FlowSettings(row.settings)
        guard settings.value(for: "query") != nil,
              let bare = settings.firstBare(), !bare.isEmpty
        else { return nil }
        return Self.shadowingMessage(key: "query")
    }

    /// The pure decision behind `shadowingWarning` — `nonisolated static` so it's
    /// unit-testable without a View, same reasoning as `strandedPromptMessage`.
    nonisolated static func shadowingMessage(key: String) -> String {
        "This row sets both \(key)= and a bare value. \(key)= is the one that runs."
    }

    /// The pure decision behind `strandedPromptWarning` — `nil` when the token is fine for the
    /// model, else the sentence. `nonisolated static` so it is unit-testable without a View.
    nonisolated static func strandedPromptMessage(token: String, display: String,
                                                  support: PromptSupport) -> String? {
        switch support {
        case .freeText:
            return nil
        case .none:
            return "\(display) transcribes with a fixed prompt — \"\(token)\" won't reach it. Remove it, or pick a model that takes an instruction."
        case .modes(let values, _):
            guard !values.contains(token) else { return nil }
            return "\"\(token)\" isn't a recognition mode \(display) understands (\(values.joined(separator: ", "))) — this row will run in the default mode."
        }
    }

    // MARK: - FV-3: the five tasks that ignore the instruction box

    /// §0's finding: `promptControl` gives every `refKind == .frame` task the instruction box
    /// (fact 3), but five of the sixteen frames never read `{settings}` at all —
    /// `Answer`/`Revise`/`Verify`/`Think` have no `{settings}` placeholder whatsoever,
    /// `Translate` reads only the keyed `{settings.to}`. Derived from the frame file's own
    /// text (`!frameText.contains("{settings}")`), never a hardcoded task list — Part C owns
    /// the wording, and a task-name list here would silently stop matching the day a frame
    /// changes. SPEC-Q232 (`catflow-mlx/SPEC_QUESTIONS.md`): the catalog's own Part B table
    /// disagrees with Part C for `Verify` specifically (says it takes "support rules"; its
    /// frame reads none) — this function is the one place that mismatch would actually bite,
    /// since it trusts the frame, not the table.
    private func strandedInstructionWarning(_ row: Row) -> String? {
        guard let task = row.task, let desc = TaskCatalog.get(task), desc.refKind == .frame,
              let instruction = quotedInstruction(row.settings), !instruction.isEmpty,
              let frameText = try? FrameRenderer.loadFrame(named: FramePreview.frameFileName(refName: desc.refName)),
              !frameText.contains("{settings}")
        else { return nil }
        return Self.strandedInstructionMessage(task: task)
    }

    /// The pure decision behind `strandedInstructionWarning` — `nonisolated static` so it's
    /// unit-testable without a View, same reasoning as `strandedPromptMessage`. §7 copy,
    /// verbatim; `Answer` and `Translate` get the more specific sentences the copy table names,
    /// everything else (`Revise`, `Verify`, `Think`) the generic one.
    nonisolated static func strandedInstructionMessage(task: String) -> String {
        switch task {
        case "Answer":
            return "Answer takes no instruction — its question arrives with the input, so the text in quotes never reaches the model."
        case "Translate":
            return "Translate reads to= for the target language — the text in quotes isn't used."
        default:
            return "\(task) doesn't use the text in quotes — its frame never reads it, so the model never sees it."
        }
    }

    private func isDecider(_ row: Row) -> Bool {
        guard let task = row.task else { return false }
        return TaskCatalog.deciderTasks[task] != nil
    }

    /// The quoted instruction in a settings string — the first quoted span's unquoted text,
    /// the same token `setInstruction` writes (FIX-6).
    private func quotedInstruction(_ settings: String?) -> String? {
        guard let token = FlowSettingsEditor.firstQuotedToken(in: settings ?? "") else { return nil }
        return FlowSettings.unquote(token.token)
    }
}
