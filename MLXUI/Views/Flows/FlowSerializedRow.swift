import SwiftUI

/// One row of the flow list (CFM-R6-2 + R7-5): the status dot leftmost, then the row's
/// canonical serialized line(s) in a monospaced font, laid out by `FlowRowTextLayout` (a long
/// line scrolls sideways while the page never does). Selection uses a
/// `.simultaneousGesture` tap; a block row gets a disclosure chevron to expand/collapse its
/// (indented) children.
///
/// The row text is deliberately **not** `.textSelection(.enabled)` — that turns regions into
/// an I-beam insertion point that captures clicks (and an I-beam on a non-editable line is
/// wrong); the inspector pane shows the selected row's output as selectable text instead.
struct FlowSerializedRow: View {
    /// The row's serialized lines (from `CatSerializer.serializeLines`'s line ranges).
    let lines: [String]
    let status: FlowStatus
    /// Called when the row is clicked — selects it for the inspector.
    var onSelect: () -> Void
    /// R7-2: a `<parallel>` block runs its chains sequentially (semantic, not concurrent) —
    /// say so on hover rather than letting the word imply speed.
    var isSemanticParallel: Bool = false
    /// R7-5: a block row shows a disclosure chevron to expand/collapse its children.
    var isCollapsible: Bool = false
    var isCollapsed: Bool = false
    var onToggleCollapse: () -> Void = {}
    /// CFM-R11-2 visibility: this row's ✓ came from the flow's output cache this run, not a
    /// fresh computation — show it so a run's cache hits are obvious.
    var cached: Bool = false
    /// KR-1: the row's `accepts → gives`, drawn as the kind rail. `nil` (the setting is off, or
    /// the row can't be typed) draws nothing at all.
    var signature: (accepts: Shape, gives: Shape)? = nil
    /// KR-2: the input sources, the mismatch sentence, the hover highlight and the two actions.
    /// Hover and click here only highlight and select; this row never edits a ref.
    var inputs: [FlowEditorModel.RailInput] = []
    var mismatch: String?
    var outputHighlighted = false
    var onHoverSource: (UUID?) -> Void = { _ in }
    var onSelectSource: (UUID) -> Void = { _ in }
    /// KR-3: the row's result preview (set only when the setting is on and the row succeeded).
    var preview: RailPreview?
    var thumbnail: CGImage?
    var onSelectOutput: () -> Void = {}

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            if isCollapsible {
                Button(action: onToggleCollapse) {
                    Image(systemName: isCollapsed ? "chevron.right" : "chevron.down")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.secondary)
                        .frame(width: 12)
                }
                .buttonStyle(.plain)
                .padding(.top, 5)
            }
            FlowStatusDot(status: status)
                .padding(.top, 4)
            FlowRowTextLayout(text: lines.joined(separator: "\n"), onSelect: onSelect) {
                if let signature {
                    KindRail(accepts: signature.accepts, gives: signature.gives, inputs: inputs,
                             mismatch: mismatch, outputHighlighted: outputHighlighted,
                             onHoverSource: onHoverSource, onSelectSource: onSelectSource,
                             preview: preview, thumbnail: thumbnail, onSelectOutput: onSelectOutput)
                }
                if cached {
                    Text("cached")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(.quaternary.opacity(0.5), in: Capsule())
                        .padding(.top, 3)
                        .help("This row's output was already computed — it was replayed from the flow cache, not recomputed.")
                }
            }
        }
        semanticParallelNote()
        .padding(.vertical, 4)
        .contentShape(Rectangle())
        .simultaneousGesture(TapGesture().onEnded { onSelect() })
        .help(isSemanticParallel ? "Runs its chains one at a time — semantic parallel, not concurrent." : "")
    }

    /// CFM-R12-10: a `<parallel>` block says plainly what it does — one chain at a time —
    /// so nobody infers speed from the word "parallel".
    @ViewBuilder
    private func semanticParallelNote() -> some View {
        if isSemanticParallel {
            Text("semantic parallel — runs one chain at a time, not faster")
                .font(.caption2)
                .foregroundStyle(.secondary)
                .padding(.leading, 28)
                .padding(.bottom, 2)
        }
    }
}

/// A row's text with its trailing badges (kind rail, result preview, "cached"): side by side when both fit, otherwise the badges go
/// on their own line under the text. Side by side only, a long line lost its end as soon as a run added the result preview.
/// The text still scrolls sideways when it is wider than the whole row. Shared by the flow list and the editor.
struct FlowRowTextLayout<Trailing: View>: View {
    let text: String
    let onSelect: () -> Void
    @ViewBuilder var trailing: Trailing

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(alignment: .top, spacing: 8) {
                rowText
                trailing
            }
            VStack(alignment: .trailing, spacing: 2) {
                ScrollView(.horizontal, showsIndicators: false) { rowText }
                    .frame(maxWidth: .infinity, alignment: .leading)
                HStack(alignment: .top, spacing: 8) { trailing }
            }
        }
    }

    private var rowText: some View {
        Text(text)
            .font(.system(.body, design: .monospaced))
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(Rectangle())
            .simultaneousGesture(TapGesture().onEnded { onSelect() })
    }
}
