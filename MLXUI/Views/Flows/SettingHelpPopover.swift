import SwiftUI

/// SH-1 — the popovers behind the Step tab's "?" buttons (owner ruling SH-Q1, Boo, 2026-11-29: "the help opens in a
/// popover from a questionmark.circle after the setting name, not a hover tooltip"). Content comes from
/// `SettingHelpCatalog`; where it is read in the code is never shown.
enum SettingHelpText {
    static let noSettingsMessage = "This row has no settings to add."

    /// Help prose carries inline markdown. Example values never go through here.
    static func markdown(_ source: String) -> AttributedString {
        (try? AttributedString(markdown: source,
                               options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)))
            ?? AttributedString(source)
    }
}

/// One field's help. `onUse` is nil on a read-only pane, which draws no *Use* button and says why instead (owner ruling
/// SH-Q11, Boo, 2026-11-30).
struct SettingHelpPopover: View {
    let help: SettingHelp
    let onUse: ((String) -> Void)?

    var body: some View {
        SettingHelpScroll {
            Text(verbatim: help.key)
                .font(.headline.monospaced())
            SettingHelpDetail(help: help, showsSummary: true, onUse: onUse)
        }
    }
}

/// A field whose key has no help: one sentence.
struct SettingHelpMessagePopover: View {
    let message: String

    var body: some View {
        SettingHelpScroll {
            SettingHelpLine(message)
        }
    }
}

/// The *Settings* header's help (owner ruling SH-Q4): every key the row can take, added or not.
struct SettingsHelpListPopover: View {
    struct Entry: Identifiable {
        let key: String
        let help: SettingHelp
        var id: String { key }
    }

    let rowNote: String?
    let entries: [Entry]
    /// Shown when there is no entry.
    let emptyMessage: String
    let onUse: ((_ key: String, _ example: String) -> Void)?
    /// FX-7: the keys whose details are open; every entry starts collapsed. The chevron and the word "Details" both flip it.
    @State private var expanded: Set<String> = []

    private func isExpanded(_ key: String) -> Binding<Bool> {
        Binding(get: { expanded.contains(key) },
                set: { if $0 { expanded.insert(key) } else { expanded.remove(key) } })
    }

    var body: some View {
        SettingHelpScroll {
            if let rowNote {
                SettingHelpLine(rowNote)
            }
            if entries.isEmpty {
                SettingHelpLine(emptyMessage)
            }
            ForEach(entries) { entry in
                Divider()
                VStack(alignment: .leading, spacing: 4) {
                    Text(verbatim: entry.key)
                        .font(.caption.monospaced().weight(.semibold))
                        .textSelection(.enabled)
                    SettingHelpLine(entry.help.summary)
                    DisclosureGroup(isExpanded: isExpanded(entry.key)) {
                        SettingHelpDetail(help: entry.help, showsSummary: false,
                                          onUse: onUse.map { use in { use(entry.key, $0) } })
                            .padding(.top, 4)
                    } label: {
                        Text("Details")
                            .font(.caption)
                            .accessibilityLabel("Details for \(entry.key)")
                            .contentShape(Rectangle())
                            .onTapGesture { isExpanded(entry.key).wrappedValue.toggle() }
                    }
                }
            }
        }
    }
}

private struct SettingHelpDetail: View {
    let help: SettingHelp
    let showsSummary: Bool
    let onUse: ((String) -> Void)?

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if showsSummary {
                SettingHelpLine(help.summary)
            }
            section("How this row uses it") { SettingHelpLine(help.howTheRowUsesIt) }
            section("Format") { SettingHelpLine(help.format) }
            section("Default") { SettingHelpLine(help.defaultValue.text) }
            section("Examples") {
                ForEach(help.examples, id: \.self) { example in
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(verbatim: example)
                            .font(.caption.monospaced())
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        if let onUse {
                            Button("Use") { onUse(example) }
                                .controlSize(.small)
                                .accessibilityLabel("Use \(example) for \(help.key)")
                        }
                    }
                }
                if onUse == nil {
                    SettingHelpLine(SettingHelpCatalog.readOnlyLine)
                        .foregroundStyle(.secondary)
                }
            }
            if !help.knownIssues.isEmpty {
                section("Known issues") {
                    ForEach(help.knownIssues, id: \.self) { SettingHelpLine($0) }
                }
            }
        }
    }

    private func section<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
            content()
        }
    }
}

/// One wrapping, selectable line of help prose.
private struct SettingHelpLine: View {
    let source: String

    init(_ source: String) { self.source = source }

    var body: some View {
        Text(SettingHelpText.markdown(source))
            .font(.caption)
            .textSelection(.enabled)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// The popovers' frame: a fixed width, as tall as its content up to a limit, scrolling beyond it.
private struct SettingHelpScroll<Content: View>: View {
    @ViewBuilder let content: Content
    @State private var contentHeight: CGFloat = 0

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                content
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .onGeometryChange(for: CGFloat.self, of: { $0.size.height }) { contentHeight = $0 }
        }
        .frame(width: 320, height: min(max(contentHeight, 40), 420))
    }
}
