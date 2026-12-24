import SwiftUI

struct SidebarView: View {
    @Environment(AppState.self) private var appState
    @Environment(\.offersWhatsNew) private var offersWhatsNew
    @AppStorage(WhatsNew.viewedKey) private var lastViewedEdition = ""

    var body: some View {
        List(selection: Binding<SidebarItem?>(
            // HC-FIX-1 ruling M: no row is highlighted while a page is pushed over Home, so clicking Home is a real
            // selection change and the setter fires.
            get: { SidebarHighlight.highlighted(selected: appState.selectedSection, routeIsEmpty: appState.route.isEmpty) },
            set: { new in
                // List may write nil back when a row is deselected (the unhighlight above); that is not a navigation.
                guard let new else { return }
                switch new {
                case .home: appState.goHome()
                case .whatsNew: appState.openWhatsNew()
                default: appState.selectedSection = new
                }
                appState.resetFilters()
                if new.isHome, ChatGate.isAvailable {
                    appState.chat.refreshPageModel(installedChatModels: appState.installedChatModels)
                }
            }
        )) {
            Section {
                ForEach(SidebarItem.primaryItems(chatAvailable: ChatGate.isAvailable), id: \.self) { _ in
                    Label("Home", systemImage: "house.fill")
                        .tag(SidebarItem.home)
                }
                if offersWhatsNew {
                    whatsNewRow
                        .tag(SidebarItem.whatsNew)
                }
            }

            if appState.browserData != nil {
                Section("Browse") {
                    ForEach(appState.visibleSections) { section in
                        Label(section.name, systemImage: section.sfSymbol)
                            .tag(SidebarItem.browse(section.id))
                    }
                }
            }

            if !AppState.hideFlows, !AppState.hideAutomate, !appState.galleryEntries.isEmpty {
                Section("Automate") {
                    Label("Overview", systemImage: "info.circle")
                        .tag(SidebarItem.overview)
                    Label("AI Workflows", systemImage: "flowchart")
                        .tag(SidebarItem.aiWorkflows)
                }
            }

            // SC-4b: only while serving is enabled (the option on); `surfacesVisible` is the observed `isEnabled`.
            if appState.localServer.surfacesVisible {
                Section("Serve") {
                    Label("Local Server", systemImage: "server.rack")
                        .tag(SidebarItem.server)
                }
            }

            Section("Installed") {
                if appState.installedModelIDs.isEmpty {
                    Label("None installed", systemImage: "tray")
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(Array(appState.installedModelIDs).sorted(), id: \.self) { id in
                        Button {
                            // WA-5: a sidebar pick is a lateral jump, not a push deeper into
                            // whatever was on the stack — replace it, matching the old
                            // single-optional behavior of always showing this one frame.
                            if let model = installedModel(for: id) {
                                appState.route = [.model(model)]
                            }
                        } label: {
                            Label(displayName(for: id),
                                  systemImage: "checkmark.circle.fill")
                                .foregroundStyle(.green)
                        }
                        .buttonStyle(.plain)
                        .help(appState.importedModels[id]?.originalPath.map { "Imported from \($0)" } ?? "")
                        .contextMenu {
                            Button {
                                if let model = installedModel(for: id) {
                                    appState.uninstallModel(model)
                                } else {
                                    appState.uninstallImportedModel(id)
                                }
                            } label: {
                                Label("Uninstall", systemImage: "trash")
                            }
                        }
                    }
                }
            }
        }
        .onChange(of: appState.localServer.surfacesVisible) { _, visible in
            appState.selectedSection = LocalServerPolicy.resolvedSidebarItem(appState.selectedSection, serving: visible)
        }
        .listStyle(.sidebar)
        .frame(minWidth: 200)
        .toolbar(removing: .sidebarToggle)
    }

    private var whatsNewRow: some View {
        let isUnread = WhatsNew.isUnread(lastViewed: lastViewedEdition)
        return HStack {
            Label("What's New", systemImage: "sparkles")
            Spacer(minLength: 4)
            if isUnread {
                Circle()
                    .fill(.tint)
                    .frame(width: 7, height: 7)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(isUnread ? "What's New, unread" : "What's New")
    }

    private func installedModel(for modelId: String) -> ModelEntry? {
        appState.browserData?.domains
            .flatMap { $0.allModels }
            .first(where: { $0.id == modelId })
    }

    private func displayName(for modelId: String) -> String {
        installedModel(for: modelId)?.displayName
            ?? appState.importedModels[modelId]?.displayName
            ?? modelId.replacingOccurrences(of: "mlx-community--", with: "")
    }
}
