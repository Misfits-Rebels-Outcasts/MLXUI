import SwiftUI

/// The What's New page: the newest edition, with earlier ones in the Previous releases menu.
struct WhatsNewView: View {
    @Environment(AppState.self) private var appState
    @AppStorage(WhatsNew.viewedKey) private var lastViewed = ""
    /// nil follows the newest edition.
    @State private var selectedID: String?

    private let editions = WhatsNew.editions

    private var edition: WhatsNewEdition? {
        editions.first { $0.id == selectedID } ?? editions.first
    }

    var body: some View {
        Group {
            if let edition {
                ScrollView {
                    VStack(alignment: .leading, spacing: 24) {
                        header(edition)
                        if let lead = edition.highlights.first {
                            WhatsNewCard(highlight: lead, isLead: true)
                        }
                        if edition.highlights.count > 1 {
                            Divider()
                            LazyVGrid(columns: [GridItem(.adaptive(minimum: 280), spacing: 24, alignment: .top)],
                                      alignment: .leading, spacing: 28) {
                                ForEach(edition.highlights.dropFirst(), id: \.self) { highlight in
                                    WhatsNewCard(highlight: highlight, isLead: false)
                                }
                            }
                        }
                    }
                    .frame(maxWidth: 760, alignment: .leading)
                    .padding(32)
                    .frame(maxWidth: .infinity)
                }
                .id(edition.id)   // a different edition starts at its top
            } else {
                ContentUnavailableView("No Release Notes", systemImage: "sparkles")
            }
        }
        .navigationTitle("What's New")
        .onAppear {
            if let newest = editions.first { lastViewed = newest.id }
        }
    }

    private func header(_ edition: WhatsNewEdition) -> some View {
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading, spacing: 4) {
                Text("What's New")
                    .font(.largeTitle.weight(.bold))
                    .accessibilityAddTraits(.isHeader)
                Text(edition.subtitle)
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
            Spacer(minLength: 16)
            if edition.id != editions.first?.id {
                Button("Latest Release") { selectedID = nil }
            }
            if editions.count > 1 {
                Menu("Previous Releases") {
                    ForEach(editions.dropFirst()) { earlier in
                        Button(earlier.subtitle) { selectedID = earlier.id }
                    }
                }
                .fixedSize()
            }
        }
    }
}

private struct WhatsNewCard: View {
    let highlight: WhatsNewHighlight
    let isLead: Bool

    @Environment(AppState.self) private var appState

    var body: some View {
        let destination = appState.whatsNewDestination(for: highlight)
        VStack(alignment: .leading, spacing: 8) {
            preview
                .frame(maxWidth: .infinity)
                .frame(height: isLead ? 240 : 140)
                .background(.quaternary.opacity(0.5))
                .clipShape(RoundedRectangle(cornerRadius: 12))
            Text("\(Text(kindLabel).fontWeight(.semibold)) · \(destination?.name ?? highlight.name)")
                .font(.callout)
                .foregroundStyle(.secondary)
                .padding(.top, 4)
            Text(highlight.title)
                .font(isLead ? .title.weight(.bold) : .title3.weight(.semibold))
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityAddTraits(.isHeader)
            Text(highlight.text)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
            if let destination {
                action(destination)
                    .accessibilityLabel("\(destination.actionTitle), \(highlight.title)")
                    .padding(.top, 4)
            } else {
                Text("No longer available")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .padding(.top, 4)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder
    private func action(_ destination: WhatsNewDestination) -> some View {
        let button = Button(destination.actionTitle) { appState.open(destination) }
        if isLead { button.buttonStyle(.borderedProminent) } else { button }
    }

    private var kindLabel: String {
        switch highlight.kind {
        case .model: "Model"
        case .workflow, .aiWorkflows: "Workflow"
        case .home: "Home"
        }
    }

    @ViewBuilder
    private var preview: some View {
        if let images = highlight.images, !images.isEmpty {
            HStack(spacing: 0) {
                ForEach(images, id: \.self) { picture($0) }
            }
        } else if let example = highlight.example {
            Text(example)
                .font(.system(isLead ? .title3 : .callout, design: .monospaced))
                .lineSpacing(4)
                .minimumScaleFactor(0.7)
                .padding(16)
                .frame(maxHeight: .infinity)
        }
    }

    private func picture(_ picture: WhatsNewHighlight.Picture) -> some View {
        // The clear base sets the size, so a tall picture is cropped instead of stretching the card.
        Color.clear
            .overlay {
                if let root = RuntimeResources.resourceURL,
                   let url = RuntimeResources.file(named: picture.file, in: root),
                   let image = NSImage(contentsOf: url) {
                    Image(nsImage: image)
                        .resizable()
                        .scaledToFill()
                }
            }
            .clipped()
            .overlay(alignment: .bottomLeading) {
                if let caption = picture.caption {
                    Text(caption)
                        .font(.caption)
                        .foregroundStyle(.white)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(.black.opacity(0.75), in: RoundedRectangle(cornerRadius: 6))
                        .padding(10)
                }
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(picture.alt)
            .accessibilityAddTraits(.isImage)
    }
}
