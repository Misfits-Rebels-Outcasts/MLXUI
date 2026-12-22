import Foundation
import SwiftUI

/// The bundled What's New editions (`Resources/WhatsNew/whats-new.json`), newest first. A release with nothing to
/// feature adds no edition, so the newest one and its read state stay as they were (`Design/whats-new.md`).
nonisolated struct WhatsNewEdition: Codable, Identifiable, Hashable, Sendable {
    /// Stable: the read state stores it. Never reuse or rename one that shipped.
    let id: String
    let version: String
    /// Display text, e.g. "December 2026".
    let date: String?
    let highlights: [WhatsNewHighlight]

    var subtitle: String {
        ["Version \(version)", date].compactMap(\.self).joined(separator: " · ")
    }
}

nonisolated struct WhatsNewHighlight: Codable, Hashable, Sendable {
    enum Kind: String, Codable, Sendable {
        case model, workflow, aiWorkflows, home
    }

    struct Picture: Codable, Hashable, Sendable {
        let file: String
        let caption: String?
        /// What VoiceOver reads.
        let alt: String
    }

    let kind: Kind
    /// The catalog model id or gallery flow id; nil for the other kinds.
    let target: String?
    /// Shown when the target can't supply its own name.
    let name: String
    let title: String
    let text: String
    let images: [Picture]?
    /// A short text sample, shown when there are no images.
    let example: String?
}

nonisolated enum WhatsNew {
    static let viewedKey = "whatsNewLastViewedEdition"

    static let editions: [WhatsNewEdition] = {
        guard let url = RuntimeResources.url(forResource: "whats-new", withExtension: "json"),
              let data = try? Data(contentsOf: url) else { return [] }
        return (try? decode(data)) ?? []
    }()

    static func decode(_ data: Data) throws -> [WhatsNewEdition] {
        try JSONDecoder().decode(Root.self, from: data).editions
    }

    /// True until the newest edition has been opened, on a fresh install too. Skipping several releases still gives one dot.
    static func isUnread(lastViewed: String, editions: [WhatsNewEdition] = editions) -> Bool {
        guard let newest = editions.first else { return false }
        return newest.id != lastViewed
    }

    private struct Root: Codable { let editions: [WhatsNewEdition] }
}

extension EnvironmentValues {
    /// Set only by `MLXUIAppScene`. Hosts embed `MLXUIRootView` directly, so MLXUI's release news never shows in them.
    @Entry var offersWhatsNew = false
}
