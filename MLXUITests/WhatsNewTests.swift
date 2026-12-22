import Foundation
import Testing
@testable import MLXUIKit

@MainActor
@Suite(.serialized)
struct WhatsNewTests {
    private func app() -> AppState {
        let app = AppState()
        app.loadBrowserData()
        return app
    }

    private func edition(_ id: String) -> WhatsNewEdition {
        WhatsNewEdition(id: id, version: id, date: nil, highlights: [])
    }

    @Test func theBundledFileDecodes() throws {
        let url = try #require(RuntimeResources.url(forResource: "whats-new", withExtension: "json"))
        let editions = try WhatsNew.decode(Data(contentsOf: url))
        #expect(!editions.isEmpty)
        #expect(Set(editions.map(\.id)).count == editions.count)
        #expect(editions.allSatisfy { !$0.highlights.isEmpty })
    }

    @Test func editionsAreNewestFirst() {
        let versions = WhatsNew.editions.map(\.version)
        #expect(versions == versions.sorted { $0.compare($1, options: .numeric) == .orderedDescending })
    }

    /// Only the newest edition: an older one may name something retired since, and its card then says so.
    @Test func everyCardInTheNewestEditionOpensSomething() throws {
        let app = app()
        for highlight in try #require(WhatsNew.editions.first).highlights {
            #expect(app.whatsNewDestination(for: highlight) != nil, "\(highlight.title)")
        }
    }

    @Test func everyCardHasAPreviewThatShips() throws {
        let root = try #require(RuntimeResources.resourceURL)
        for highlight in WhatsNew.editions.flatMap(\.highlights) {
            let images = highlight.images ?? []
            #expect(!images.isEmpty || highlight.example != nil, "\(highlight.title)")
            for image in images {
                #expect(RuntimeResources.file(named: image.file, in: root) != nil, "\(image.file)")
                #expect(!image.alt.isEmpty)
            }
        }
    }

    @Test func theDotShowsUntilTheNewestEditionIsViewed() {
        let editions = [edition("3"), edition("2"), edition("1")]
        #expect(WhatsNew.isUnread(lastViewed: "", editions: editions))
        #expect(WhatsNew.isUnread(lastViewed: "1", editions: editions))
        #expect(!WhatsNew.isUnread(lastViewed: "3", editions: editions))
        #expect(!WhatsNew.isUnread(lastViewed: "", editions: []))
    }

    @Test func aRetiredTargetHasNoDestination() {
        let gone = WhatsNewHighlight(kind: .model, target: "nobody--gone", name: "Gone", title: "", text: "",
                                     images: nil, example: "x")
        #expect(app().whatsNewDestination(for: gone) == nil)
    }

    @Test func aModelCardPushesOverThePageSoBackReturnsToIt() {
        let app = AppState()
        let model = makeEntry(id: "model-a", displayName: "Alpha")
        app.openWhatsNew()
        app.open(.model(model))
        #expect(app.selectedSection == .whatsNew)
        #expect(app.route == [.model(model)])
        #expect(SidebarHighlight.highlighted(selected: app.selectedSection, routeIsEmpty: false) == nil)
        app.openWhatsNew()
        #expect(app.route.isEmpty)
    }

    @Test func launchStaysOnHome() {
        #expect(AppState().selectedSection == .home)
    }
}
