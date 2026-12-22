import Foundation

/// Where a What's New card leads. Opening one never starts a download or a run.
enum WhatsNewDestination: Equatable {
    case model(ModelEntry)
    case workflow(GalleryFlowMetadata)
    case aiWorkflows(name: String)
    case home(name: String)

    var name: String {
        switch self {
        case .model(let model): model.displayName
        case .workflow(let flow): flow.title
        case .aiWorkflows(let name), .home(let name): name
        }
    }

    var actionTitle: String {
        switch self {
        case .model: "View Model"
        case .workflow: "Open Workflow"
        case .aiWorkflows: "Open AI Workflows"
        case .home: "Open Home"
        }
    }
}

extension AppState {
    /// nil when this build no longer offers the target; the card then says so.
    func whatsNewDestination(for highlight: WhatsNewHighlight) -> WhatsNewDestination? {
        switch highlight.kind {
        case .model:
            return browserData?.domains.flatMap { $0.allModels }
                .first { $0.id == highlight.target }
                .map { .model($0) }
        case .workflow:
            return galleryEntries
                .first { $0.flowID == highlight.target && ($0.isBasic || !Self.hideAdvanceGallery) }
                .map { .workflow($0) }
        case .aiWorkflows:
            return Self.hideFlows || Self.hideAutomate || galleryEntries.isEmpty ? nil : .aiWorkflows(name: highlight.name)
        case .home:
            return .home(name: highlight.name)
        }
    }

    /// Pushes models and workflows over the What's New page, so Back returns to the same edition and scroll position.
    func open(_ destination: WhatsNewDestination) {
        switch destination {
        case .model(let model): route.append(.model(model))
        case .workflow(let flow): route.append(.flow(FlowSelection(flowID: flow.flowID)))
        case .aiWorkflows: selectedSection = .aiWorkflows
        case .home: goHome()
        }
    }

    /// Help → What's New and the sidebar entry. Drops pushed pages, but an open flow editor stays (`HomeRoutePolicy`).
    func openWhatsNew() {
        selectedSection = .whatsNew
        route = HomeRoutePolicy.remaining(route)
    }
}
