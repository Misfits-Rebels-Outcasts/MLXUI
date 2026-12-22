import CoreGraphics
import Foundation
import ImageIO
import SwiftUI

public nonisolated struct RuntimeModel: Identifiable, Sendable {
    public let id: String
    public let name: String
    public let capability: String
    public let isInstalled: Bool
}

public nonisolated enum HostInput: @unchecked Sendable {
    case text(String)
    case image(CGImage)
    case audio(samples: [Float], sampleRate: Int)

    var media: Media {
        switch self {
        case .text(let value): .text(value)
        case .image(let image): .image(ImageMedia(cgImage: image))
        case .audio(let samples, let sampleRate): .audio(AudioBuffer(samples: samples, sampleRate: sampleRate))
        }
    }
}

public nonisolated enum HostOutput: @unchecked Sendable {
    case text(String)
    case image(CGImage)
    case audio(samples: [Float], sampleRate: Int)
    case embedding([[Float]])
    case splat(Data)
    /// A binary glTF (`.glb`) mesh with its textures embedded.
    case mesh(Data)

    init(_ media: Media) {
        switch media {
        case .text(let value): self = .text(value)
        case .image(let image): self = .image(image.cgImage)
        case .audio(let audio): self = .audio(samples: audio.samples, sampleRate: audio.sampleRate)
        case .embedding(let vectors): self = .embedding(vectors)
        case .splat(let data): self = .splat(data)
        case .mesh(let data): self = .mesh(data)
        }
    }
}

public nonisolated enum HostRuntimeError: LocalizedError {
    case invalidToolName
    case unknownModel(String)
    case needsInstallation(String)
    case invalidFlow(String)

    public var errorDescription: String? {
        switch self {
        case .invalidToolName: "Use unique tool names containing letters, digits, and underscores, starting with a letter or underscore."
        case .unknownModel(let id): "No runnable model has the catalog ID \(id)."
        case .needsInstallation(let name): "Install \(name) before running it."
        case .invalidFlow(let message): message
        }
    }
}

extension MLXUIRuntime {
    /// Returns the entire catalog, including models that are unavailable on this Mac.
    public func models() -> [RuntimeModel] {
        loadCatalogIfNeeded()
        let installed = appState.flowReadyModelIDs
        return catalog.map {
            RuntimeModel(id: $0.id, name: $0.displayName, capability: $0.runnerKind.rawValue,
                         isInstalled: installed.contains($0.id))
        }
    }

    public func run(_ modelID: String, input: HostInput) async throws -> HostOutput {
        try await run(modelID, input: input, config: .default)
    }

    /// Fills `template`, a JSON object naming the fields to extract, from a document's text or page image. Returns the
    /// filled-in JSON as `.text`. Only an extraction model (NuExtract3) takes a template; any other model throws.
    public func run(_ modelID: String, input: HostInput, template: String, instructions: String? = nil) async throws -> HostOutput {
        let model = try entry(for: modelID)
        guard model.runnerKind == .extract else { throw NuExtractError.notAnExtractionModel(model.displayName) }
        try NuExtractJSON.validateTemplate(template)
        return try await run(modelID, input: input,
                             config: StageConfig(extractionTemplate: template, extractionInstructions: instructions))
    }

    private func run(_ modelID: String, input: HostInput, config: StageConfig) async throws -> HostOutput {
        if let refusal = RunAdmission.canLoadModel(surface: .runWindow) { throw refusal }
        let model = try entry(for: modelID)
        guard appState.flowReadyModelIDs.contains(modelID) else {
            throw HostRuntimeError.needsInstallation(model.displayName)
        }
        let scope = FlowScope.plain("embedded-model")
        let executor = AppFlowExecutorFactory.make(scope: scope, appState: appState, servedLoadGate: false)
        let stage = try await executor.makeModelStage(model, config)
        return try await HostOutput(stage.run(input.media, progress: { _ in }))
    }

    /// Shows the existing install card and waits for the user to confirm the download.
    /// Use this inside a hierarchy that also displays `installCards`.
    public func requestInstallation(of modelID: String) async throws -> Bool {
        let model = try entry(for: modelID)
        if appState.flowReadyModelIDs.contains(modelID) { return true }
        let coordinator = appState.chat.runner.installCoordinator
        let need = ModelInstallNeed(toolName: model.displayName, modelDisplayName: model.displayName,
                                    modelID: model.id, downloadGB: model.downloadSizeGB, license: model.license)
        let installed = await coordinator.request(need, conversationID: nil)
        if installed { coordinator.toolResumed(need.toolName) }
        return installed
    }

    public var installCards: some View {
        RuntimeInstallCards(runtime: self)
    }

    private var catalog: [ModelEntry] {
        appState.browserData?.domains.flatMap { $0.allModels } ?? []
    }

    private func entry(for modelID: String) throws -> ModelEntry {
        loadCatalogIfNeeded()
        guard let model = catalog.first(where: { $0.id == modelID }),
              appState.registry.bestModule(for: model) != nil else {
            throw HostRuntimeError.unknownModel(modelID)
        }
        return model
    }
}

private struct RuntimeInstallCards: View {
    let runtime: MLXUIRuntime

    var body: some View {
        let app = runtime.appState
        let coordinator = app.chat.runner.installCoordinator
        ForEach(coordinator.cards.filter { $0.conversationID == nil }) { card in
            ModelInstallCardView(card: card, coordinator: coordinator,
                                 installState: app.installManager.modelStates[card.target.id] ?? .idle)
        }
        .environment(app)
    }
}
