import CoreGraphics
import Foundation
import MLX
import MLXLMCommon
import MLXNN

nonisolated enum GraniteDoclingError: LocalizedError, Equatable {
    case notInstalled
    case unreadable
    case tooLong

    var errorDescription: String? {
        switch self {
        case .notInstalled: "This model's files are missing. Uninstall the model and install it again."
        case .unreadable: "This picture couldn't be read."
        case .tooLong: "This page has more text than the model can read in one go. Crop it into parts and read them one by one."
        }
    }
}

/// A page in, IBM's DocLang markup out. `DocLangMarkdown` turns that into Markdown.
nonisolated enum GraniteDoclingEngine {
    struct Reading: Sendable { let markup: String; let usedFine: Bool; let tokens: Int; let reachedLimit: Bool }

    /// Tiles encoded at a time, so a large page doesn't need all of them in memory at once.
    static let batch = 8
    static let prefillStep = 1_024

    static func load(_ directory: URL) throws -> GraniteDoclingModel {
        let file = directory.appendingPathComponent("model.safetensors")
        guard FileManager.default.fileExists(atPath: file.path) else { throw GraniteDoclingError.notInstalled }
        let model = GraniteDoclingModel()
        try model.update(parameters: ModuleParameters.unflattened(try loadArrays(url: file)), verify: .all)
        return model
    }

    /// `fine` nil lets the model decide how closely to look.
    @concurrent
    static func read(_ page: CGImage, modelDirectory: URL, maxTokens: Int, fine: Bool? = nil,
                     progress: @Sendable (Double) -> Void = { _ in }) async throws -> Reading {
        // The token started ahead is still being computed when the reading ends or is stopped, and holds the model until it's done.
        defer { Stream.gpu.synchronize(); Memory.clearCache() }
        let model = try load(modelDirectory)
        let tokenizer = try await HFTokenizerLoader().load(from: modelDirectory)
        let (ids, usedFine) = try await generate(page, model: model, maxTokens: maxTokens, fine: fine, progress: progress)
        let ended = ids.last == GraniteDoclingPage.end || ids.last == GraniteDoclingPage.documentEnd
        return Reading(markup: tokenizer.decode(tokenIds: ids.filter { $0 != GraniteDoclingPage.end }, skipSpecialTokens: false),
                       usedFine: usedFine, tokens: ids.count, reachedLimit: !ended)
    }

    private static func generate(_ page: CGImage, model: GraniteDoclingModel, maxTokens: Int, fine: Bool?,
                                 progress: @Sendable (Double) -> Void) async throws -> ([Int], Bool) {
        let grid = GraniteDoclingPage.grid(width: page.width, height: page.height)
        let tiles = try GraniteDoclingPage.tiles(page, grid: grid)
        var features: [MLXArray] = [], taps: [[MLXArray]] = []
        for start in stride(from: 0, to: grid.tiles, by: batch) {
            let part = model.vision.encode(tiles[start ..< min(start + batch, grid.tiles)])
            try MLXErrorGuard.evaluate([part.features] + part.taps)
            features.append(part.features)
            taps.append(part.taps)
            Memory.clearCache()                                                              // a detailed page kept 5 GB of freed buffers otherwise
            try Task.checkCancellation()
        }
        let all = concatenated(features)
        let useFine = try fine ?? (MLXErrorGuard.item(model.router(all), as: Float.self) >= GraniteDoclingShape.routeThreshold)
        let joined = GraniteDoclingShape.taps.indices.map { tap in concatenated(taps.map { $0[tap] }) }
        let (tokens, deep) = model.vision.connector(all, taps: joined, fine: useFine)
        try MLXErrorGuard.evaluate(tokens, deep)
        features = []; taps = []
        Memory.clearCache()
        progress(0.1)

        let prompt = GraniteDoclingPage.prompt(grid, perTile: useFine ? 256 : 64)
        // Where each position's picture token is; text takes the row of zeros at the end.
        var seen = 0
        let rows = prompt.map { id in
            guard id == GraniteDoclingPage.image else { return Int32(tokens.dim(0)) }
            defer { seen += 1 }
            return Int32(seen)
        }
        let text = model.language.model
        let isPicture = MLXArray(prompt.map { $0 == GraniteDoclingPage.image })[0..., .newAxis]
        let picked = concatenated([tokens, MLXArray.zeros([1, GraniteDoclingShape.text], dtype: tokens.dtype)])[MLXArray(rows)]
        let words = text.embed(MLXArray(prompt.map(Int32.init)))
        let embeddings = MLX.where(isPicture, picked.asType(words.dtype), words)[.newAxis]
        let deepAll = concatenated([deep, MLXArray.zeros([1, 3, GraniteDoclingShape.text], dtype: deep.dtype)])[MLXArray(rows)][.newAxis]

        let cache: [any KVCache] = text.layers.map { _ in KVCacheSimple() }
        var hidden = embeddings
        for start in stride(from: 0, to: prompt.count, by: prefillStep) {
            let end = min(start + prefillStep, prompt.count)
            hidden = text(embeddings[0..., start ..< end], deep: deepAll[0..., start ..< end], cache: cache)
            try MLXErrorGuard.evaluate([hidden] + cache.flatMap { $0.state })
            Memory.clearCache()
            try Task.checkCancellation()
        }
        var next = text.next(after: hidden)
        asyncEval(next)
        var ids: [Int] = []
        while ids.count < maxTokens {
            // The one after is started before this one is read, so the graphics processor never waits.
            let following = text.next(after: text(text.embed(next[.newAxis]), cache: cache))
            asyncEval(following)
            let id = Int(try MLXErrorGuard.item(next, as: Int32.self))
            ids.append(id)
            if id == GraniteDoclingPage.end || id == GraniteDoclingPage.documentEnd { break }
            try Task.checkCancellation()
            if ids.count.isMultiple(of: 256) { Memory.clearCache(); progress(0.1 + 0.9 * Double(ids.count) / Double(maxTokens)) }
            next = following
        }
        return (ids, useFine)
    }
}
