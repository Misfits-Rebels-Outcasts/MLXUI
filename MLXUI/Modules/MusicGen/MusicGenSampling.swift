//
//  MusicGenSampling.swift
//  MLXUI — parameter audit, PA-3b (`RSI/DelegatePABacklog.md`).
//
//  MusicGen's sampling defaults in one place (the engine's default arguments read them, so the Run UI's "default"
//  labels cannot drift from what runs), the Run UI's ranges, and the opt-in settings it hands the stage.
//

import Foundation

nonisolated enum MusicGenDefaults {
    static let topK = 250
    static let temperature: Float = 1.0
    static let guidanceScale: Float = 3.0

    static let temperatureRange: ClosedRange<Float> = 0.1...2
    static let topKRange: ClosedRange<Int> = 1...2000
    /// 1 = no guidance (`guided = uncond + (cond - uncond) * scale`).
    static let guidanceRange: ClosedRange<Float> = 1...10
}

/// What the Run UI hands `MusicGenStage`; every nil field keeps the engine default.
nonisolated struct MusicGenSampling: Equatable, Sendable, Codable {
    var temperature: Float?
    var topK: Int?
    var guidanceScale: Float?

    init(temperature: Float? = nil, topK: Int? = nil, guidanceScale: Float? = nil) {
        self.temperature = temperature
        self.topK = topK
        self.guidanceScale = guidanceScale
    }

    static let none = MusicGenSampling()

    /// The values the engine runs with: the set fields, else the defaults; always inside the ranges.
    var resolved: (topK: Int, temperature: Float, guidanceScale: Float) {
        (min(max(topK ?? MusicGenDefaults.topK, MusicGenDefaults.topKRange.lowerBound), MusicGenDefaults.topKRange.upperBound),
         min(max(temperature ?? MusicGenDefaults.temperature, MusicGenDefaults.temperatureRange.lowerBound),
             MusicGenDefaults.temperatureRange.upperBound),
         min(max(guidanceScale ?? MusicGenDefaults.guidanceScale, MusicGenDefaults.guidanceRange.lowerBound),
             MusicGenDefaults.guidanceRange.upperBound))
    }
}

/// Per-model persistence under `generation.music.<id>`.
nonisolated struct MusicGenSamplingStore: @unchecked Sendable {
    private let defaults: UserDefaults
    init(defaults: UserDefaults = .standard) { self.defaults = defaults }

    static func key(for modelID: String) -> String { "generation.music.\(modelID)" }

    func load(modelID: String) -> MusicGenSampling {
        guard let data = defaults.data(forKey: Self.key(for: modelID)),
              let s = try? JSONDecoder().decode(MusicGenSampling.self, from: data) else { return .none }
        return s
    }

    func save(_ s: MusicGenSampling, modelID: String) {
        if s == .none { reset(modelID: modelID); return }
        guard let data = try? JSONEncoder().encode(s) else { return }
        defaults.set(data, forKey: Self.key(for: modelID))
    }

    func reset(modelID: String) { defaults.removeObject(forKey: Self.key(for: modelID)) }
}
