import Foundation

/// SC-6/SC-7. Gates F, G and H are ruled (Boo, 2026-12-24: "Yes to close the holes", to the question whether to close
/// what the block misses, lower the memory limit to about 12.3 GB on an 18 GB Mac, and leave the menu-bar item, LAN
/// and login item for S6).
///
/// **Dedicated server mode** is for a Mac whose job is serving. While on (and the Local Server enabled):
/// the budget is raised (`MemoryBudget.dedicatedCapacity`), every reachable served model is preloaded and kept
/// ready, and nothing else on the Mac may load a model (`RunAdmission`). The setting is the only thing this stream
/// persists (backlog rule 8); it is **off by default**.
///
/// Like `LocalServerOption`, the store is read directly so a reader on any actor sees the same answer, with no
/// controller to hand. Tests swap in an isolated suite.
nonisolated enum DedicatedMode {
    nonisolated(unsafe) static var store: UserDefaults = .standard
    static let key = "localServerDedicatedMode"

    /// The stored switch alone — what the toggle shows. Use `isActive` to ask whether the mode is in force.
    static func isOn(in defaults: UserDefaults? = nil) -> Bool {
        (defaults ?? store).bool(forKey: key)
    }

    static func set(_ on: Bool, in defaults: UserDefaults? = nil) {
        (defaults ?? store).set(on, forKey: key)
    }

    /// In force: the switch is on **and** serving is enabled (rule 7 — with the gate closed the app behaves as if
    /// serving didn't exist, so nothing is blocked and no budget is raised).
    static var isActive: Bool { LocalServerGate.isEnabled && isOn() }
}

/// SC-7 (gate F): the one question every model-loading surface asks first. A refusal carries gate F's sentence.
/// Browse, install and delete never ask. The server's own loads never ask (they are not a "surface").
///
/// A Run window whose run goes through the sheet's `LeasingStage` is asked there. One that calls its engine itself must
/// call `check` first; `RunAdmissionCoverageTests` fails for a new one that does neither.
nonisolated enum RunAdmission {
    /// Where a load comes from — for the tests; the sentence is the same everywhere.
    enum Surface: String, Sendable {
        case chat, runWindow, flowRow, chatTool
    }

    nonisolated struct Refusal: Error, LocalizedError, Equatable, Sendable {
        let surface: Surface
        var sentence: String { RunAdmission.sentence }
        var errorDescription: String? { sentence }
    }

    static let sentence = "This Mac is in Dedicated server mode. Turn it off on the Local Server screen to run models here."

    /// `nil` = go ahead.
    static func canLoadModel(surface: Surface) -> Refusal? {
        DedicatedMode.isActive ? Refusal(surface: surface) : nil
    }

    /// The same question for a throwing run: throws the refusal, so the view's error line shows the sentence.
    static func check(_ surface: Surface) throws {
        if let refusal = canLoadModel(surface: surface) { throw refusal }
    }
}
