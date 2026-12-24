import Foundation

// SC-4b — the Local Server screen's view model (gates A, E; F20 "Serve just serves"). A pure value built from
// `LocalServerController`: the view renders it and does nothing else, so every row, state line, memory figure and stat
// is testable without a window. Plain facts only — no ratings, badges or gating (R51/R56).

/// Bytes the budget and pool ledgers report right now (not estimates), before they are split for display.
nonisolated struct MemoryLedgerSample: Sendable, Equatable {
    /// Everything booked in `MemoryBudget` (weights, engines, prompt-cache snapshots).
    var used: Int64
    /// Everything resident in `ModelContainerPool` (served and not served).
    var poolWeights: Int64
    /// Prompt-cache snapshots (`PromptCacheStore.totalBytes`).
    var snapshots: Int64
}

/// The memory bar: four slices against the budget's capacity.
nonisolated struct ServeMemoryReading: Sendable, Equatable {
    var capacity: Int64
    /// Served models that are in memory and kept ready (pinned).
    var servedKeptReady: Int64
    /// Every other model resident in the pool (chat, a Run window, a served model that is not kept ready).
    var otherModels: Int64
    /// What the budget holds beyond the pool's weights and the snapshots: flow and Run-UI engines.
    var engines: Int64
    var snapshots: Int64

    var used: Int64 { servedKeptReady + otherModels + engines + snapshots }
}

enum ServeDisk {
    /// Under this much free space on the Data volume, serving can end in a `low-swap` kill (R47, journal 2026-439).
    static let lowSpaceBytes: Int64 = 15 * 1_073_741_824
    static let lowSpaceWarning = "Low disk space — macOS may stop MLXUI while it's serving. Free up space."

    /// Free space where the app's data and swap live (the Data volume holds the home folder).
    static func freeBytes() -> Int64? {
        let url = URL(fileURLWithPath: NSHomeDirectory())
        guard let values = try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
              let free = values.volumeAvailableCapacityForImportantUsage else { return nil }
        return free
    }

    static func warning(freeBytes: Int64?) -> String? {
        guard let freeBytes, freeBytes < lowSpaceBytes else { return nil }
        return lowSpaceWarning
    }

    static func factText(freeBytes: Int64?) -> String {
        guard let freeBytes else { return "Free disk space: —" }
        return "Free disk space: \(ByteCountFormatter.string(fromByteCount: freeBytes, countStyle: .file))"
    }
}

struct ServerScreenModel: Equatable {
    struct Row: Identifiable, Equatable {
        let id: String
        let name: String
        let isAppleFoundation: Bool
        /// The catalog's RAM figure — only to keep the Serve checkbox off a model that can't fit this Mac.
        let ramGB: Double
        let sizeText: String?
        let contextText: String?
        let isServed: Bool
        /// The §UI states line; `nil` when the model is not served.
        let stateLine: String?
    }

    struct StatsRow: Identifiable, Equatable {
        let id: String
        let name: String
        let requests: Int
        let unavailable: Int
        let ttft: String
        let decode: String
        let reused: String
        let lastRequest: Date
    }

    enum RunState: Equatable { case running, stopped, failed }

    var runState: RunState
    var statusSentence: String
    /// "127.0.0.1:1212" while running.
    var address: String?
    /// The running switch ("Let other apps on this Mac use my models and workflows").
    var switchOn: Bool
    var rows: [Row]
    var stats: [StatsRow]
    var memory: ServeMemoryReading?
    var diskFact: String
    var lowDiskWarning: String?
    /// SC-6: Dedicated server mode is in force.
    var dedicatedOn = false
    /// SC-6: the switch can be turned on — something is reachable to serve (turning it off is always allowed).
    var canDedicate = false

    /// SC-6: the line under the switch. Plain facts (R51): what it does and what it costs the rest of the app.
    static func dedicatedCaption(on: Bool, capacityBytes: Int64) -> String {
        let gib = String(format: "%.1f GB", Double(capacityBytes) / 1_073_741_824)
        return on ? "On · models can't be run on this Mac; \(gib) is reserved for serving."
                  : "Keeps every served model ready, gives serving more memory, and stops chat, Run windows and flows from loading models."
    }

    // MARK: Derivations (pure)

    /// §UI states. A pushed-out or not-yet-loaded model is still **served**; only the list says whether it is.
    static func stateLine(served: Bool, serverOn: Bool, state: ModelLoadState) -> String? {
        guard served else { return nil }
        guard serverOn else { return "Server is off" }
        switch state {
        case .ready: return "Ready"
        case .loading: return "Loading…"
        case .notLoaded(let reason):
            let base = "Not loaded · loads on next request"
            guard let reason, !reason.isEmpty else { return base }
            return base + " · " + reason
        case .failed: return "Couldn't load · tries again on the next request"      // the message can carry paths
        }
    }

    static func ttftText(_ seconds: Double?) -> String { seconds.map { String(format: "%.1f s", $0) } ?? "—" }
    static func decodeText(_ tokensPerSecond: Double?) -> String { tokensPerSecond.map { String(format: "%.1f tok/s", $0) } ?? "—" }
    /// `nil` = the prompt cache applied to no request, so there is no figure: "—". A miss is a real "0%".
    static func reusedText(_ share: Double?) -> String { share.map { String(format: "%.0f%%", $0 * 100) } ?? "—" }

    static func contextText(_ tokens: Int?) -> String? {
        tokens.map { "\($0.formatted()) token context" }
    }

    static func sizeText(downloadGB: Double) -> String { String(format: "%.1f GB", downloadGB) }
}

extension LocalServerController {
    /// The Server screen's model. `memory` / `freeDiskBytes` / `contextLength` are what the view fetched
    /// (async ledgers, disk, `config.json`); everything else is read here, from the controller.
    func screenModel(memory: ServeMemoryReading?, freeDiskBytes: Int64?,
                     contextLength: (String) -> Int?) -> ServerScreenModel {
        var rows: [ServerScreenModel.Row] = []
        var seen: Set<String> = []
        // Servable = installed MLX chat models (+ Apple Foundation Models below). Nothing else is ever listed.
        for entry in installedIndex().entries where entry.kind == .llm && seen.insert(entry.hfModelId).inserted {
            let served = isServing(entry.hfModelId)
            rows.append(.init(
                id: entry.hfModelId,
                name: entry.hfModelId.split(separator: "/").last.map(String.init) ?? entry.hfModelId,
                isAppleFoundation: false, ramGB: entry.ramGB,
                sizeText: ServerScreenModel.sizeText(downloadGB: entry.downloadSizeGB),
                contextText: ServerScreenModel.contextText(contextLength(entry.hfModelId)),
                isServed: served,
                stateLine: ServerScreenModel.stateLine(served: served, serverOn: enabled,
                                                       state: loadState(for: entry.hfModelId))))
        }
        rows.sort { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
        if let readiness = appleFoundation() {
            let id = ServedModels.appleFoundationID
            let served = isServing(id)
            var line = ServerScreenModel.stateLine(served: served, serverOn: enabled, state: loadState(for: id))
            if served, readiness != .ready { line = ReadinessSentence.text(for: readiness) }
            rows.append(.init(id: id, name: "Apple Foundation Models", isAppleFoundation: true, ramGB: 0,
                              sizeText: nil, contextText: nil, isServed: served, stateLine: line))
        }

        let stats = servingStats
        let statsRows: [ServerScreenModel.StatsRow] = rows.compactMap { row in
            guard let s = stats[row.id] else { return nil }
            return .init(id: row.id, name: row.name, requests: s.requestCount, unavailable: s.unavailableCount,
                         ttft: ServerScreenModel.ttftText(s.p50TTFTSeconds),
                         decode: ServerScreenModel.decodeText(s.p50DecodeTokensPerSecond),
                         reused: ServerScreenModel.reusedText(s.promptTokensReusedShare),
                         lastRequest: s.lastRequestTime)
        }

        let runState: ServerScreenModel.RunState
        var address: String?
        switch server.status {
        case .running(let port): runState = .running; address = "127.0.0.1:\(port)"
        case .failed: runState = .failed
        case .starting, .stopped: runState = .stopped
        }
        return ServerScreenModel(
            runState: runState, statusSentence: statusSentence, address: address, switchOn: enabled,
            rows: rows, stats: statsRows, memory: memory,
            diskFact: ServeDisk.factText(freeBytes: freeDiskBytes),
            lowDiskWarning: ServeDisk.warning(freeBytes: freeDiskBytes),
            dedicatedOn: dedicatedActive, canDedicate: !reachableIDs.isEmpty)
    }

    /// The memory bar from the ledgers: kept-ready served weights come from the pool's own per-model bookings; the
    /// rest of the pool is "other models"; what the budget holds beyond pool + snapshots is the flow / Run engines.
    /// SC-4e: a model only counts as kept ready while `applyPins()` would actually have it pinned — gate open and the
    /// running switch on — since the switch going off unpins everything but leaves `loadState` reporting `.ready`
    /// (the weights stay resident, just no longer kept ready) until something evicts them.
    func memoryReading() async -> ServeMemoryReading {
        let sample = await ledger()
        var kept: Int64 = 0
        if LocalServerGate.isEnabled, enabled, let pool = preloadPool {
            for id in reachableIDs where id != ServedModels.appleFoundationID && loadState(for: id) == .ready {
                kept += await pool.residentBytes(directory: ModelStore.shared.directory(forHFModelID: id)) ?? 0
            }
        }
        kept = min(kept, sample.poolWeights)
        return ServeMemoryReading(
            capacity: budgetBytes, servedKeptReady: kept,
            otherModels: sample.poolWeights - kept,
            engines: max(0, sample.used - sample.poolWeights - sample.snapshots),
            snapshots: sample.snapshots)
    }
}

extension LocalServerPolicy {
    /// SC-4b: the sidebar can't stay on the Local Server screen once serving is switched off — land on Home.
    static func resolvedSidebarItem(_ item: SidebarItem, serving enabled: Bool) -> SidebarItem {
        if case .server = item, !enabled { return .home }
        return item
    }
}

/// SC-4c — the one-line Local Server card on Home (owner ruling 2026-10-13: a status card only, **no per-card labels**
/// on Home's models — R51 "Serve just serves"). Pure, so the sentences and the visibility rule are testable.
struct HomeServerCard: Equatable {
    /// "Open Local Server" goes to the Local Server screen.
    static let linkTitle = "Open Local Server"
    static let linkTarget: SidebarItem = .server

    let sentence: String

    /// The card exists only while serving is enabled **and** a model has ever been served. Served models alone
    /// don't prove it for a migrated profile, so the Connect sheet having been shown counts, as in the option's migration.
    static func make(enabled: Bool, everServed: Bool, servedCount: Int, reachableCount: Int, workflowCount: Int = 0,
                     switchOn: Bool, status: LocalServer.Status) -> HomeServerCard? {
        guard enabled, everServed else { return nil }
        switch status {
        case .running(let port):
            return HomeServerCard(sentence: "Serving \(LocalServerPolicy.servedText(models: reachableCount, workflows: workflowCount)) · 127.0.0.1:\(port)")
        case .failed(let reason):
            return HomeServerCard(sentence: reason)
        case .starting:
            return HomeServerCard(sentence: "Starting…")
        case .stopped:
            if !switchOn, servedCount > 0 { return HomeServerCard(sentence: "Server off") }
            return HomeServerCard(sentence: switchOn ? "Not serving" : "Server off")
        }
    }
}

extension LocalServerController {
    /// Home's card, or `nil` (gate closed, option off, or nothing ever served).
    var homeCard: HomeServerCard? {
        HomeServerCard.make(enabled: surfacesVisible, everServed: hasShownConnect || !servedIDs.isEmpty || !server.settings.servedFlowIDs.isEmpty,
                            servedCount: servedIDs.count, reachableCount: reachableIDs.count,
                            workflowCount: servedWorkflows.count, switchOn: enabled, status: server.status)
    }
}
