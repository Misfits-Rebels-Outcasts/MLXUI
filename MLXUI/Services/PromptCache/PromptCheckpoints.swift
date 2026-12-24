import Foundation
import MLX
import MLXLMCommon

// PC-2 — where to checkpoint (pure) and how to prefill to a checkpoint (MLX).

/// The probe method (PC-0 item 4, ruled E1): render the conversation **plus a probe assistant turn
/// and a probe user turn** and take the longest common token prefix with the real prompt — that is
/// where the next turn's prompt will still agree (*T*). Render `[system…, probe user]` for the
/// shared system prefix (*S*), which is what separate sessions of one harness have in common.
nonisolated enum PromptCheckpoints {
    // Text that cannot appear in a real conversation by accident; only its first tokens matter.
    static let probeAssistant = "\u{2063}PCPROBE-assistant-\u{2063}"
    static let probeUser = "\u{2063}PCPROBE-user-\u{2063}"
    /// Appended to the end of the last leading system message to find where the system *content* ends (R58).
    static let probeSystemSuffix = "\u{2063}PCPROBE-system-\u{2063}"

    /// The probe conversations, or `nil` where a boundary doesn't exist.
    ///
    /// `systemEnd` is `system` with a probe suffix on the last system message: rendered next to `system`, the two
    /// agree exactly up to the end of the system content (see `positions`).
    static func probeMessages(for messages: [ServeMessage])
        -> (turn: [ServeMessage], system: [ServeMessage]?, systemEnd: [ServeMessage]?) {
        let turn = messages + [ServeMessage(role: .assistant, text: probeAssistant),
                               ServeMessage(role: .user, text: probeUser)]
        let leading = Array(messages.prefix { $0.role == .system })
        guard !leading.isEmpty else { return (turn, nil, nil) }
        let user = ServeMessage(role: .user, text: probeUser)
        var extended = leading
        extended[extended.count - 1].text += probeSystemSuffix
        return (turn, leading + [user], extended + [user])
    }

    /// The positions to checkpoint, ascending: the system boundary *S* (when it is before *T*) and
    /// the turn boundary *T*, each clamped to `n − 1` (a tail token must remain, T6) and dropped
    /// when below `minimumLength` (a snapshot the store would never serve).
    ///
    /// **R58 — the system boundary is the end of the system content, not the user header after it.** *S* runs a few
    /// tokens past the system content (the `<|im_end|>`, `user` header…). A snapshot that cannot be trimmed back
    /// (a hybrid's recurrent state) is reusable only when the next prompt agrees with it *exactly*, and Claude Code
    /// sends system-role messages mid-conversation (hook output, a `<total_tokens>` note) that the server hoists into
    /// the leading system message: the next prompt's system content is longer, so *S* never matches although 99 % of
    /// the prompt does (journal 2026-449). When `systemEndProbe` (the system probe with a suffix on its last system
    /// message) is given, *E* = where the two probe renders stop agreeing, less one token (a boundary token may
    /// merge with the suffix), and never beyond what the real prompt shares with the system probe. *E* replaces *S*.
    static func positions(actual: [Int], turnProbe: [Int]?, systemProbe: [Int]?, systemEndProbe: [Int]? = nil,
                          minimumLength: Int) -> [Int] {
        var out: [Int] = []
        if let s = systemBoundary(actual: actual, systemProbe: systemProbe, systemEndProbe: systemEndProbe,
                                  minimumLength: minimumLength) { out.append(s) }
        if let t = common(actual, turnProbe), t >= minimumLength, !out.contains(t) { out.append(t) }
        return out.sorted()
    }

    /// The system boundary alone (S3.1c: that snapshot is the protected one), or `nil` where there is none.
    static func systemBoundary(actual: [Int], systemProbe: [Int]?, systemEndProbe: [Int]? = nil,
                               minimumLength: Int) -> Int? {
        var boundary = common(actual, systemProbe)
        if let systemProbe, let systemEndProbe, let s = boundary {
            var e = 0
            while e < systemProbe.count, e < systemEndProbe.count, systemProbe[e] == systemEndProbe[e] { e += 1 }
            boundary = min(s, e - 1)
        }
        if let boundary, boundary >= minimumLength { return boundary }
        return nil
    }

    /// PC-5: where the saved instructions end. The system boundary, except for a template that puts the tool list **after** the
    /// system text (Mistral): there the point before the first user turn, so the tools, usually the longest part, are covered.
    static func instructionsEnd(actual: [Int], systemProbe: [Int]?, systemEndProbe: [Int]? = nil, minimumLength: Int) -> Int? {
        let content = systemBoundary(actual: actual, systemProbe: systemProbe, systemEndProbe: systemEndProbe,
                                     minimumLength: minimumLength)
        guard let beforeUser = common(actual, systemProbe), beforeUser >= minimumLength,
              beforeUser - (content ?? 0) >= minimumLength else { return content }
        return beforeUser
    }

    private static func common(_ actual: [Int], _ probe: [Int]?) -> Int? {
        guard let probe else { return nil }
        let n = actual.count
        var i = 0
        while i < n, i < probe.count, actual[i] == probe[i] { i += 1 }
        return min(i, n - 1)
    }
}

/// The result of preparing a request's KV cache.
nonisolated struct PromptPlan<Cache>: @unchecked Sendable {
    /// `nil` = no cache work happened: generate from the full input exactly as without the cache.
    let cache: Cache?
    /// The tokens still to process (`tokens[prefilled...]`); the whole prompt when `cache == nil`.
    let tailTokens: [Int]
    var outcome: PromptCacheOutcome
}

typealias PreparedPrompt = PromptPlan<[KVCache]>

/// PC-5: the disk store and how to read and write the live cache. `nil` = the disk is not used.
nonisolated struct PromptDisk<Cache> {
    let store: PromptCacheDiskStore
    let load: (URL) throws -> Cache
    let save: (Cache, URL) throws -> Void
}

nonisolated enum PromptCheckpointing {
    /// The whole algorithm, with the model's three operations passed in so it can be pinned without
    /// a model (PC-3 carry-over 2): what is **reused + prefilled + handed to `generateTokens` as the
    /// tail** is the prompt exactly — no gap, no overlap, and the tail is never empty.
    ///
    /// - `restore`: turns a hit into a cache holding exactly `hit.reusedLength` tokens (copy, then
    ///   trim), or `nil` if that can't be done — a miss, never a wrong cache.
    /// - `prefill(from, to, cache)`: feeds `tokens[from..<to]` and evaluates; throws on cancellation.
    /// - `snapshot(cache)`: an evaluated copy, its bytes, and whether it can be trimmed.
    /// - `render`: renders a probe conversation **the same way the real prompt was rendered** (T5).
    /// - `cacheBytes`: the live cache's size in bytes, asked **before** `snapshot` copies it (S3-5c): a snapshot the
    ///   store would refuse is never built. `nil` = no pre-check (the fakes of older tests).
    static func plan<Cache, Snapshot: Sendable>(
        store: PromptCacheStore<Snapshot>,
        key: PromptCacheModelKey,
        messages: [ServeMessage],
        tokens: [Int],
        render: ([ServeMessage]) async throws -> [Int],
        newCache: () throws -> Cache,
        isTrimmable: (Cache) -> Bool,
        restore: (PromptCacheHit<Snapshot>) -> Cache?,
        prefill: (_ from: Int, _ to: Int, _ cache: Cache) throws -> Void,
        snapshot: (Cache) -> (snapshot: Snapshot, bytes: Int64, trimmable: Bool),
        cacheBytes: ((Cache) -> Int64)? = nil,
        replyTrade: ReplyTrade? = nil,
        disk: PromptDisk<Cache>? = nil
    ) async throws -> PromptPlan<Cache> {
        var outcome = PromptCacheOutcome(promptTokens: tokens.count)
        let n = tokens.count
        guard n >= 2 else { return PromptPlan(cache: nil, tailTokens: tokens, outcome: outcome) }

        // 1. lookup → a copy made on the generating side, trimmed if needed.
        var working: Cache?
        var position = 0
        var mark = ContinuousClock.now
        func lap() -> Double {
            let now = ContinuousClock.now
            defer { mark = now }
            let d = now - mark
            return Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
        }
        let hit = await store.lookup(key: key, prompt: tokens)
        outcome.timings.lookup = lap()
        // PC-5: a saved file wins only when it covers more than RAM does; one that won't load is removed and RAM is used.
        if let disk, let match = disk.store.match(key: key, prompt: tokens, longerThan: hit?.reusedLength ?? 0) {
            do {
                working = try disk.load(match.url)
                position = match.length
                outcome.reusedTokens = match.length
                outcome.hitStoredLength = match.length
                outcome.reusedFromDisk = true
            } catch {
                disk.store.discard(match)
            }
        }
        if working == nil, let hit, let restored = restore(hit) {
            working = restored
            position = hit.reusedLength
            outcome.reusedTokens = hit.reusedLength
            outcome.hitStoredLength = hit.storedLength
        }
        outcome.timings.restore = lap()

        // 2. where to checkpoint (probe renders; a failed probe just means no checkpoint there)
        let probes = PromptCheckpoints.probeMessages(for: messages)
        let turnProbe = try? await render(probes.turn)
        let systemProbe: [Int]? = if let system = probes.system { try? await render(system) } else { nil }
        let systemEndProbe: [Int]? = if let end = probes.systemEnd { try? await render(end) } else { nil }
        outcome.timings.probes = lap()
        let wanted = PromptCheckpoints.positions(actual: tokens, turnProbe: turnProbe, systemProbe: systemProbe,
                                                 systemEndProbe: systemEndProbe,
                                                 minimumLength: store.minimumReuse).filter { $0 > position }
        let systemTarget = PromptCheckpoints.systemBoundary(actual: tokens, systemProbe: systemProbe,
                                                            systemEndProbe: systemEndProbe, minimumLength: store.minimumReuse)

        let diskTarget = disk == nil ? nil : PromptCheckpoints.instructionsEnd(
            actual: tokens, systemProbe: systemProbe, systemEndProbe: systemEndProbe,
            minimumLength: store.minimumReuse).flatMap { $0 > position ? $0 : nil }

        // 3. prefill segment by segment; store each snapshot only after its segment is evaluated.
        let stops = Set(wanted + (diskTarget.map { [$0] } ?? [])).sorted()
        if !stops.isEmpty, working == nil { working = try newCache() }
        for target in stops {
            guard let cache = working else { break }
            _ = lap()
            try prefill(position, target, cache)
            position = target
            outcome.timings.prefill += lap()
            // PC-5: save the instructions here, straight from the live cache: no second copy is held until the reply ends,
            // and quitting waits for this request (PC-B1). It happens once per set of instructions.
            if target == diskTarget, let disk, let cacheBytes {
                outcome.savedToDisk = disk.store.save(key: key, tokens: tokens[0..<target], bytes: cacheBytes(cache)) {
                    try disk.save(cache, $0)
                }
                outcome.timings.snapshot += lap()
            }
            guard wanted.contains(target) else { continue }         // a stop for the disk only
            // PC-3b: a trimmable cache stores only the **last** checkpoint (T). T's snapshot covers
            // the system boundary S by trimming (`lookup` matches a trimmable snapshot by common
            // prefix), so a second snapshot of the same prefix is a near-duplicate that costs
            // memory and a copy. Non-trimmable caches (hybrids, sliding windows past their window)
            // can't be trimmed back, so they keep both.
            if target != wanted.last, isTrimmable(cache) { continue }
            // S3-5c: a doomed snapshot (over the store's cap, or more than could ever fit) is not copied at all:
            // the prefill above was needed, the second copy of the KV would be built only to be thrown away.
            let isSystem = target == systemTarget
            if let cacheBytes {
                let size = cacheBytes(cache)
                if !(await store.wouldAccept(bytes: size, key: key, systemBoundary: isSystem)) {
                    // S3.1b: if the only thing in the way is room, and this request reserved more reply than it will
                    // use, trade that reply room for the snapshot — decided here, during prefill, so the lowered
                    // limit is known before the first output token. Anything else: skipped, exactly as before.
                    // S3.1c: the room that counts excludes the protected system-boundary snapshot, so a turn snapshot
                    // that could only be stored by displacing it is traded for, or skipped.
                    guard let replyTrade, let short = await store.roomShortfall(bytes: size, key: key, systemBoundary: isSystem),
                          replyTrade.trade(shortfallBytes: short),
                          await store.wouldAccept(bytes: size, key: key, systemBoundary: isSystem) else { continue }
                    outcome.replyTokensTraded = replyTrade.tradedTokens
                }
            }
            let taken = snapshot(cache)
            let stored = await store.insert(key: key, tokens: Array(tokens[0..<target]), snapshot: taken.snapshot,
                                            bytes: taken.bytes, trimmable: taken.trimmable, systemBoundary: isSystem)
            if stored { outcome.storedAt.append(target) }
            outcome.timings.snapshot += lap()
        }

        guard let cache = working, position > 0 else {
            return PromptPlan(cache: nil, tailTokens: tokens, outcome: outcome)
        }
        return PromptPlan(cache: cache, tailTokens: Array(tokens[position...]), outcome: outcome)
    }

    /// The real model's version: copy and trim a hit, prefill through the model, snapshot as a
    /// `KVSnapshot`. Cancellation throws before the unfinished segment is stored.
    static func prepare(
        store: PromptCacheStore<KVSnapshot>,
        key: PromptCacheModelKey,
        messages: [ServeMessage],
        tokens: [Int],
        context: ModelContext,
        parameters: GenerateParameters,
        render: ([ServeMessage]) async throws -> [Int],
        replyTrade: ReplyTrade? = nil,
        diskStore: PromptCacheDiskStore? = nil
    ) async throws -> PreparedPrompt {
        try await plan(
            store: store, key: key, messages: messages, tokens: tokens, render: render,
            newCache: { try context.model.newCache(parameters: parameters) },
            isTrimmable: { canTrimPromptCache($0) },
            restore: { hit in
                let copy = hit.makeCopy()           // made here, inside the caller's `perform` (PC-1 carry-over 3)
                let trimmed = hit.trimBy == 0 ? 0 : trimPromptCache(copy.caches, numTokens: hit.trimBy)
                guard trimmed == hit.trimBy else { return nil }
                eval(copy.caches)                   // PC-3b: evaluate here so "copy+eval" is measurable, not hidden in the first step
                return copy.caches
            },
            prefill: { from, to, cache in
                try prefill(tokens, from: from, to: to, cache: cache, context: context,
                            step: parameters.prefill.resolvedStepSize())
            },
            snapshot: { cache in
                let snapshot = KVSnapshot(caches: cache.map { $0.copy() })     // the source is evaluated by prefill (T3)
                eval(snapshot.caches)       // WW2-3-6 (A): the copy is lazy slices; evaluate at the producer, before the actor holds it
                return (snapshot, snapshot.bytes, canTrimPromptCache(snapshot.caches))
            },
            // The same sum as `KVSnapshot.bytes`, taken from the live cache without copying it.
            cacheBytes: { cache in Int64(cache.reduce(0) { $0 + $1.state.reduce(0) { $0 + $1.nbytes } }) },
            replyTrade: replyTrade,
            disk: diskStore.map { store in
                PromptDisk(
                    store: store,
                    load: { url in
                        let loaded = try loadPromptCacheSnapshot(url: url).cache
                        // The library rebuilds the classes named in the file; they must be the ones this model makes.
                        let expected = try context.model.newCache(parameters: parameters)
                        guard loaded.map({ String(describing: type(of: $0)) })
                                == expected.map({ String(describing: type(of: $0)) }) else {
                            throw PromptCacheFault.unexpectedLayers
                        }
                        return loaded
                    },
                    save: { cache, url in try savePromptCache(url: url, cache: cache) })
            })
    }

    /// Mirrors `LLMModel.prepare` (F7): chunks through the model, `eval(cache)` after each, with a
    /// cancellation check between chunks.
    static func prefill(_ tokens: [Int], from: Int, to: Int, cache: [KVCache], context: ModelContext,
                        step: Int) throws {
        var i = from
        while i < to {
            try Task.checkCancellation()
            let j = min(i + max(step, 1), to)
            let chunk = MLXArray(Array(tokens[i..<j]))[.newAxis, 0...]
            _ = context.model(LMInput.Text(tokens: chunk), cache: cache, state: nil)
            eval(cache)
            i = j
        }
    }
}
