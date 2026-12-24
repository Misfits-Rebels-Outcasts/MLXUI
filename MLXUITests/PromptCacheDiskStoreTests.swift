import Testing
import Foundation
import MLX
import MLXLMCommon
@testable import MLXUIKit

// PC-4 / PC-5 — the disk half of the prompt cache, with fabricated caches and a throwaway folder.
@Suite(.serialized)
struct PromptCacheDiskStoreTests {
    private static let key = PromptCacheModelKey(directory: "/models/a", configSHA256: "c")
    private static let tokens = Array(70_000..<70_040)

    private static func root() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("pc-disk-\(UUID().uuidString)", isDirectory: true)
    }

    private static func store(_ root: URL, limit: Int64 = 1000, floor: Int64 = 0, free: Int64 = 1_000_000,
                              on: Bool = true) -> PromptCacheDiskStore {
        PromptCacheDiskStore(root: root, limitBytes: limit, freeFloorBytes: floor, minimumTokens: 4,
                             isOn: { on }, freeBytes: { _ in free })
    }

    private static func bytes(_ count: Int) -> (URL) throws -> Void {
        { try Data(repeating: 7, count: count).write(to: $0) }
    }

    private static func names(_ root: URL) -> [String] {
        (FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil)?.allObjects as? [URL] ?? [])
            .map(\.lastPathComponent).filter { $0.hasSuffix(".safetensors") }.sorted()
    }

    @Test func theOptionIsOffUntilTheUserTurnsItOn() throws {
        let suite = "pc-disk-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        PromptCacheDiskOption.store = defaults
        defer { PromptCacheDiskOption.store = .standard; defaults.removePersistentDomain(forName: suite) }
        #expect(!PromptCacheDiskOption.isOn)
        PromptCacheDiskOption.set(true)
        #expect(PromptCacheDiskOption.isOn)
        #expect(PromptCacheDiskDefaults.limitBytes == 4_000_000_000)
        #expect(PromptCacheDiskDefaults.freeFloorBytes == 5_000_000_000)
    }

    @Test func aSavedPrefixMatchesOnlyAPromptThatStartsWithIt() {
        let root = Self.root(); defer { try? FileManager.default.removeItem(at: root) }
        let store = Self.store(root)
        #expect(store.save(key: Self.key, tokens: Self.tokens[0..<20], bytes: 10, write: Self.bytes(10)))
        #expect(!store.save(key: Self.key, tokens: Self.tokens[0..<20], bytes: 10, write: Self.bytes(10)))     // already there
        #expect(store.match(key: Self.key, prompt: Self.tokens, longerThan: 0)?.length == 20)
        #expect(store.match(key: Self.key, prompt: Self.tokens, longerThan: 20) == nil)                 // RAM covers as much
        #expect(store.match(key: Self.key, prompt: Array(Self.tokens[0..<20]), longerThan: 0) == nil)   // no tail token left
        var other = Self.tokens; other[3] = 1
        #expect(store.match(key: Self.key, prompt: other, longerThan: 0) == nil)
        for wrong in [PromptCacheModelKey(directory: "/models/b", configSHA256: "c"),
                      PromptCacheModelKey(directory: "/models/a", configSHA256: "d"),
                      PromptCacheModelKey(directory: "/models/a", configSHA256: "c", libraryVersion: "next")] {
            #expect(store.match(key: wrong, prompt: Self.tokens, longerThan: 0) == nil)
        }
    }

    @Test func replacedWeightsInTheSameFolderNeverMatchAndTheOldFileGoes() throws {
        let root = Self.root(), model = Self.root()
        defer { try? FileManager.default.removeItem(at: root); try? FileManager.default.removeItem(at: model) }
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        try Data([1]).write(to: model.appendingPathComponent("model.safetensors"))
        let key = PromptCacheModelKey(directory: model.path, configSHA256: "c")
        let store = Self.store(root)
        #expect(store.save(key: key, tokens: Self.tokens[0..<20], bytes: 10, write: Self.bytes(10)))
        try Data([1, 2]).write(to: model.appendingPathComponent("model.safetensors"))
        #expect(store.match(key: key, prompt: Self.tokens, longerThan: 0) == nil)
        #expect(store.save(key: key, tokens: Self.tokens[0..<20], bytes: 10, write: Self.bytes(10)))
        #expect(Self.names(root).count == 1)
    }

    @Test func nothingIsWrittenWhenItIsOffTooShortTooBigOrTheDiskIsShort() {
        let root = Self.root(); defer { try? FileManager.default.removeItem(at: root) }
        func saves(_ store: PromptCacheDiskStore, tokens: Int = 20, bytes: Int64 = 10) -> Bool {
            store.save(key: Self.key, tokens: Self.tokens[0..<tokens], bytes: bytes, write: Self.bytes(10))
        }
        #expect(!saves(Self.store(root, on: false)))
        #expect(!saves(Self.store(root), tokens: 3))
        #expect(!saves(Self.store(root), bytes: 1001))
        #expect(!saves(Self.store(root, floor: 100, free: 109)))
        #expect(Self.names(root).isEmpty)
        #expect(saves(Self.store(root, floor: 100, free: 110)))
        #expect(Self.store(root, on: false).match(key: Self.key, prompt: Self.tokens, longerThan: 0) == nil)
    }

    @Test func aFailedWriteLeavesNoFile() {
        let root = Self.root(); defer { try? FileManager.default.removeItem(at: root) }
        let saved = Self.store(root).save(key: Self.key, tokens: Self.tokens[0..<20], bytes: 10) { url in
            try Data([1]).write(to: url)
            throw PromptCacheFault.injected
        }
        #expect(!saved)
        #expect(Self.names(root).isEmpty)
    }

    @Test func theLeastRecentlyUsedFileGoesFirst() throws {
        let root = Self.root(); defer { try? FileManager.default.removeItem(at: root) }
        let store = Self.store(root, limit: 250)
        for length in [10, 20] {
            #expect(store.save(key: Self.key, tokens: Self.tokens[0..<length], bytes: 100, write: Self.bytes(100)))
            Thread.sleep(forTimeInterval: 0.02)
        }
        #expect(store.match(key: Self.key, prompt: Array(Self.tokens[0..<15]), longerThan: 0)?.length == 10)   // 10 is now the newest
        #expect(store.save(key: Self.key, tokens: Self.tokens[0..<30], bytes: 100, write: Self.bytes(100)))
        #expect(Self.names(root).compactMap { $0.split(separator: "-").dropFirst().first }.sorted() == ["10", "30"])
        #expect(store.totalBytes == 200)
    }

    @Test func instructionsThatChangeEveryTimeStopBeingSaved() {
        let root = Self.root(); defer { try? FileManager.default.removeItem(at: root) }
        let store = Self.store(root)
        func prompt(_ i: Int) -> [Int] { [i] + Self.tokens }
        func save(_ i: Int) -> Bool {
            store.save(key: Self.key, tokens: prompt(i)[0..<20], bytes: 10, write: Self.bytes(10))
        }
        #expect((0..<3).map(save) == [true, true, true])
        #expect(!save(3))
        #expect(store.match(key: Self.key, prompt: prompt(1), longerThan: 30) == nil)       // RAM has more, but it was asked for
        #expect(save(3))
    }

    @Test func namesAndFoldersHoldNoTokensAndNoPath() {
        let root = Self.root(); defer { try? FileManager.default.removeItem(at: root) }
        #expect(Self.store(root).save(key: Self.key, tokens: Self.tokens[0..<20], bytes: 10, write: Self.bytes(10)))
        let all = (FileManager.default.enumerator(atPath: root.path)?.allObjects as? [String] ?? []).joined(separator: "\n")
        #expect(!all.contains("models"))
        #expect(all.range(of: #"^[0-9a-f]{64}\n[0-9a-f]{64}/[0-9a-f]{16}-20-[0-9a-f]{64}\.safetensors$"#,
                          options: .regularExpression) != nil)
    }

    @Test func uninstallClearAndTheLaunchSweepRemoveWhatTheyShould() throws {
        let root = Self.root(); defer { try? FileManager.default.removeItem(at: root) }
        let store = Self.store(root)
        let gone = PromptCacheModelKey(directory: "/models/gone", configSHA256: "c")
        func fill() {
            for key in [Self.key, gone] { store.save(key: key, tokens: Self.tokens[0..<20], bytes: 10, write: Self.bytes(10)) }
            _ = store.match(key: Self.key, prompt: Self.tokens, longerThan: 0)
            _ = store.match(key: gone, prompt: Self.tokens, longerThan: 0)
        }
        fill()
        store.evict(directory: "/models/gone")
        #expect(Self.names(root).count == 1)
        fill()
        let folder = try #require(try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil).first)
        try Data([1]).write(to: folder.appendingPathComponent("partial-x.safetensors"))
        store.sweep(installedDirectories: ["/models/a"])
        #expect(Self.names(root).count == 1)
        #expect(store.match(key: Self.key, prompt: Self.tokens, longerThan: 0) != nil)
        Self.store(root, floor: 10, free: 9).sweep(installedDirectories: ["/models/a"])     // the disk ran short
        #expect(Self.names(root).isEmpty)
        fill(); Self.store(root, on: false).sweep(installedDirectories: ["/models/a"])
        #expect(Self.names(root).isEmpty)
        fill(); store.clear()
        #expect(store.totalBytes == 0)
    }

    @Test func realCacheClassesComeBackExactly() throws {
        let root = Self.root(); defer { try? FileManager.default.removeItem(at: root) }
        let plain = KVCacheSimple(), hybrid = ArraysCache(size: 2)
        let keys = MLXArray((0..<64).map(Float.init), [1, 2, 8, 4])
        _ = plain.update(keys: keys, values: keys + 1)
        hybrid[0] = MLXArray([Float(1), 2]); hybrid[1] = MLXArray([Float(3)])
        let store = Self.store(root, limit: 1_000_000)
        #expect(store.save(key: Self.key, tokens: Self.tokens[0..<8], bytes: 600) { try savePromptCache(url: $0, cache: [plain, hybrid]) })
        let match = try #require(store.match(key: Self.key, prompt: Self.tokens, longerThan: 0))
        let back = try loadPromptCacheSnapshot(url: match.url).cache
        #expect(back.count == 2 && back[0] is KVCacheSimple && back[1] is ArraysCache)
        #expect(back[0].offset == 8)
        for (a, b) in zip(plain.state + hybrid.state, back.flatMap(\.state)) {
            #expect(a.shape == b.shape && a.asArray(Float.self) == b.asArray(Float.self))
        }
    }

    // MARK: The plan

    private final class Live { var tokens: [Int]; init(_ tokens: [Int] = []) { self.tokens = tokens } }

    /// Runs one request through the real plan. A "cache" is the list of tokens it has read; a saved file is that list.
    private static func request(_ prompt: [Int], system: Int, toolsEnd: Int? = nil, ram: PromptCacheStore<[Int]>, disk: PromptCacheDiskStore?)
        async throws -> (plan: PromptPlan<Live>, read: Int) {
        var read = 0
        let plan = try await PromptCheckpointing.plan(
            store: ram, key: key, messages: [ServeMessage(role: .system, text: "s"), ServeMessage(role: .user, text: "u")],
            tokens: prompt,
            render: { messages in
                // The turn probe agrees with all but the last token; the system probes agree up to `system`.
                messages.count > 2 ? prompt.dropLast() + [-1]
                    : messages[0].text == "s" ? prompt[0..<(toolsEnd ?? system + 1)] + [-2] : prompt[0...system] + [-3]
            },
            newCache: { Live() }, isTrimmable: { _ in false }, restore: { Live($0.stored) },
            prefill: { from, to, cache in cache.tokens += prompt[from..<to]; read += to - from },
            snapshot: { ($0.tokens, 1, false) }, cacheBytes: { _ in 1 },
            disk: disk.map { store in
                PromptDisk(store: store,
                           load: { Live(try JSONDecoder().decode([Int].self, from: Data(contentsOf: $0))) },
                           save: { try JSONEncoder().encode($0.tokens).write(to: $1) })
            })
        return (plan, read)
    }

    private static func ram() -> PromptCacheStore<[Int]> {
        PromptCacheStore(budget: MemoryBudget(capacityBytes: 1000), minimumReuse: 4, copy: { $0 })
    }

    @Test func afterARestartTheInstructionsComeFromDiskAndTheConversationIsReadAgain() async throws {
        let root = Self.root(); defer { try? FileManager.default.removeItem(at: root) }
        let first = try await Self.request(Self.tokens, system: 20, ram: Self.ram(), disk: Self.store(root))
        #expect(first.plan.outcome.savedToDisk && !first.plan.outcome.reusedFromDisk)
        #expect(Self.names(root).count == 1)                                    // the instructions only, never the conversation
        let second = try await Self.request(Self.tokens, system: 20, ram: Self.ram(), disk: Self.store(root))
        #expect(second.plan.outcome.reusedFromDisk && second.plan.outcome.reusedTokens == 20)
        #expect(second.read == first.read - 20)
        #expect((second.plan.cache?.tokens ?? []) + second.plan.tailTokens == Self.tokens)      // no gap, no overlap
        #expect(Self.names(root).count == 1)
    }

    /// Mistral's template puts the tool list after the system text; Qwen's puts it before.
    /// The switch and Clear take effect at once, though the instructions are already in memory.
    @Test func theSwitchAndClearSaveInstructionsThatAreAlreadyInMemory() async throws {
        let root = Self.root(); defer { try? FileManager.default.removeItem(at: root) }
        let suite = "pc-disk-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        PromptCacheDiskOption.store = defaults
        defer { PromptCacheDiskOption.store = .standard; defaults.removePersistentDomain(forName: suite) }
        let disk = PromptCacheDiskStore(root: root, limitBytes: 1000, freeFloorBytes: 0, minimumTokens: 4, freeBytes: { _ in 1_000_000 })
        let ram = Self.ram()
        func ask() async throws -> PromptCacheOutcome {
            try await Self.request(Self.tokens, system: 20, ram: ram, disk: disk).plan.outcome
        }
        #expect(try await !ask().savedToDisk)                       // off: memory only
        await SavedInstructions.setOn(true, disk: disk, memory: ram)
        #expect(try await ask().savedToDisk)
        let again = try await ask()
        #expect(!again.savedToDisk && again.reusedTokens > 20)      // memory works as before
        await SavedInstructions.clear(disk: disk, memory: ram)
        #expect(Self.names(root).isEmpty)
        #expect(try await ask().savedToDisk)
        await SavedInstructions.setOn(false, disk: disk, memory: ram)
        #expect(Self.names(root).isEmpty)
        #expect(try await ask().reusedTokens > 20)                  // turning it off leaves memory alone
    }

    @Test func aToolListAfterTheSystemTextIsSavedToo() async throws {
        func end(content: Int, beforeUser: Int) -> Int? {
            PromptCheckpoints.instructionsEnd(actual: Self.tokens, systemProbe: Self.tokens[0..<beforeUser] + [-1],
                                              systemEndProbe: Self.tokens[0...content] + [-2], minimumLength: 4)
        }
        #expect(end(content: 10, beforeUser: 30) == 30)
        #expect(end(content: 28, beforeUser: 30) == 28)
        let root = Self.root(); defer { try? FileManager.default.removeItem(at: root) }
        let ram = Self.ram()
        let first = try await Self.request(Self.tokens, system: 10, toolsEnd: 30, ram: ram, disk: Self.store(root))
        #expect(first.plan.outcome.storedAt == [10, 39])                        // RAM keeps what it always kept
        let second = try await Self.request(Self.tokens, system: 10, toolsEnd: 30, ram: Self.ram(), disk: Self.store(root))
        #expect(second.plan.outcome.reusedTokens == 30)
        #expect((second.plan.cache?.tokens ?? []) + second.plan.tailTokens == Self.tokens)
    }

    @Test func aFileThatWontLoadIsRemovedAndTheRequestStillRuns() async throws {
        let root = Self.root(); defer { try? FileManager.default.removeItem(at: root) }
        let store = Self.store(root)
        #expect(store.save(key: Self.key, tokens: Self.tokens[0..<20], bytes: 3, write: Self.bytes(3)))
        let result = try await Self.request(Self.tokens, system: 20, ram: Self.ram(), disk: store)
        #expect(!result.plan.outcome.reusedFromDisk && result.plan.outcome.savedToDisk)         // read again and saved again
        #expect((result.plan.cache?.tokens ?? []) + result.plan.tailTokens == Self.tokens)
    }

    @Test func ramWinsWhenItCoversMoreAndWithoutADiskNothingChanges() async throws {
        let root = Self.root(); defer { try? FileManager.default.removeItem(at: root) }
        let ram = Self.ram(), store = Self.store(root)
        _ = try await Self.request(Self.tokens, system: 20, ram: ram, disk: store)
        let again = try await Self.request(Self.tokens, system: 20, ram: ram, disk: store)
        #expect(!again.plan.outcome.reusedFromDisk && again.plan.outcome.reusedTokens == Self.tokens.count - 1)
        let none = try await Self.request(Self.tokens, system: 20, ram: Self.ram(), disk: nil)
        #expect(!none.plan.outcome.savedToDisk && none.plan.outcome.reusedTokens == 0)
    }
}
