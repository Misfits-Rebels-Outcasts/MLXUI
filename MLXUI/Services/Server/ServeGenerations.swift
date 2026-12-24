import Foundation

/// PC-B1 — the server generations running right now, so quitting can stop them first.
///
/// `exit` destroys MLX's static scheduler. A generation still evaluating at that moment reads freed memory, and the app
/// crashes while quitting (`PC-CRASH-1`, defect 1). So the app delegate cancels what is here and waits for it to end
/// before it lets the app terminate.
///
/// Weights still loading crash it the same way, and Dedicated server mode loads every served model at launch, so
/// `ModelContainerPool.loadFromDisk` is counted here too (`track`).
nonisolated final class ServeGenerations: @unchecked Sendable {
    static let shared = ServeGenerations()

    /// How long a quit waits. A cancelled prefill ends after its current 512-token chunk; a model still loading its
    /// weights can't be interrupted, and a quit must not hang on it.
    static let quitTimeout: Duration = .seconds(10)

    private let lock = NSLock()
    private var tasks: [UInt64: Task<Void, Never>] = [:]
    private var nextID: UInt64 = 0
    private var loads = 0
    private var closing = false

    var isBusy: Bool {
        lock.lock(); defer { lock.unlock() }
        return !tasks.isEmpty || loads > 0
    }

    /// Runs `operation` as a tracked task. Once closed, the task starts already cancelled.
    @discardableResult
    func run(_ operation: @escaping @Sendable () async -> Void) -> Task<Void, Never> {
        // The lock is held until the task is recorded, so a task that ends at once still finds its own entry.
        lock.lock(); defer { lock.unlock() }
        nextID += 1
        let id = nextID
        let task = Task { [self] in
            // Waits for `run` to finish recording it, so a closed registry's cancel always lands before the work starts.
            settle()
            await operation()
            remove(id)
        }
        tasks[id] = task
        if closing { task.cancel() }
        return task
    }

    /// Runs a model load that a quit must wait for: it can't be interrupted, only waited out. Once closed, no load
    /// starts.
    @concurrent
    func track<Value: Sendable>(_ load: @Sendable () async throws -> Value) async throws -> Value {
        try beginLoad()
        defer { endLoad() }
        return try await load()
    }

    private func beginLoad() throws {
        lock.lock(); defer { lock.unlock() }
        if closing { throw CancellationError() }
        loads += 1
    }

    private func endLoad() {
        lock.lock(); defer { lock.unlock() }
        loads -= 1
    }

    /// Cancels every generation, now and from here on. There is no way back: the app is quitting.
    func close() {
        lock.lock()
        closing = true
        let running = Array(tasks.values)
        lock.unlock()
        running.forEach { $0.cancel() }
    }

    /// Waits until nothing is running. Returns `false` when `timeout` passed first.
    func drain(timeout: Duration = ServeGenerations.quitTimeout) async -> Bool {
        let deadline = ContinuousClock.now + timeout
        while isBusy {
            guard ContinuousClock.now < deadline else { return false }
            try? await Task.sleep(for: .milliseconds(20))
        }
        return true
    }

    private func settle() { lock.lock(); lock.unlock() }

    private func remove(_ id: UInt64) {
        lock.lock(); defer { lock.unlock() }
        tasks[id] = nil
    }
}
