import CoreImage
import Foundation
import MLX
import MLXLMCommon

nonisolated enum InklingEngine {
    static let repository = "VisualInference/Inkling-2-Mini-MLX-2bit"
    static let revision = "7c24e179b60b7fbf2834ec09b6ffbe64765b754d"
    static let architecture = "inkling2_loop"
    static let shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]

    private struct Index: Decodable {
        let weight_map: [String: String]
    }

    static func load(directory: URL) async throws -> ModelContainer {
        try ModelFileSelector.validatePinnedLayout(InklingCheckpoint.components, in: directory)
        let config = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        guard let decoded = try JSONSerialization.jsonObject(with: config) as? [String: Any],
              decoded["model_type"] as? String == architecture,
              decoded["eos_token_id"] as? Int == InklingPrompt.stopToken else {
            throw InklingError.checkpoint
        }
        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        let index = try JSONDecoder().decode(Index.self, from: Data(contentsOf: indexURL))
        guard Set(index.weight_map.values) == Set(shards) else { throw InklingError.checkpoint }
        let tokenizer = try await HFTokenizerLoader().load(from: directory)
        guard tokenizer.convertTokenToId(InklingPrompt.stop) == InklingPrompt.stopToken,
              tokenizer.convertTokenToId("<|unused_200054|>") == InklingPrompt.imageToken else {
            throw InklingError.checkpoint
        }
        var weights: [String: MLXArray] = [:]
        for shard in shards {
            try Task.checkCancellation()
            let arrays = try loadArrays(url: directory.appendingPathComponent(shard))
            guard Set(arrays.keys) == Set(index.weight_map.filter { $0.value == shard }.keys) else {
                throw InklingError.checkpoint
            }
            weights.merge(arrays, uniquingKeysWith: { current, _ in current })
        }
        return ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(directory: directory, eosTokenIds: [InklingPrompt.stopToken]),
            model: InklingModel(weights: InklingWeights(tensors: weights)),
            processor: InklingInputProcessor(tokenizer: tokenizer), tokenizer: tokenizer))
    }

    static func run(
        raw: String, image: URL? = nil, directory: URL,
        pool: ModelContainerPool = .shared, holder: MemoryBudget.HolderKind? = .flow,
        maxTokens: Int = InklingPrompt.maxOutputTokens, temperature: Float = 0
    ) async throws -> InklingPrompt.Response {
        try await run(directory: directory, pool: pool, holder: holder) { context in
            let images = image.map { [UserInput.Image.url($0)] } ?? []
            return try await generate(context: context, prompt: raw, images: images,
                                      maxTokens: maxTokens, temperature: temperature)
        }
    }

    static func answer(
        _ prompt: String, image: CGImage? = nil, directory: URL, pool: ModelContainerPool = .shared,
        holder: MemoryBudget.HolderKind? = .flow, maxTokens: Int, temperature: Float = 0
    ) async throws -> String {
        let response = try await run(directory: directory, pool: pool, holder: holder) { context in
            let images = image.map { [UserInput.Image.ciImage(CIImage(cgImage: $0))] } ?? []
            let raw = try InklingPrompt.render([.user(prompt, images: images)], tools: nil)
            return try await generate(context: context, prompt: raw, images: images,
                                      maxTokens: maxTokens, temperature: temperature)
        }
        return response.visible
    }

    private static func run(
        directory: URL, pool: ModelContainerPool, holder: MemoryBudget.HolderKind?,
        operation: @escaping @Sendable (ModelContext) async throws -> InklingPrompt.Response
    ) async throws -> InklingPrompt.Response {
        let lease = try await pool.lease(directory: directory, architecture: architecture, holder: holder)
        defer { lease.release() }
        let weightBytes = ModelWeightCharge.bytes(directory: directory, catalogFallback: nil)
        let required = weightBytes + 512 * 1_048_576
        let reserve = await pool.reserveWorkingSetReporting(totalNeedBytes: required,
                                                            directory: directory, requester: holder)
        switch reserve {
        case .granted(let reservation):
            defer { pool.budget.release(reservation) }
            return try await lease.container.perform { context in try await operation(context) }
        case .busy(let blockers):
            throw MemoryBudget.WaitError(label: directory.lastPathComponent, blockers: blockers)
        case .tooLarge:
            throw StageError.insufficientRAM(requiredGB: Double(required) / 1_073_741_824,
                                             availableGB: Double(pool.budget.capacityBytes) / 1_073_741_824)
        }
    }

    @discardableResult
    static func evictForHandoff(directory: URL, pool: ModelContainerPool) async -> Bool {
        guard await pool.evict(directory: directory) else { return false }
        // The generation has finished and its lease is released. Reclaim recycled
        // buffers before a model tool can start allocating its own weights.
        Memory.clearCache()
        return true
    }

    /// A fresh, bounded pass. Returning only after the generation task finishes
    /// allows the caller to safely release its memory lease on cancellation.
    static func generate(
        context: ModelContext, prompt: String, images: [UserInput.Image] = [],
        maxTokens: Int = InklingPrompt.maxOutputTokens, temperature: Float = 0
    ) async throws -> InklingPrompt.Response {
        let input = try await context.processor.prepare(
            input: UserInput(messages: [["inkling_prompt": prompt]], images: images))
        let parameters = GenerateParameters(
            maxTokens: min(max(1, maxTokens), InklingPrompt.maxOutputTokens), temperature: temperature)
        let (stream, task) = try MLXLMCommon.generateTokensTask(input: input, parameters: parameters, context: context,
                                                                includeStopToken: true)
        var ids: [Int] = []
        for await item in stream {
            switch item {
            case .token(let id): ids.append(id)
            case .info: break
            }
        }
        await task.value
        try Task.checkCancellation()
        let stopped = ids.last == InklingPrompt.stopToken
        if stopped { ids.removeLast() }
        return try InklingPrompt.parse(
            context.tokenizer.decode(tokenIds: ids, skipSpecialTokens: false), reachedStop: stopped)
    }
}
