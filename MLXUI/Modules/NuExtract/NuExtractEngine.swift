import CoreImage
import Foundation
import MLX
import MLXLMCommon

/// NuExtract3 (NuMind, Apache-2.0): a document and a JSON template in, JSON with the same shape out. One call per document.
///
///  * **The task travels as chat-template variables** (`template`, `instructions`, `enable_thinking`), not as prompt text.
///    The user message is only the document: its text, its page image, or both.
///  * **It stops at the end of the turn.** The checkpoint's configs name `<|endoftext|>` (248044) as the only end token, but a
///    turn ends with `<|im_end|>` (248046). Both are in the stop set and neither is ever decoded.
///  * **It decodes raw token ids, greedily, with thinking off.** The card suggests temperature 0.2; 0 gives the same answer for
///    the same document. Implementer's call, pending owner confirmation.
///  * **A reply that was cut off or isn't JSON is an error**, never a partial result.
///  * **It leases the shared vision pool** and reserves its working set per call, as `VLMEngine` does.
nonisolated enum NuExtractEngine {

    static let endOfTextTokenId = 248_044
    static let endOfTurnTokenId = 248_046
    static let stopTokenIds: Set<Int> = [endOfTextTokenId, endOfTurnTokenId]

    /// The image processor's own budget: 1,280 vision tokens of 32 x 32 pixels.
    static let maxInputPixels = 1_310_720
    /// Limits on one request, counted in tokens (the image's tokens included). Implementer's calls, pending owner confirmation.
    static let maxPromptTokens = 16_384
    static let maxOutputTokens = 8_192

    struct Request: @unchecked Sendable {     // CGImage is immutable
        var text: String?
        var image: CGImage?
        var template: String
        var instructions: String?

        init(text: String? = nil, image: CGImage? = nil, template: String, instructions: String? = nil) {
            self.text = text
            self.image = image
            self.template = template
            self.instructions = instructions
        }
    }

    struct Outcome: Sendable, Equatable {
        let json: String
        let promptTokens: Int
        let generatedTokens: Int
    }

    static func modelDirectory(for modelID: String) -> URL {
        ModelStore.shared.directory(forModelID: modelID)
    }

    /// Everything that can be refused before any weights load.
    static func validate(_ request: Request) throws {
        let hasText = !(request.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        guard hasText || request.image != nil else { throw NuExtractError.emptyInput }
        try NuExtractJSON.validateTemplate(request.template)
    }

    static func templateVariables(for request: Request) -> [String: any Sendable] {
        var variables: [String: any Sendable] = ["template": request.template, "enable_thinking": false]
        if let instructions = request.instructions?.trimmingCharacters(in: .whitespacesAndNewlines), !instructions.isEmpty {
            variables["instructions"] = instructions
        }
        return variables
    }

    static func userInput(for request: Request) -> UserInput {
        let images = request.image.map { [UserInput.Image.ciImage(CIImage(cgImage: NuExtractPage.onWhite($0)))] } ?? []
        return UserInput(chat: [.user(request.text ?? "", images: images)],
                         processing: .init(maxPixels: maxInputPixels),
                         additionalContext: templateVariables(for: request))
    }

    /// Runs one request. A cancelled task throws `CancellationError`.
    static func extract(
        _ request: Request,
        modelDirectory: URL,
        maxOutputTokens: Int = maxOutputTokens,
        holder: MemoryBudget.HolderKind = .flow,
        onToken: (@Sendable (Int) -> Void)? = nil,
        pool: ModelContainerPool = .vlm
    ) async throws -> Outcome {
        try validate(request)
        guard FileManager.default.fileExists(atPath: modelDirectory.path) else {
            throw StageError.modelNotInstalled(id: modelDirectory.lastPathComponent)
        }
        do {
            let lease = try await pool.lease(directory: modelDirectory, holder: holder)
            defer { lease.release() }
            let working = try await VLMEngine.reserveCallWorkingSet(pool: pool, modelDir: modelDirectory,
                                                                    requester: holder, kind: .extract)
            defer { pool.budget.release(working) }
            await lease.container.update { $0.configuration.eosTokenIds.formUnion(stopTokenIds) }

            return try await lease.container.perform { context in
                let input = try await context.processor.prepare(input: userInput(for: request))
                let promptTokens = input.text.tokens.size
                guard promptTokens > 1 else { throw NuExtractError.unreadableTemplate }
                guard promptTokens <= maxPromptTokens else {
                    throw NuExtractError.inputTooLong(tokens: promptTokens, limit: maxPromptTokens)
                }
                let stream = try MLXLMCommon.generateTokens(
                    input: input, parameters: GenerateParameters(maxTokens: maxOutputTokens, temperature: 0),
                    context: context)
                var tokenIds: [Int] = []
                var ended = false
                for await event in stream {
                    switch event {
                    case .token(let id):
                        onToken?(id)
                        if stopTokenIds.contains(id) { ended = true } else { tokenIds.append(id) }
                    case .info(let info):
                        if case .stop = info.stopReason { ended = true }
                    }
                }
                try Task.checkCancellation()
                guard ended else { throw NuExtractError.replyCutOff(limit: maxOutputTokens) }
                let reply = context.tokenizer.decode(tokenIds: tokenIds, skipSpecialTokens: true)
                return Outcome(json: try NuExtractJSON.validatedReply(reply), promptTokens: promptTokens,
                               generatedTokens: tokenIds.count)
            }
        } catch let error as NuExtractError {
            throw error
        } catch let error as StageError {
            throw error
        } catch let error as MemoryBudget.WaitError {
            throw error
        } catch {
            if error is CancellationError || Task.isCancelled { throw CancellationError() }
            throw StageError.engineFailure(stage: "Extraction", underlying: error)
        }
    }
}
