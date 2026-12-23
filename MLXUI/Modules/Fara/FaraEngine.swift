import CoreImage
import Foundation
import MLX
import MLXLMCommon

/// Fara1.5 4B (Microsoft, MIT): a picture of a web page and a goal in, the next step out.
///
///  * **It only answers.** Nothing here clicks, types or opens a page; `FaraBrowseModel` acts, under `FaraBrowser`'s limits.
///  * **The message is Microsoft's:** the trained system prompt, then the picture, then the goal. The chat template opens the
///    model's thinking, as their agent leaves it.
///  * **It decodes raw token ids, greedily,** and stops at the end of the turn. The configs name `<|endoftext|>` as the only
///    end token, but a turn ends with `<|im_end|>`.
///  * **It leases the shared vision pool** and reserves its working set per call, as `VLMEngine` does.
nonisolated enum FaraEngine {
    static let stopTokenIds: Set<Int> = [248_044, 248_046]
    /// Microsoft's browser window is 1440 x 900; a larger picture is scaled down to about that many pixels.
    static let maxInputPixels = 1_310_720
    static let maxPromptTokens = 8_192
    /// The model card's limit on one reply.
    static let maxOutputTokens = 2_048

    static func userInput(goal: String, image: CGImage) -> UserInput {
        UserInput(chat: [.system(FaraPrompt.system), .user(goal, images: [.ciImage(CIImage(cgImage: NuExtractPage.onWhite(image)))])],
                  processing: .init(maxPixels: maxInputPixels))
    }

    /// Several rounds: the goal with the first picture, then each answer and the picture that followed. Of an older round only the
    /// person's words stay beside the answer, as in Microsoft's agent.
    static func userInput(rounds: [FaraRound]) -> UserInput {
        var chat: [Chat.Message] = [.system(FaraPrompt.system)]
        for round in rounds {
            if let picture = round.picture {
                chat.append(.user(round.words, images: [.ciImage(CIImage(cgImage: NuExtractPage.onWhite(picture)))]))
            } else if round.isPerson {
                chat.append(.user(round.personWords))
            }
            if let reply = round.reply { chat.append(.assistant(reply)) }
        }
        return UserInput(chat: chat, processing: .init(maxPixels: maxInputPixels))
    }

    static func reply(rounds: [FaraRound], modelDirectory: URL, pool: ModelContainerPool = .vlm) async throws -> String {
        var rounds = rounds
        while true {
            do {
                let sent = rounds
                return try await run({ userInput(rounds: sent) }, modelDirectory: modelDirectory, holder: .flow, pool: pool)
            } catch FaraError.tooLong(let limit) {
                guard let index = FaraRound.oldestToDrop(rounds) else { throw FaraError.tooLong(limit: limit) }
                rounds.remove(at: index)
            }
        }
    }

    /// Answers a question from a page's text alone, with the instruction Microsoft's agent uses.
    static func answer(_ question: String, page: String, modelDirectory: URL, pool: ModelContainerPool = .vlm) async throws -> String {
        var page = page
        while true {
            do {
                let text = page
                let reply = try await run({
                    UserInput(chat: [.system("You are given the markdown content of a web page. Answer the user's question based solely on "
                                             + "this content. Be concise and extract only the relevant information."),
                                     .user("Page content:\n\(text)\n\nQuestion: \(question)")])
                }, modelDirectory: modelDirectory, holder: .flow, pool: pool)
                return (reply.components(separatedBy: "</think>").last ?? reply).trimmingCharacters(in: .whitespacesAndNewlines)
            } catch FaraError.tooLong(let limit) {
                guard page.count > 1_000 else { throw FaraError.tooLong(limit: limit) }
                page = String(page.prefix(page.count * 2 / 3))
            }
        }
    }

    static func checkedGoal(_ goal: String?) throws -> String {
        let goal = (goal ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !goal.isEmpty else { throw FaraError.noGoal }
        return goal
    }

    /// The model's whole reply to one picture. A cancelled task throws `CancellationError`.
    static func reply(goal: String, image: CGImage, modelDirectory: URL, holder: MemoryBudget.HolderKind = .flow,
                      pool: ModelContainerPool = .vlm) async throws -> String {
        let goal = try checkedGoal(goal)
        return try await run({ userInput(goal: goal, image: image) }, modelDirectory: modelDirectory, holder: holder, pool: pool)
    }

    private static func run(_ makeInput: @Sendable @escaping () -> UserInput, modelDirectory: URL, holder: MemoryBudget.HolderKind,
                            pool: ModelContainerPool) async throws -> String {
        guard FileManager.default.fileExists(atPath: modelDirectory.path) else {
            throw StageError.modelNotInstalled(id: modelDirectory.lastPathComponent)
        }
        do {
            let lease = try await pool.lease(directory: modelDirectory, holder: holder)
            defer { lease.release() }
            let working = try await VLMEngine.reserveCallWorkingSet(pool: pool, modelDir: modelDirectory,
                                                                    requester: holder, kind: .webagent)
            defer { pool.budget.release(working) }
            await lease.container.update { $0.configuration.eosTokenIds.formUnion(stopTokenIds) }

            return try await lease.container.perform { context in
                let input = try await context.processor.prepare(input: makeInput())
                guard input.text.tokens.size <= maxPromptTokens else { throw FaraError.tooLong(limit: maxPromptTokens) }
                let stream = try MLXLMCommon.generateTokens(
                    input: input, parameters: GenerateParameters(maxTokens: maxOutputTokens, temperature: 0), context: context)
                var tokenIds: [Int] = []
                var ended = false
                for await event in stream {
                    switch event {
                    case .token(let id):
                        if stopTokenIds.contains(id) { ended = true } else { tokenIds.append(id) }
                    case .info(let info):
                        if case .stop = info.stopReason { ended = true }
                    }
                }
                try Task.checkCancellation()
                guard ended else { throw FaraError.replyCutOff }
                return context.tokenizer.decode(tokenIds: tokenIds, skipSpecialTokens: false)
            }
        } catch let error as FaraError {
            throw error
        } catch let error as StageError {
            throw error
        } catch let error as MemoryBudget.WaitError {
            throw error
        } catch {
            if error is CancellationError || Task.isCancelled { throw CancellationError() }
            throw StageError.engineFailure(stage: "Fara1.5", underlying: error)
        }
    }
}
