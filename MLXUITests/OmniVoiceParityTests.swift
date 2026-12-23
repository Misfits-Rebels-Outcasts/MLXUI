import Foundation
import MLX
import MLXAudioTTS
import MLXNN
import Testing
@testable import MLXUIKit

/// Recorded by `Fixtures/OmniVoice/make_omnivoice_golden.py` (mlx-audio 0.4.4) with the random parts switched off.
nonisolated struct OmniVoiceGolden: Decodable, Sendable {
    struct Case: Decodable, Sendable {
        let name: String, text: String
        let language: String?, instruct: String?, refText: String?
        let usesClip: Bool
        let codes: [[Int]]
        let samples: Int
        let rms: Float
    }
    let revision: String
    let clipCodes: [[Int]]
    let cases: [Case]

    static func load() throws -> OmniVoiceGolden {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/OmniVoice/omnivoice-golden.json")
        return try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
    }

    /// The real files, from `TEST_RUNNER_MLXUI_TEST_OMNIVOICE_DIR`. Tests that need them are skipped without it.
    static let checkpoint = ProcessInfo.processInfo.environment["MLXUI_TEST_OMNIVOICE_DIR"].map { URL(fileURLWithPath: $0) }

    /// Three seconds of a gliding harmonic tone, the same formula as in the script.
    static var clip: [Float] {
        (0 ..< 72_000).map { index in
            let t = Double(index) / 24_000
            let tone = (1 ... 7).reduce(0.0) { $0 + sin(2 * .pi * Double($1) * (140 * t + 10 * t * t)) / Double($1) }
            return Float(tone * 0.1 * (0.6 + 0.4 * sin(2 * .pi * 3 * t)))
        }
    }

    static func agreement(_ a: [[Int]], _ b: [[Int]]) -> Double {
        guard a.count == b.count, zip(a, b).allSatisfy({ $0.count == $1.count }) else { return 0 }
        let pairs = zip(a.joined(), b.joined())
        return Double(pairs.filter { $0 == $1 }.count) / Double(max(1, a.joined().count))
    }
}

@Suite(.serialized, .enabled(if: OmniVoiceGolden.checkpoint != nil, "needs the real checkpoint"))
struct OmniVoiceParityTests {
    @Test func theCodesMatchThePythonPort() async throws {
        let golden = try OmniVoiceGolden.load()
        #expect(golden.revision == OmniVoiceCheckpoint.revision)
        let folder = try #require(OmniVoiceGolden.checkpoint)
        let lines: [(String, Double, Int, Int, Float, Float)] = try await MLXAudioThread.run {
            let model = try await OmniVoiceRunner.load(directory: folder)
            // float32 throughout, as in the script: bfloat16 near-ties round differently in each MLX version.
            model.update(parameters: model.parameters().mapValues { $0.dtype == .bfloat16 ? $0.asType(.float32) : $0 })
            func rows(_ codes: MLXArray) throws -> [[Int]] {
                try MLXErrorGuard.readRows(codes.asType(.int32), as: Int32.self).map { $0.map(Int.init) }
            }
            let clip = try model.encodeReference(OmniVoiceGolden.clip)
            for (index, pair) in zip(try rows(clip), golden.clipCodes).enumerated() {
                print("OMNIVOICE-PARITY|clip codebook \(index)|\(OmniVoiceGolden.agreement([pair.0], [pair.1]))")
            }
            var out = [("clip", OmniVoiceGolden.agreement(try rows(clip), golden.clipCodes), 0, 0, Float(0), Float(0))]
            var parameters = OmniVoiceGenerateParameters(numStep: 8, positionTemperature: 0)
            parameters.classTemperature = 0
            // The recorded clip codes, so a difference in the encoder can't hide one in the generator.
            let recorded = MLXArray(golden.clipCodes.joined().map(Int32.init), [golden.clipCodes.count, golden.clipCodes[0].count])
            for item in golden.cases {
                // The Python port ignores the clip's pace, so its length is given here.
                parameters.duration = item.usesClip ? (Float(item.codes[0].count) - 0.5) / 25 : nil
                let codes = try model.generateCodes(text: item.text, instruct: item.instruct,
                                                    refAudioTokens: item.usesClip ? recorded : nil, refText: item.refText,
                                                    language: item.language, ovParameters: parameters)
                let reference = MLXArray(item.codes.joined().map(Int32.init), [item.codes.count, item.codes[0].count])
                let audio = try MLXErrorGuard.read(try model.decode(reference), as: Float.self)
                let rms = (audio.reduce(Float(0)) { $0 + $1 * $1 } / Float(max(1, audio.count))).squareRoot()
                out.append((item.name, OmniVoiceGolden.agreement(try rows(codes), item.codes), audio.count, item.samples, rms, item.rms))
            }
            return out
        }
        for (name, agreement, count, expected, rms, expectedRMS) in lines {
            print("OMNIVOICE-PARITY|\(name)|codes \(agreement)|samples \(count)/\(expected)|rms \(rms)/\(expectedRMS)")
            // The clip encoder picks among near-ties: noise of 0.00001, below what 16-bit audio can hold, changes 25% of
            // these codes within the Python port itself. Swift and Python differ by 10%. The generator has no such limit.
            #expect(agreement >= (name == "clip" ? 0.85 : 0.98), "\(name): \(agreement)")
            #expect(count == expected, "\(name)")
            #expect(abs(rms - expectedRMS) <= 0.01 * max(expectedRMS, 0.001), "\(name)")
        }
    }

    @Test func speechFollowsTheClipsPace() async throws {
        let folder = try #require(OmniVoiceGolden.checkpoint)
        let text = String(repeating: "The reading room is on the second floor. ", count: 5)
        let frames: [Int] = try await MLXAudioThread.run {
            let model = try await OmniVoiceRunner.load(directory: folder)
            return [nil, 250, 300, 2_500, 25].map {
                model.estimateTargetTokens(text: text, speed: 1, duration: nil, refText: $0 == nil ? nil : text, refFrames: $0)
            }
        }
        #expect((249 ... 250).contains(frames[1]) && (299 ... 300).contains(frames[2]), "\(frames)")
        #expect(frames[3] < frames[0] * 2 && frames[4] > frames[0] / 2, "a clip full of pauses, or an impossible pace: \(frames)")
    }

    /// 20 seconds of real codes: windows of 5 seconds must give the samples of one long pass.
    @Test func decodingInWindowsChangesNothing() async throws {
        let golden = try OmniVoiceGolden.load()
        let folder = try #require(OmniVoiceGolden.checkpoint)
        let (count, worst): (Int, Float) = try await MLXAudioThread.run {
            let model = try await OmniVoiceRunner.load(directory: folder)
            let codes = MLX.concatenated(golden.cases.map { item in
                MLXArray(item.codes.joined().map(Int32.init), [item.codes.count, item.codes[0].count])
            }, axis: 1)
            let whole = try MLXErrorGuard.read(try model.decode(codes), as: Float.self)
            let windowed = try OmniVoiceEngine.decode(codes, model: model)
            guard whole.count == windowed.count else { return (-1, 1) }
            return (windowed.count, zip(whole, windowed).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) })
        }
        print("OMNIVOICE-WINDOWS|samples \(count)|largest difference \(worst)")
        #expect(count == golden.cases.reduce(0) { $0 + $1.samples })
        #expect(worst < 1e-3)
    }

    /// Run from the main actor on purpose: the arrays must stay on the audio thread.
    @MainActor @Test func theSameSeedGivesTheSameSound() async throws {
        let folder = try #require(OmniVoiceGolden.checkpoint)
        var request = OmniVoiceRequest(text: "The same seed gives the same sound.", language: "en", seed: 7)
        let first = try await OmniVoiceEngine.synthesize(request, modelDirectory: folder)
        let second = try await OmniVoiceEngine.synthesize(request, modelDirectory: folder)
        #expect(first == second)
        #expect(first.sampleRate == 24_000)
        request.seed = 8
        #expect(try await OmniVoiceEngine.synthesize(request, modelDirectory: folder) != first)
    }
}
