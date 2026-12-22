import Testing
import Foundation
@testable import MLXUIKit

// PA-1 — the `generation_config.json` reader.

struct ModelGenerationDefaultsTests {
    private func parse(_ json: String) -> ModelGenerationDefaults {
        ModelGenerationDefaults.parse(Data(json.utf8))
    }

    @Test func absentFileIsAllNil() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("pa1-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(ModelGenerationDefaults.load(directory: dir) == ModelGenerationDefaults())
        #expect(ModelGenerationDefaults.parse(nil) == ModelGenerationDefaults())
        #expect(parse("not json") == ModelGenerationDefaults())
    }

    @Test func loadReadsTheFileFromDisk() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("pa1-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(#"{"top_p": 0.8}"#.utf8).write(to: dir.appendingPathComponent("generation_config.json"))
        #expect(ModelGenerationDefaults.load(directory: dir).topP == 0.8)
    }

    @Test func emptyObjectIsAllNil() {
        #expect(parse("{}") == ModelGenerationDefaults())
    }

    @Test func partialFile() {
        let d = parse(#"{"top_p": 0.9}"#)
        #expect(d == ModelGenerationDefaults(topP: 0.9))
    }

    @Test func fullQwen3StyleFile() {
        let d = parse(#"{"do_sample": true, "temperature": 0.6, "top_k": 20, "top_p": 0.95, "max_length": 40960}"#)
        #expect(d == ModelGenerationDefaults(temperature: 0.6, topP: 0.95, topK: 20))
    }

    @Test func outOfRangeValuesAreClamped() {
        let d = parse(#"{"top_p": 1.7, "temperature": -1, "top_k": 9999, "repetition_penalty": 0.3, "min_p": 4}"#)
        #expect(d.topP == 1)
        #expect(d.temperature == 0)
        #expect(d.topK == 200)
        #expect(d.repetitionPenalty == 1)
        #expect(d.minP == 1)
        #expect(parse(#"{"top_p": 0, "temperature": 9, "top_k": -3}"#)
            == ModelGenerationDefaults(temperature: 2, topP: 0.01, topK: 0))
    }

    @Test func nonNumbersAreIgnored() {
        let json = #"{"temperature": "0.6", "top_p": true, "top_k": false, "min_p": null, "repetition_penalty": [1.1], "max_new_tokens": {"a": 1}}"#
        #expect(parse(json) == ModelGenerationDefaults())
        // JSON has no NaN; an overflowing literal reads as infinite and is refused.
        #expect(parse(#"{"temperature": 1e999}"#).temperature == nil)
        #expect(parse(#"{"temperature": NaN}"#) == ModelGenerationDefaults())
    }

    @Test func tinyTemperatureMeansGreedy() {
        #expect(parse(#"{"temperature": 1e-06}"#).temperature == 0)
        #expect(parse(#"{"temperature": 0.01}"#).temperature == 0.01)
    }

    @Test func maxLengthIsIgnoredAndMaxNewTokensRead() {
        #expect(parse(#"{"max_length": 40960}"#).maxTokens == nil)
        #expect(parse(#"{"max_length": 40960, "max_new_tokens": 8192}"#).maxTokens == 8192)
        #expect(parse(#"{"max_new_tokens": 999999}"#).maxTokens == 32768)
    }

    @Test func doSampleIsIgnored() {
        #expect(parse(#"{"do_sample": false}"#) == ModelGenerationDefaults())
    }
}
