import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// CH-3 — shared access to the checked-in Chronos-2 reference fixtures and to the installed checkpoint.
///
/// The real-weights suites are opt-in twice over (the `SAMAudioRealLoadTests` pattern): they need
/// `MLXUI_TEST_CHRONOS=1` **and** `MLXUI_TEST_CHRONOS_DIR` pointing at an installed copy. A stray install must
/// never start a run by itself, and a skipped suite does not count as evidence.
enum Chronos2RealLoad {
    nonisolated static let env = ProcessInfo.processInfo.environment

    nonisolated static var optedIn: Bool {
        (env["MLXUI_TEST_CHRONOS"] ?? env["TEST_RUNNER_MLXUI_TEST_CHRONOS"]) == "1"
    }

    nonisolated static var directory: URL? {
        guard let raw = env["MLXUI_TEST_CHRONOS_DIR"] ?? env["TEST_RUNNER_MLXUI_TEST_CHRONOS_DIR"] else {
            return nil
        }
        let url = URL(fileURLWithPath: raw)
        let manager = FileManager.default
        guard manager.fileExists(atPath: url.appendingPathComponent("config.json").path),
              manager.fileExists(atPath: url.appendingPathComponent("model.safetensors").path) else { return nil }
        return url
    }

    nonisolated static var canRun: Bool { optedIn && directory != nil }
}

/// The checked-in `MLXUITests/Fixtures/Chronos2` corpus (generated once by `make_chronos_golden.py`; never edited
/// to make a change pass).
///
/// `golden.json` layout: `meta` (versions, HF revision, config facts) and `cases` keyed by case name. Every tensor is
/// a node `{"shape": [Int], "file": "<name>.f32"}` — raw little-endian float32 in C order with the batch dimension
/// removed. Quantile/time tensors are flat in the shape the node states.
enum Chronos2Fixtures {
    nonisolated static var directory: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()   // MLXUITests
            .appendingPathComponent("Fixtures/Chronos2")
    }

    /// The 170 published `model.safetensors` names and shapes (header only, no weights), from `tensor-names.json`.
    nonisolated static func tensorNames() throws -> [[String: Any]] {
        let url = directory.appendingPathComponent("tensor-names-Chronos2.json")
        let object = try JSONSerialization.jsonObject(with: Data(contentsOf: url))
        let dictionary = try #require(object as? [String: Any])
        return try #require(dictionary["tensors"] as? [[String: Any]])
    }

    /// The pinned `amazon/chronos-2` `config.json`, checked in beside the fixtures (provenance recorded in README).
    nonisolated static func config() throws -> Chronos2Config {
        let url = directory.appendingPathComponent("config-Chronos2.json")
        return try Chronos2Config(data: Data(contentsOf: url))
    }

    nonisolated static func golden() throws -> [String: Any] {
        let url = directory.appendingPathComponent("chronos-golden.json")
        guard let object = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] else {
            throw Chronos2Error.badInput("golden.json is not a JSON object")
        }
        return object
    }

    nonisolated static func meta() throws -> [String: Any] {
        try #require(try golden()["meta"] as? [String: Any])
    }

    nonisolated static func caseInfo(_ name: String) throws -> [String: Any] {
        let golden = try golden()
        let cases = try #require(golden["cases"] as? [String: Any])
        return try #require(cases[name] as? [String: Any])
    }

    /// Walk into a golden.json node by keys; a key that parses as an Int indexes an array.
    nonisolated static func node(_ root: Any, _ keys: [String]) throws -> Any {
        var node: Any = root
        for key in keys {
            if let dictionary = node as? [String: Any], let next = dictionary[key] {
                node = next
            } else if let array = node as? [Any], let index = Int(key), array.indices.contains(index) {
                node = array[index]
            } else {
                throw Chronos2Error.badInput("fixture path \(keys) missing")
            }
        }
        return node
    }

    nonisolated static func shape(_ caseName: String, _ keys: [String]) throws -> [Int] {
        let node = try node(try caseInfo(caseName), keys)
        let shapeObject = (node as? [String: Any])?["shape"] ?? node
        return try #require(shapeObject as? [Int])
    }

    nonisolated static func file(for caseName: String, _ keys: [String]) throws -> String {
        let node = try node(try caseInfo(caseName), keys)
        return try #require((node as? [String: Any])?["file"] as? String)
    }

    nonisolated static func floats(_ file: String) throws -> [Float] {
        let data = try Data(contentsOf: directory.appendingPathComponent(file))
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    nonisolated static func array(_ file: String, shape: [Int]) throws -> MLXArray {
        let values = try floats(file)
        let count = shape.reduce(1, *)
        #expect(values.count == count, "\(file) has \(values.count) floats, expected \(count)")
        return MLXArray(values).reshaped(shape)
    }

    /// The reference fixture for a case's tensor, with the batch dimension re-added when the node is 2-D or more
    /// (the Swift model works on `[batch, ...]`).
    nonisolated static func array(_ caseName: String, _ keys: [String], addingBatch: Bool = false) throws -> MLXArray {
        let shape = try self.shape(caseName, keys)
        let array = try array(try file(for: caseName, keys), shape: shape)
        return addingBatch ? array.expandedDimensions(axis: 0) : array
    }

    /// A case's raw input: `context` (NaN where missing) and `mask`, both `[1, length]`.
    nonisolated static func input(_ caseName: String) throws -> (context: MLXArray, mask: MLXArray) {
        let info = try caseInfo(caseName)
        let input = try #require(info["input"] as? [String: Any])
        let contextShape = try #require((input["context"] as? [String: Any])?["shape"] as? [Int])
        let maskShape = try #require((input["mask"] as? [String: Any])?["shape"] as? [Int])
        let context = try array(
            try file(for: caseName, ["input", "context"]), shape: contextShape).reshaped([1] + contextShape)
        let mask = try array(
            try file(for: caseName, ["input", "mask"]), shape: maskShape).reshaped([1] + maskShape)
        return (context, mask)
    }

    /// Maximum absolute difference against a raw fixture, with a count guard so a shape mistake fails loudly.
    nonisolated static func maxDifference(_ array: MLXArray, file: String) throws -> Float {
        let actual = try MLXErrorGuard.read(array.asType(.float32), as: Float.self)
        let reference = try floats(file)
        guard actual.count == reference.count else {
            throw Chronos2Error.badInput("\(file): \(actual.count) values vs \(reference.count)")
        }
        return zip(actual, reference).map { abs($0 - $1) }.max() ?? .infinity
    }

    /// Append one evidence line to the test host's temporary directory, so the PR's parity numbers can be collected
    /// from a plain run (the sandboxed host cannot write the caller's folder; standard output is captured by Xcode).
    nonisolated static func record(_ line: String) {
        guard let data = (line + "\n").data(using: .utf8) else { return }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("CHRONOS-PARITY.txt")
        if let handle = try? FileHandle(forWritingTo: url) {
            handle.seekToEndOfFile()
            handle.write(data)
            try? handle.close()
        } else {
            try? data.write(to: url)
        }
    }
}
