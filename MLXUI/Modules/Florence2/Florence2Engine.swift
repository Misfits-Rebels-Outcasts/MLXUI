import CoreGraphics
import Foundation
import MLX

nonisolated enum Florence2Error: LocalizedError, Equatable {
    case notInstalled
    case unreadable

    var errorDescription: String? {
        switch self {
        case .notInstalled: "This model's files are missing. Uninstall the model and install it again."
        case .unreadable: "This picture couldn't be read."
        }
    }
}

/// One thing in a photo, and the box around it in the photo's own pixels, counted from the top left corner.
nonisolated struct DetectedObject: Sendable, Equatable {
    let label: String
    let left: Int
    let top: Int
    let right: Int
    let bottom: Int
}

/// Lists the things in a photo with their places.
nonisolated enum Florence2Engine {
    /// "Locate the objects with category name in the image.", which is what the model was trained on for this, in its own numbers.
    static let question: [Int32] = [0, 574, 22486, 5, 8720, 19, 4120, 766, 11, 5, 2274, 4, 2]
    static let begin: Int32 = 0
    static let end: Int32 = 2
    /// The 1,000 steps from one side of a photo to the other are words too.
    static let places = 50_269 ..< 51_269
    /// The longest text the decoder has places for.
    static let maxTokens = 1_023

    @concurrent
    static func detect(_ image: CGImage, modelDirectory: URL, progress: @Sendable (Double) -> Void = { _ in }) async throws -> [DetectedObject] {
        // Here and not beside the work: the model's own memory is only free once that has returned.
        defer {
            Stream.gpu.synchronize()
            MLX.Memory.clearCache()
        }
        return try run(image, modelDirectory: modelDirectory, progress: progress)
    }

    private static func run(_ image: CGImage, modelDirectory: URL, progress: (Double) -> Void) throws -> [DetectedObject] {
        let file = modelDirectory.appendingPathComponent(Florence2Checkpoint.weights)
        guard FileManager.default.fileExists(atPath: file.path) else { throw Florence2Error.notInstalled }
        let words = try Florence2Words(contentsOf: modelDirectory.appendingPathComponent(Florence2Checkpoint.tokenizer))
        let network = Florence2Network(weights: try loadArrays(url: file).mapValues { $0.asType(.float32) })
        progress(0.1)
        try Task.checkCancellation()
        let read = try network.read(picture: try network.see(try picture(image)), question: question)
        read.eval()
        progress(0.5)
        var memory = try network.memory(of: read), token = end, written: [Int32] = []
        while written.count < maxTokens {
            try Task.checkCancellation()
            let scores = try network.next(token, &memory)
            // The first word is always the same.
            token = written.isEmpty ? begin : try best(scores, not: repeats(after: written))
            if written.isEmpty { eval(memory.arrays) }
            if token == end { break }
            written.append(token)
        }
        progress(1)
        return objects(written, width: image.width, height: image.height, words: words.text)
    }

    private static func best(_ scores: MLXArray, not barred: [Int32]) throws -> Int32 {
        var scores = scores
        if !barred.isEmpty { scores[MLXArray(barred)] = MLXArray(-Float.infinity) }
        return try MLXErrorGuard.read(argMax(scores, axis: -1).asType(.int32).reshaped(-1), as: Int32.self)[0]
    }

    /// No three words may come twice in the same order, as in the model's own settings. This is what keeps a crowded photo from looping.
    static func repeats(after written: [Int32]) -> [Int32] {
        guard written.count > 2 else { return [] }
        let last = written.suffix(2)
        return (0 ..< written.count - 2).filter { written[$0 ..< $0 + 2].elementsEqual(last) }.map { written[$0 + 2] }
    }

    static func picture(_ image: CGImage) throws -> MLXArray {
        let side = Florence2Network.side
        let bytes = try RealESRGANEngine.pixels(image, width: side, height: side, over: 1)
        let colours = MLXArray(bytes, [1, side, side, 4])[0..., 0..., 0..., 0 ..< 3].asType(.float32) / 255
        return (colours - MLXArray([0.485, 0.456, 0.406] as [Float])) / MLXArray([0.229, 0.224, 0.225] as [Float])
    }

    /// The text is a name and four places, left, top, right and bottom. Four more places without a name are one more of the same thing.
    static func objects(_ written: [Int32], width: Int, height: Int, words: ([Int32]) -> String) -> [DetectedObject] {
        var found: [DetectedObject] = [], name: [Int32] = [], label = "", box: [Int] = []
        for token in written where token != begin && token != end {
            guard places.contains(Int(token)) else {
                box = []
                name.append(token)
                continue
            }
            if !name.isEmpty {
                label = words(name).split(whereSeparator: \.isWhitespace).joined(separator: " ")
                name = []
            }
            box.append(Int(token) - places.lowerBound)
            guard box.count == 4 else { continue }
            func pixel(_ step: Int, of length: Int) -> Int { Int(((Double(step) + 0.5) * Double(length) / Double(places.count)).rounded()) }
            let object = DetectedObject(label: label, left: pixel(box[0], of: width), top: pixel(box[1], of: height),
                                        right: pixel(box[2], of: width), bottom: pixel(box[3], of: height))
            if !label.isEmpty, object.right > object.left, object.bottom > object.top, !found.contains(object) { found.append(object) }
            box = []
        }
        return found
    }
}

/// The model's word list, only from numbers to text.
nonisolated struct Florence2Words {
    private struct File: Decodable {
        struct Model: Decodable { let vocab: [String: Int32] }
        let model: Model
    }

    private let pieces: [Int32: String]

    init(contentsOf url: URL) throws {
        guard let data = try? Data(contentsOf: url) else { throw Florence2Error.notInstalled }
        pieces = Dictionary(try JSONDecoder().decode(File.self, from: data).model.vocab.map { ($1, $0) }, uniquingKeysWith: { first, _ in first })
    }

    func text(_ tokens: [Int32]) -> String {
        String(decoding: tokens.flatMap { pieces[$0] ?? "" }.compactMap { Self.bytes[$0] }, as: UTF8.self)
    }

    /// The list writes every byte as one letter one can see: those that already are stay, the others follow from 256 on.
    private static let bytes: [Character: UInt8] = {
        var table: [Character: UInt8] = [:], extra: UInt32 = 256
        for byte in UInt8.min ... UInt8.max {
            let isSeen = (33 ... 126).contains(byte) || (161 ... 172).contains(byte) || byte >= 174
            if let letter = UnicodeScalar(isSeen ? UInt32(byte) : extra) { table[Character(letter)] = byte }
            if !isSeen { extra += 1 }
        }
        return table
    }()
}

/// The list as text, and the table the `Detect Objects` row gives.
nonisolated enum DetectedObjects {
    static let columns = ["object", "left", "top", "right", "bottom"]

    static func csv(_ objects: [DetectedObject]) -> String {
        ([columns.joined(separator: ",")] + objects.map {
            "\"\($0.label.replacingOccurrences(of: "\"", with: "\"\""))\",\($0.left),\($0.top),\($0.right),\($0.bottom)"
        }).joined(separator: "\n") + "\n"
    }

    /// What `csv` wrote, read back. The numbers are the last four of a line, so a comma in a name does no harm.
    static func parse(_ csv: String) throws -> [DetectedObject] {
        let lines = csv.split(whereSeparator: \.isNewline)
        guard let first = lines.first, first == columns.joined(separator: ",") else { throw BadList() }
        return try lines.dropFirst().map { line in
            let parts = line.split(separator: ",", omittingEmptySubsequences: false), numbers = parts.suffix(4).compactMap { Int($0) }
            guard parts.count > 4, numbers.count == 4 else { throw BadList() }
            let name = parts.dropLast(4).joined(separator: ",").dropFirst().dropLast().replacingOccurrences(of: "\"\"", with: "\"")
            return DetectedObject(label: name, left: numbers[0], top: numbers[1], right: numbers[2], bottom: numbers[3])
        }
    }

    struct BadList: Error {}

    /// The table rows of the `Detect Objects` row.
    static func rows(_ objects: [DetectedObject]) -> [[Any?]] { objects.map { [$0.label, $0.left, $0.top, $0.right, $0.bottom] } }

    /// How many of each: "cat × 2, picnic basket × 1".
    static func summary(_ objects: [DetectedObject]) -> String {
        var order: [String] = [], counts: [String: Int] = [:]
        for object in objects {
            if counts[object.label] == nil { order.append(object.label) }
            counts[object.label, default: 0] += 1
        }
        return order.map { "\($0) × \(counts[$0] ?? 0)" }.joined(separator: ", ")
    }
}
