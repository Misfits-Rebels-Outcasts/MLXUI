import CoreGraphics
import Foundation
import MLX
import MLXLMCommon
import MLXNN

nonisolated enum SVGError: LocalizedError, Equatable {
    case notInstalled
    case unreadable
    case unfinished
    case invalid
    case unsafe

    var errorDescription: String? {
        switch self {
        case .notInstalled: "This model's files are missing. Uninstall the model and install it again."
        case .unreadable: "This picture couldn't be read."
        case .unfinished: "The picture has too much detail: the drawing wasn't finished when it reached its longest length. Try a simpler picture, or crop it."
        case .invalid: "The model didn't write a drawing that can be opened. Try again with a simpler picture."
        case .unsafe: "The drawing had a script or a link to another file in it, so it was thrown away. Try again."
        }
    }
}

/// Redraws a picture as an SVG file. The model writes the file's text.
nonisolated enum SVGEngine {
    /// What the original stops at. With the picture it still fits the model's 32,768.
    static let maxTokens = 30_000
    private static let end = 1

    /// `variety` 0 always gives the same drawing. The original's advice for photos is 0.5 to 0.8.
    @concurrent
    static func draw(_ picture: CGImage, variety: Float, modelDirectory: URL, maxTokens: Int = maxTokens, progress: @Sendable (Double) -> Void = { _ in }) async throws -> String {
        let file = modelDirectory.appendingPathComponent(SVGCheckpoint.weights)
        guard FileManager.default.fileExists(atPath: file.path) else { throw SVGError.notInstalled }
        let canvas = try canvas(picture)
        let tokenizer = try await HFTokenizerLoader().load(from: modelDirectory)
        // Here and not beside the work: the model's own memory is only free once that has returned.
        defer {
            Stream.gpu.synchronize()
            Memory.clearCache()
        }
        let svg = try write(canvas, weights: file, tokenizer: tokenizer, variety: variety, maxTokens: maxTokens, progress: progress)
        return cropped(svg, width: picture.width, height: picture.height)
    }

    private static func write(_ canvas: [UInt8], weights file: URL, tokenizer: any Tokenizer, variety: Float, maxTokens: Int,
                              progress: @Sendable (Double) -> Void) throws -> String {
        let network = try SVGNetwork(weights: loadArrays(url: file))
        let side = SVGNetwork.side
        let pixels = MLXArray(canvas, [1, side, side, 4])[0..., 0..., 0..., 0 ..< 3].asType(.float32) / 127.5 - 1
        let features = try network.features(pixels)
        try MLXErrorGuard.evaluate(features)
        Memory.clearCache()
        try Task.checkCancellation()

        let embed = network.language.model.embedTokens
        let words = tokenizer.encode(text: " SVG:", addSpecialTokens: false).map(Int32.init)
        let prompt = concatenated([embed(MLXArray([Int32(0)])), features.asType(.bfloat16), embed(MLXArray(words))], axis: 0)[.newAxis]
        let cache: [KVCache] = network.language.kvHeads.map { _ in KVCacheSimple() }
        func pick(_ logits: MLXArray) -> MLXArray {
            let last = logits[0, -1].asType(.float32)
            return variety > 0 ? categorical(last / variety) : argMax(last, axis: -1)
        }
        var next = pick(network.language(nil, cache: cache, inputEmbedding: prompt))
        asyncEval(next)
        var written: [Int] = []
        while written.count < maxTokens {
            // The one after is started before this one is read, so the GPU never waits.
            let current = next
            next = pick(network.language(current.reshaped(1, 1), cache: cache))
            asyncEval(next)
            let token = Int(try MLXErrorGuard.read(current.reshaped(1).asType(.int32), as: Int32.self)[0])
            if token == end { return try checked(tokenizer.decode(tokenIds: written, skipSpecialTokens: true)) }
            written.append(token)
            if written.count.isMultiple(of: 32) {
                try Task.checkCancellation()
                progress(Double(written.count) / Double(maxTokens))
            }
            if written.count.isMultiple(of: 512) { Memory.clearCache() }
        }
        throw SVGError.unfinished
    }

    /// The picture on white in the middle of a grey square, four bytes a pixel.
    static func canvas(_ picture: CGImage) throws -> [UInt8] {
        let side = SVGNetwork.side
        guard picture.width > 0, picture.height > 0, let space = CGColorSpace(name: CGColorSpace.sRGB) else { throw SVGError.unreadable }
        let place = place(width: picture.width, height: picture.height)
        var bytes = [UInt8](repeating: 0, count: side * side * 4)
        try bytes.withUnsafeMutableBytes { buffer in
            guard let context = CGContext(data: buffer.baseAddress, width: side, height: side, bitsPerComponent: 8, bytesPerRow: side * 4, space: space,
                                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { throw SVGError.unreadable }
            context.setFillColor(CGColor(srgbRed: 127 / 255, green: 127 / 255, blue: 127 / 255, alpha: 1))
            context.fill(CGRect(x: 0, y: 0, width: side, height: side))
            context.setFillColor(CGColor(srgbRed: 1, green: 1, blue: 1, alpha: 1))
            context.fill(place)
            context.interpolationQuality = .high
            context.draw(picture, in: place)
        }
        return bytes
    }

    /// Where a picture of this size goes on the canvas.
    private static func place(width: Int, height: Int) -> CGRect {
        let side = Double(SVGNetwork.side), scale = side / Double(max(width, height))
        let w = max(1, (Double(width) * scale).rounded()), h = max(1, (Double(height) * scale).rounded())
        return CGRect(x: ((side - w) / 2).rounded(), y: ((side - h) / 2).rounded(), width: w, height: h)
    }

    /// It draws the whole square. This leaves out what was added around the picture, and gives the drawing the picture's size.
    static func cropped(_ svg: String, width: Int, height: Int) -> String {
        guard width != height, let tag = svg.range(of: "<svg[^>]*>", options: .regularExpression) else { return svg }
        let part = #"\sviewBox="0 0 ([0-9.]+) ([0-9.]+)""#
        guard let box = svg.range(of: part, options: .regularExpression, range: tag) else { return svg }
        let sides = svg[box].split(whereSeparator: { " \"".contains($0) }).suffix(2).compactMap { Double($0) }
        guard sides.count == 2, sides[0] == sides[1], sides[0] > 0 else { return svg }
        let place = place(width: width, height: height), unit = sides[0] / Double(SVGNetwork.side)
        let numbers = [place.minX, place.minY, place.width, place.height].map { String(format: "%g", (Double($0) * unit * 100).rounded() / 100) }
        var root = String(svg[tag]).replacingOccurrences(of: part, with: "", options: .regularExpression)
        root = root.replacingOccurrences(of: #"\s(width|height)="[^"]*""#, with: "", options: .regularExpression)
        root = "<svg width=\"\(width)\" height=\"\(height)\" viewBox=\"\(numbers.joined(separator: " "))\"" + root.dropFirst(4)
        return svg.replacingCharacters(in: tag, with: root)
    }

    // MARK: Checking what it wrote

    /// The drawing itself, if it is whole, opens as XML, and does nothing but draw.
    static func checked(_ text: String) throws -> String {
        guard let start = text.range(of: "<svg") else { throw SVGError.invalid }
        guard let finish = text.range(of: "</svg>", options: .backwards), finish.lowerBound > start.lowerBound else { throw SVGError.unfinished }
        var svg = String(text[start.lowerBound ..< finish.upperBound])
        // Without this other apps don't take the file for a drawing.
        if !svg.prefix(while: { $0 != ">" }).contains("xmlns=") { svg = "<svg xmlns=\"http://www.w3.org/2000/svg\"" + svg.dropFirst(4) }
        if let drawing = try opened(svg) { return drawing }
        // Now and then it closes a group it never opened, in an otherwise good drawing.
        if let drawing = try opened(withoutStrayEnds(svg)) { return drawing }
        throw SVGError.invalid
    }

    /// The same text, or nil if it can't be opened or draws nothing.
    private static func opened(_ svg: String) throws -> String? {
        let reader = SVGReader(), parser = XMLParser(data: Data(svg.utf8))
        parser.shouldResolveExternalEntities = false
        parser.delegate = reader
        let opens = parser.parse()
        guard !reader.isUnsafe else { throw SVGError.unsafe }
        return opens && reader.shapes > 0 ? svg : nil
    }

    static func withoutStrayEnds(_ svg: String) -> String {
        var open: [Substring] = [], result = "", from = svg.startIndex
        for tag in svg.matches(of: #/<!--(?s:.*?)-->|<(?<end>\/?)(?<name>[A-Za-z][\w:.\-]*)(?:"[^"]*"|'[^']*'|[^>"'])*>/#) {
            guard let name = tag.output.name else { continue }
            if tag.output.end == "/" {
                if open.last == name {
                    open.removeLast()
                } else if !open.contains(name) {
                    result += svg[from ..< tag.range.lowerBound]
                    from = tag.range.upperBound
                }
            } else if !svg[tag.range].hasSuffix("/>") {
                open.append(name)
            }
        }
        return result + svg[from...]
    }
}

private nonisolated final class SVGReader: NSObject, XMLParserDelegate {
    var isUnsafe = false, shapes = 0
    private var style: String?

    func parser(_ parser: XMLParser, didStartElement element: String, namespaceURI: String?, qualifiedName: String?, attributes: [String: String]) {
        let name = element.split(separator: ":").last.map { $0.lowercased() } ?? ""
        if ["script", "foreignobject", "iframe", "a"].contains(name) { isUnsafe = true }
        if ["path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text", "image", "use"].contains(name) { shapes += 1 }
        if name == "style" { style = "" }
        for (key, value) in attributes {
            let key = key.lowercased(), value = value.trimmingCharacters(in: .whitespaces).lowercased()
            if key.hasPrefix("on") { isUnsafe = true }
            if key == "href" || key.hasSuffix(":href") || key == "src", !value.hasPrefix("#"), !value.hasPrefix("data:image/") { isUnsafe = true }
            check(value)
        }
    }

    func parser(_ parser: XMLParser, foundCharacters string: String) { style? += string }
    func parser(_ parser: XMLParser, foundCDATA block: Data) { style? += String(decoding: block, as: UTF8.self) }

    func parser(_ parser: XMLParser, didEndElement element: String, namespaceURI: String?, qualifiedName: String?) {
        if let style { check(style.lowercased()) }
        style = nil
    }

    /// `url(#shadow)` is a part of the same drawing; anything else is another file.
    private func check(_ css: String) {
        if css.contains("@import") { isUnsafe = true }
        for part in css.components(separatedBy: "url(").dropFirst()
        where !part.trimmingCharacters(in: CharacterSet(charactersIn: " \"'")).hasPrefix("#") { isUnsafe = true }
    }
}
