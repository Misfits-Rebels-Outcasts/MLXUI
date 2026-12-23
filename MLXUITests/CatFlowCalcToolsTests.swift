import Testing
import Foundation
import CoreGraphics
@testable import MLXUIKit

/// CFM-R12-7 group a — the data tools: `Calculate` pinned against the Python's 44-case calc
/// golden, `Compare` (deterministic branch), `Range` (literal sequence), `Chart` (table →
/// image).
struct CatFlowCalcToolsTests {

    private func makeWorkspace() throws -> (FlowWorkspace, URL) {
        let base = FileManager.default.temporaryDirectory
            .appendingPathComponent("catflow-calc-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        return (FlowWorkspace(root: base.appendingPathComponent("flows")), base)
    }

    private func teardown(_ base: URL) {
        try? FileManager.default.removeItem(at: base)
    }

    /// `calc_golden.json` — the Python's 44 cases, byte-for-byte.
    @Test func calculateMatchesThePythonGolden() throws {
        let filePath = #filePath
        let url = URL(fileURLWithPath: filePath)
        var dir = url.deletingLastPathComponent()
        while dir.lastPathComponent != "MLXUITests" { dir = dir.deletingLastPathComponent() }
        let goldenURL = dir.deletingLastPathComponent()
            .appendingPathComponent("Fixtures/CatFlow/tools/calc_golden.json")
        let cases = try JSONDecoder().decode([CalcGolden].self, from: Data(contentsOf: goldenURL))
        var mismatches: [String] = []
        for c in cases {
            let got: String
            do {
                got = CalcEngine.formatNumber(try CalcEngine.evaluate(c.expr))
            } catch CalcEngine.CalcError.message(let message) {
                got = message
            } catch {
                got = "unexpected: \(error)"
            }
            if got != c.expected { mismatches.append("'\(c.expr)': got '\(got)' expected '\(c.expected)'") }
        }
        #expect(mismatches.isEmpty, "calc golden mismatches: \(mismatches.joined(separator: "; "))")
    }

    private struct CalcGolden: Decodable {
        let expr: String
        let expected: String
    }

    /// CFM-R12-FIX-8 — the four parity cases the golden doesn't cover.
    @Test func fix8ParityCases() {
        func run(_ expr: String) -> String {
            do { return CalcEngine.formatNumber(try CalcEngine.evaluate(expr)) }
            catch CalcEngine.CalcError.message(let m) { return m }
            catch { return "unexpected: \(error)" }
        }
        #expect(run("-7 % 3") == "2")                       // a: floored modulo
        #expect(run("2 ^ 100") == "1267650600228229401496703205376")   // b: no crash, exact
        #expect(run("round(2.675, 2)") == "2.67")           // d: banker's on the exact value
        #expect(run("round(0.1234565, 6)") == "0.123456")   // c: half-even
        #expect(run("0 ^ -1") == "division by zero")
    }

    @Test func calculateToolReturnsErrorsAsText() async throws {
        let (ws, base) = try makeWorkspace()
        defer { teardown(base) }
        let tool = CalculateTool(workspace: ws, flowID: "f", settings: "")
        let out = try await tool.run(Asset(items: [Item(kind: .text, value: "1 / 0", path: nil, sourceText: nil)])) { _ in }
        #expect(out.items.first?.value == "division by zero")
    }

    @Test func compareFiresTheDeclaredTag() throws {
        // The gallery quotes the comparator ("Compare  \"> 50\"; tags: escalate, normal"),
        // so the whole criterion is the first bare token.
        let row = Row(id: UUID(), task: "Compare", settings: "\"> 100\"", clause: .decide(edges: [
            ClauseEdge(tag: "over", target: .done),
            ClauseEdge(tag: "under", target: .done),
        ]))
        let input = Asset(items: [Item(kind: .text, value: "150", path: nil, sourceText: nil)])
        let result = try CompareTool.run(row: row, inputs: [input], path: "1")
        #expect(result.firedTag == "over")
        let under = try CompareTool.run(row: row, inputs: [Asset(items: [Item(kind: .text, value: "50", path: nil, sourceText: nil)])], path: "1")
        #expect(under.firedTag == "under")
    }

    @Test func rangeProducesTheLiteralSequence() async throws {
        let (ws, base) = try makeWorkspace()
        defer { teardown(base) }
        let tool = RangeTool(workspace: ws, flowID: "f", settings: "0..3")
        let out = try await tool.run(Asset(items: [])) { _ in }
        #expect(out.items.map { $0.value } == ["0", "1", "2", "3"])
        let stepped = RangeTool(workspace: ws, flowID: "f", settings: "1..7; step=2")
        let out2 = try await stepped.run(Asset(items: [])) { _ in }
        #expect(out2.items.map { $0.value } == ["1", "3", "5", "7"])
    }

    @Test func chartRendersAnImageFromTheTable() async throws {
        let (ws, base) = try makeWorkspace()
        defer { teardown(base) }
        let flowDir = ws.directory(for: "f")
        try FileManager.default.createDirectory(at: flowDir, withIntermediateDirectories: true)
        let table = flowDir.appendingPathComponent("sales.table")
        try TableTool.writeTable(columns: ["month", "sales"],
                                 rows: [["Jan", "10"], ["Feb", "25"], ["Mar", "18"]],
                                 to: table)
        let tool = ChartTool(workspace: ws, flowID: "f", settings: "x=month; y=sales; kind=bar")
        let out = try await tool.run(Asset(items: [Item(kind: .table, value: nil, path: table, sourceText: nil)])) { _ in }
        let item = try out.items.first ?? { throw FlowError.stageFailure(row: "Chart", message: "no item") }()
        #expect(item.kind == .image)
        let path = try item.path ?? { throw FlowError.stageFailure(row: "Chart", message: "no path") }()
        let data = try Data(contentsOf: path)
        let cg = ImageLoader.decodedCGImage(from: data)
        #expect(cg != nil)
        #expect(cg?.width ?? 0 > 100)
    }

    /// The chart reads the right way up, with its labels drawn: checked on the pixels, because a PNG of the
    /// right size passed while flow 18's bars hung from the top with no text.
    @Test func chartBarsStandOnTheBaselineAndTheLabelsAreDrawn() throws {
        let px = ChartPixels(try ChartTool.render(xs: ["a", "b"], ys: [1, 4], kind: "bar", xLabel: "month", yLabel: "sales"))
        // The plot is x 60..<740 and y 60..<340 from the top; each bar is centred in its half.
        let low = (60..<340).filter { px.isBlue(230, $0) }, high = (60..<340).filter { px.isBlue(570, $0) }
        #expect(high.count > low.count * 3, "4 is drawn taller than 1")
        #expect((low.last ?? 0) > 330 && (high.last ?? 0) > 330, "both bars stand on the bottom edge")
        #expect((low.first ?? 0) > 250, "the short bar stays near the bottom")
        #expect(px.hasInk(x: 0..<56, y: 50..<350), "value labels, left of the plot")
        #expect(px.hasInk(x: 210..<250, y: 344..<360), "the first bar's label, under it")
        #expect(px.hasInk(x: 550..<590, y: 344..<360), "the second bar's label, under it")
        #expect(px.hasInk(x: 380..<420, y: 368..<386), "the x column's name")
        #expect(px.hasInk(x: 60..<100, y: 36..<54), "the y column's name")
    }

    @Test func chartLineJoinsEveryPoint() throws {
        let px = ChartPixels(try ChartTool.render(xs: ["a", "b", "c", "d", "e"], ys: [1, 3, 2, 4, 5], kind: "line",
                                                  xLabel: "x", yLabel: "y"))
        let gaps = (64..<736).filter { x in !(60..<341).contains { px.isRed(x, $0) } }
        #expect(gaps.isEmpty, "the line is broken at \(gaps.count) columns")
    }

    /// CFM-R12-FIX-11: `Range step=+2` is refused (Python's `_RE_INT`).
    @Test func rangeRefusesPlusSignStep() async throws {
        let (ws, base) = try makeWorkspace()
        defer { teardown(base) }
        let tool = RangeTool(workspace: ws, flowID: "f", settings: "0..3; step=+1")
        await #expect(throws: (any Error).self) {
            _ = try await tool.run(Asset(items: [])) { _ in }
        }
    }

}

/// The rendered chart's pixels, indexed from the top left.
nonisolated private struct ChartPixels: CustomTestStringConvertible {
    /// Keeps a failure from printing every byte.
    var testDescription: String { "chart pixels" }

    private let bytes: [UInt8]
    private let width: Int

    init(_ image: CGImage) {
        width = image.width
        var data = [UInt8](repeating: 0, count: image.width * image.height * 4)
        data.withUnsafeMutableBytes { raw in
            let ctx = CGContext(data: raw.baseAddress, width: image.width, height: image.height, bitsPerComponent: 8,
                                bytesPerRow: image.width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
            ctx?.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        }
        bytes = data
    }

    private func rgb(_ x: Int, _ y: Int) -> (r: Int, g: Int, b: Int) {
        let i = (y * width + x) * 4
        return (Int(bytes[i]), Int(bytes[i + 1]), Int(bytes[i + 2]))
    }

    func isBlue(_ x: Int, _ y: Int) -> Bool { let p = rgb(x, y); return p.b > p.r + 60 }
    func isRed(_ x: Int, _ y: Int) -> Bool { let p = rgb(x, y); return p.r > p.b + 60 }
    func hasInk(x: Range<Int>, y: Range<Int>) -> Bool { y.contains { row in x.contains { rgb($0, row).r < 200 } } }
}
