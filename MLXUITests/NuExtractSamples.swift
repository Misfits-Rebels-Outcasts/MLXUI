import CoreGraphics
import CoreText
import Foundation
@testable import MLXUIKit

/// Synthetic invoices for the NuExtract3 tests, drawn or written here. Every name and number is made up.
enum NuExtractSamples {
    nonisolated static let env = ProcessInfo.processInfo.environment

    /// A folder holding one NuExtract3 MLX build. The gated suites are skipped without it.
    nonisolated static let directory: URL? = {
        guard let path = env["MLXUI_TEST_NUEXTRACT_DIR"] ?? env["TEST_RUNNER_MLXUI_TEST_NUEXTRACT_DIR"] else { return nil }
        let url = URL(fileURLWithPath: path)
        return FileManager.default.fileExists(atPath: url.appendingPathComponent("model.safetensors").path) ? url : nil
    }()
    nonisolated static var canRun: Bool { directory != nil }

    /// Prints a line and appends it to a file, because a test host's stdout doesn't always reach the xcodebuild log.
    nonisolated static func report(_ line: String) {
        print(line)
        let path = env["MLXUI_TEST_NUEXTRACT_REPORT"] ?? NSTemporaryDirectory() + "nuextract-report.txt"
        let old = (try? String(contentsOfFile: path, encoding: .utf8)) ?? ""
        try? (old + line + "\n").write(toFile: path, atomically: true, encoding: .utf8)
    }

    nonisolated static let template = """
    {"invoice_number": "verbatim-string", "invoice_date": "date", "due_date": "date", "seller": "verbatim-string", \
    "buyer": "verbatim-string", "currency": "currency", "subtotal": "number", "tax": "number", "total": "number", \
    "line_items": [{"description": "verbatim-string", "quantity": "integer", "unit_price": "number", "amount": "number"}]}
    """

    nonisolated static let items: [(String, Int, String, String)] = [
        ("Oak desk, 140 cm", 2, "389.00", "778.00"),
        ("Task chair, grey", 4, "142.50", "570.00"),
        ("LED desk lamp", 6, "31.75", "190.50"),
        ("Cable tray", 6, "12.40", "74.40"),
        ("Delivery and assembly", 1, "95.00", "95.00"),
    ]

    nonisolated static var invoiceText: String {
        var lines = ["Harbour Office Supply GmbH", "Hafenstrasse 12, 20457 Hamburg", "", "INVOICE",
                     "Invoice number: HOS-2026-00417", "Invoice date: 14 November 2026", "Due date: 14 December 2026", "",
                     "Bill to: Lindgren & Moreau Architects", "Rue du Port 8, 67000 Strasbourg", "",
                     "Description | Qty | Unit price | Amount"]
        lines += items.map { "\($0.0) | \($0.1) | \($0.2) | \($0.3)" }
        lines += ["", "Subtotal EUR 1,707.90", "VAT 19% EUR 324.50", "Total due EUR 2,032.40",
                  "Payment within 30 days to IBAN DE00 0000 0000 0000 0000 00"]
        return lines.joined(separator: "\n")
    }

    /// An A4 page at 150 dpi (1240 x 1754, over the pixel budget, so it's scaled down like a real scan). The footer is
    /// 7 pt print and carries a customer reference that appears nowhere else.
    nonisolated static func invoicePage() -> CGImage? {
        let scale = 150.0 / 72.0, width = 1240, height = 1754
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        context.scaleBy(x: scale, y: scale)
        func draw(_ text: String, _ x: Double, _ top: Double, _ size: Double, bold: Bool = false, right: Bool = false) {
            let font = CTFontCreateWithName((bold ? "Helvetica-Bold" : "Helvetica") as CFString, size, nil)
            let string = NSAttributedString(string: text, attributes: [
                NSAttributedString.Key(kCTFontAttributeName as String): font,
                NSAttributedString.Key(kCTForegroundColorAttributeName as String): CGColor(red: 0, green: 0, blue: 0, alpha: 1)])
            let line = CTLineCreateWithAttributedString(string)
            let w = CTLineGetTypographicBounds(line, nil, nil, nil)
            context.textPosition = CGPoint(x: right ? x - w : x, y: 842 - top)
            CTLineDraw(line, context)
        }
        draw("Harbour Office Supply GmbH", 50, 70, 16, bold: true)
        draw("Hafenstrasse 12, 20457 Hamburg", 50, 86, 9)
        draw("INVOICE", 545, 72, 20, bold: true, right: true)
        draw("Invoice number", 370, 130, 9); draw("HOS-2026-00417", 545, 130, 9, right: true)
        draw("Invoice date", 370, 144, 9); draw("14 November 2026", 545, 144, 9, right: true)
        draw("Due date", 370, 158, 9); draw("14 December 2026", 545, 158, 9, right: true)
        draw("Bill to", 50, 130, 9, bold: true)
        draw("Lindgren & Moreau Architects", 50, 144, 9)
        draw("Rue du Port 8, 67000 Strasbourg", 50, 158, 9)
        draw("Description", 50, 220, 9, bold: true); draw("Qty", 350, 220, 9, bold: true, right: true)
        draw("Unit price", 450, 220, 9, bold: true, right: true); draw("Amount", 545, 220, 9, bold: true, right: true)
        context.setStrokeColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
        context.stroke(CGRect(x: 50, y: 842 - 226, width: 495, height: 0.4), width: 0.5)
        var y = 244.0
        for item in items {
            draw(item.0, 50, y, 9); draw("\(item.1)", 350, y, 9, right: true)
            draw(item.2, 450, y, 9, right: true); draw(item.3, 545, y, 9, right: true)
            y += 18
        }
        for (label, value) in [("Subtotal", "EUR 1,707.90"), ("VAT 19%", "EUR 324.50"), ("Total due", "EUR 2,032.40")] {
            y += 16
            draw(label, 370, y, 10, bold: label == "Total due"); draw(value, 545, y, 10, bold: label == "Total due", right: true)
        }
        draw("Payment within 30 days to IBAN DE00 0000 0000 0000 0000 00. Customer reference LM-88213-K. Registered in Hamburg, HRB 000000.",
             50, 800, 7)
        return context.makeImage()
    }

    /// Field-by-field check of a reply to ``template``. Returns the names that are wrong, with what came back.
    nonisolated static func wrongFields(in json: String) -> [String] {
        guard let reply = try? JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any] else { return ["not JSON"] }
        var wrong: [String] = []
        func check(_ name: String, _ value: Any?, _ expected: String) {
            let got = value.map { "\($0)" } ?? "missing"
            if let number = Double(expected), let gotNumber = Double(got) {
                if abs(number - gotNumber) > 0.001 { wrong.append("\(name)=\(got)") }
            } else if got != expected { wrong.append("\(name)=\(got)") }
        }
        check("invoice_number", reply["invoice_number"], "HOS-2026-00417")
        check("invoice_date", reply["invoice_date"], "2026-11-14")
        check("due_date", reply["due_date"], "2026-12-14")
        check("seller", reply["seller"], "Harbour Office Supply GmbH")
        check("buyer", reply["buyer"], "Lindgren & Moreau Architects")
        check("currency", reply["currency"], "EUR")
        check("subtotal", reply["subtotal"], "1707.90")
        check("tax", reply["tax"], "324.50")
        check("total", reply["total"], "2032.40")
        let lines = reply["line_items"] as? [[String: Any]] ?? []
        if lines.count != items.count { wrong.append("line_items count=\(lines.count)") }
        for (index, pair) in zip(lines, items).enumerated() {
            check("line \(index + 1) description", pair.0["description"], pair.1.0)
            check("line \(index + 1) quantity", pair.0["quantity"], "\(pair.1.1)")
            check("line \(index + 1) unit_price", pair.0["unit_price"], pair.1.2)
            check("line \(index + 1) amount", pair.0["amount"], pair.1.3)
        }
        return wrong
    }
}
