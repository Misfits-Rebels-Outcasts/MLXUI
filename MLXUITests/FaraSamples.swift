import CoreGraphics
import CoreText
import Foundation
@testable import MLXUIKit

/// Made-up web pages for the Fara1.5 tests, drawn here at its usual window size, with every control's place known.
nonisolated struct FaraPage {
    let image: CGImage
    /// Each control's box as shares of the page, from the top left.
    let controls: [String: CGRect]

    func contains(_ point: FaraStep.Point?, in control: String) -> Bool {
        guard let point, let box = controls[control] else { return false }
        return box.contains(CGPoint(x: point.x, y: point.y))
    }

    private enum Look { case text(CGFloat), field, button }

    private static func draw(_ width: Int, _ height: Int, _ items: [(String, CGRect, Look)]) -> FaraPage? {
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        let size = CGSize(width: width, height: height)
        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(origin: .zero, size: size))
        var controls: [String: CGRect] = [:]
        for (label, box, look) in items {
            let flipped = CGRect(x: box.minX, y: size.height - box.maxY, width: box.width, height: box.height)
            var ink = CGColor(red: 0.1, green: 0.1, blue: 0.15, alpha: 1), points: CGFloat = 20
            switch look {
            case .text(let size): points = size
            case .field:
                context.setStrokeColor(CGColor(red: 0.6, green: 0.6, blue: 0.65, alpha: 1))
                context.stroke(flipped, width: 2)
                ink = CGColor(red: 0.55, green: 0.55, blue: 0.6, alpha: 1)
            case .button:
                context.setFillColor(CGColor(red: 0.1, green: 0.35, blue: 0.8, alpha: 1))
                context.fill(flipped)
                ink = CGColor(red: 1, green: 1, blue: 1, alpha: 1)
            }
            let font = CTFontCreateWithName("Helvetica" as CFString, points, nil)
            let line = CTLineCreateWithAttributedString(NSAttributedString(string: label, attributes: [
                NSAttributedString.Key(kCTFontAttributeName as String): font,
                NSAttributedString.Key(kCTForegroundColorAttributeName as String): ink]))
            context.textPosition = CGPoint(x: flipped.minX + 14, y: flipped.midY - points * 0.35)
            CTLineDraw(line, context)
            controls[label] = CGRect(x: box.minX / size.width, y: box.minY / size.height,
                                     width: box.width / size.width, height: box.height / size.height)
        }
        return context.makeImage().map { FaraPage(image: $0, controls: controls) }
    }

    static func shop(scale: Int = 1) -> FaraPage? {
        let s = CGFloat(scale)
        func box(_ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat) -> CGRect { CGRect(x: x * s, y: y * s, width: w * s, height: h * s) }
        return draw(1440 * scale, 900 * scale, [
            ("Harbour Mugs", box(40, 20, 300, 50), .text(30 * s)),
            ("Search products", box(420, 24, 560, 48), .field),
            ("Sign in", box(1100, 24, 120, 48), .button),
            ("Cart (0)", box(1250, 24, 140, 48), .button),
            ("Blue stoneware mug, 350 ml", box(60, 160, 600, 40), .text(26 * s)),
            ("EUR 14.50. In stock. Dishwasher safe.", box(60, 210, 600, 40), .text(20 * s)),
            ("Add blue mug to cart", box(60, 270, 280, 56), .button),
            ("Green enamel mug, 300 ml", box(60, 420, 600, 40), .text(26 * s)),
            ("EUR 11.00. In stock.", box(60, 470, 600, 40), .text(20 * s)),
            ("Add green mug to cart", box(60, 530, 280, 56), .button),
            ("Delivery and returns", box(60, 780, 280, 40), .text(18 * s)),
        ])
    }

    static func booking() -> FaraPage? {
        draw(1440, 900, [
            ("Table booking", CGRect(x: 60, y: 40, width: 500, height: 50), .text(32)),
            ("Date: Friday 8 January. Time: 19:00. Guests: 2.", CGRect(x: 60, y: 120, width: 800, height: 40), .text(20)),
            ("Your full name (required)", CGRect(x: 60, y: 220, width: 600, height: 52), .field),
            ("Your phone number (required)", CGRect(x: 60, y: 300, width: 600, height: 52), .field),
            ("Confirm booking", CGRect(x: 60, y: 400, width: 260, height: 56), .button),
        ])
    }
}
