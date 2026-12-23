import CoreGraphics
import Foundation

/// The errors Fara1.5 raises, each one plain sentence a person can act on.
nonisolated enum FaraError: Error, LocalizedError, Equatable {
    case noGoal
    case tooLong(limit: Int)
    case replyCutOff
    case noAction
    case unknownAction(String)
    case incompleteAction(String)
    case noSite
    case pageDidNotOpen(String)
    case pageFailed
    case noPicture
    case goingInCircles

    var errorDescription: String? {
        switch self {
        case .noGoal: "Say what you want to get done on this page."
        case .tooLong(let limit): "That goal is too long. Keep it, with the picture, under \(limit) tokens."
        case .replyCutOff: "The model kept thinking and never chose a step. Try a shorter, more specific goal."
        case .noAction: "The model didn't choose a step. Try saying the goal another way."
        case .unknownAction(let name): "The model chose a step this app doesn't know (\(name)). Try again."
        case .incompleteAction(let name): "The model chose a step but left out a part of it (\(name)). Try again."
        case .noSite: "List at least one site it may open, such as example.com."
        case .pageDidNotOpen(let reason): "The first page didn't open. \(reason)"
        case .pageFailed: "The page stopped answering. Start again, or try another page."
        case .noPicture: "The page couldn't be captured. Start again, or try another page."
        case .goingInCircles: "The model kept repeating the same step, so it was stopped. Try saying the goal another way."
        }
    }
}

/// One step Fara1.5 suggests: what it was thinking, what to do, and where. Reading a reply does nothing to any page.
nonisolated struct FaraStep: Sendable, Equatable {
    /// A place on the picture: 0 to 1 from the left and from the top.
    struct Point: Sendable, Equatable {
        let x: Double, y: Double
    }

    enum Action: Sendable, Equatable {
        case click(Point), doubleClick(Point), tripleClick(Point), rightClick(Point)
        case move(Point), drag(to: Point)
        case type(String)
        case press([String])
        /// How far, as a share of the page's visible height or width. Positive is up or left, as the model writes it.
        case scroll(Double), scrollSideways(Double)
        case open(String)
        case goBack
        case search(String)
        case readPage(question: String)
        case remember(String)
        case ask(String)
        case wait(seconds: Double)
        case finish(answer: String)
    }

    let thoughts: String
    let action: Action

    init(thoughts: String, action: Action) {
        self.thoughts = thoughts
        self.action = action
    }

    /// Reads the model's reply: its thinking, then one `<tool_call>` holding JSON. Only the first call counts, as in
    /// Microsoft's own agent. Anything missing or out of range is an error, never a guess.
    init(reply: String) throws {
        guard let open = reply.range(of: "<tool_call>") else { throw FaraError.noAction }
        let rest = reply[open.upperBound...]
        let body = rest.range(of: "</tool_call>").map { rest[..<$0.lowerBound] } ?? rest
        guard let call = try? JSONSerialization.jsonObject(with: Data(body.utf8)) as? [String: Any],
              let arguments = call["arguments"] as? [String: Any],
              let name = arguments["action"] as? String else { throw FaraError.noAction }
        thoughts = reply[..<open.lowerBound]
            .replacingOccurrences(of: "<think>", with: "").replacingOccurrences(of: "</think>", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        action = try Self.action(named: name, arguments)
    }

    private static func action(named name: String, _ arguments: [String: Any]) throws -> Action {
        func text(_ key: String) throws -> String {
            guard let value = arguments[key] as? String else { throw FaraError.incompleteAction(name) }
            return value
        }
        func number(_ key: String) throws -> Double {
            guard let value = (arguments[key] as? NSNumber)?.doubleValue, value.isFinite else { throw FaraError.incompleteAction(name) }
            return value
        }
        func point() throws -> Point {
            guard let pair = arguments["coordinate"] as? [NSNumber], pair.count == 2 else { throw FaraError.incompleteAction(name) }
            let x = pair[0].doubleValue / FaraPrompt.gridSize, y = pair[1].doubleValue / FaraPrompt.gridSize
            guard (0...1).contains(x), (0...1).contains(y) else { throw FaraError.incompleteAction(name) }
            return Point(x: x, y: y)
        }
        switch name {
        case "left_click": return .click(try point())
        case "double_click": return .doubleClick(try point())
        case "triple_click": return .tripleClick(try point())
        case "right_click": return .rightClick(try point())
        case "mouse_move": return .move(try point())
        case "left_click_drag": return .drag(to: try point())
        case "type": return .type(try text("text"))
        case "key":
            guard let keys = arguments["keys"] as? [String], !keys.isEmpty else { throw FaraError.incompleteAction(name) }
            return .press(keys)
        case "scroll": return .scroll(try number("pixels") / FaraPrompt.gridSize)
        case "hscroll": return .scrollSideways(try number("pixels") / FaraPrompt.gridSize)
        case "visit_url": return .open(try text("url"))
        case "history_back": return .goBack
        case "web_search": return .search(try text("query"))
        case "read_page_answer_question": return .readPage(question: try text("question"))
        case "pause_and_memorize_fact": return .remember(try text("fact"))
        case "ask_user_question": return .ask(try text("question"))
        // Microsoft's agent waits 3 seconds when the model names no time.
        case "wait": return .wait(seconds: arguments["time"] == nil ? 3 : try number("time"))
        case "terminate": return .finish(answer: try text("answer"))
        default: throw FaraError.unknownAction(name)
        }
    }

    /// Where on the picture the step happens, when it happens at one place.
    var point: Point? {
        switch action {
        case .click(let point), .doubleClick(let point), .tripleClick(let point), .rightClick(let point), .move(let point),
             .drag(let point): point
        default: nil
        }
    }

    /// The step in a few words.
    var title: String {
        switch action {
        case .click: "Click here"
        case .doubleClick: "Double-click here"
        case .tripleClick: "Triple-click here"
        case .rightClick: "Right-click here"
        case .move: "Point here"
        case .drag: "Drag to here"
        case .type: "Type this"
        case .press: "Press keys"
        case .scroll(let amount): amount > 0 ? "Scroll up" : "Scroll down"
        case .scrollSideways: "Scroll sideways"
        case .open: "Open this address"
        case .goBack: "Go back a page"
        case .search: "Search the web"
        case .readPage: "Read the page to find out"
        case .remember: "Remember this"
        case .ask: "It needs to ask you"
        case .wait: "Wait"
        case .finish: "Finished"
        }
    }

    /// The words that go with the step: what to type, open, search for, ask or answer.
    var detail: String? {
        switch action {
        case .type(let text), .open(let text), .search(let text), .readPage(let text), .remember(let text), .ask(let text),
             .finish(let text): text
        case .press(let keys): keys.joined(separator: " + ")
        case .wait(let seconds): "\(seconds.formatted()) seconds"
        default: nil
        }
    }

    var plainText: String {
        var lines = [title]
        if let detail { lines.append(detail) }
        if let point { lines.append("\(Int((point.x * 100).rounded())) % from the left, \(Int((point.y * 100).rounded())) % from the top") }
        return lines.joined(separator: "\n")
    }
}
