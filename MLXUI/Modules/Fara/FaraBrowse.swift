import CoreGraphics
import Foundation
import Observation

/// One round with the model: the page it saw, the words that came with it, and what it answered.
nonisolated struct FaraRound: Sendable {
    var picture: CGImage?
    let words: String
    /// The goal and the person's own replies stay when old pictures go.
    let isPerson: Bool
    /// The person's words alone, without the address line.
    let personWords: String
    var reply: String?

    init(picture: CGImage?, words: String, person: String? = nil) {
        self.picture = picture
        self.words = words
        isPerson = person != nil
        personWords = person ?? ""
    }

    /// Microsoft's agent shows the model the last three pictures. Older rounds keep the answer, and the words only if a person wrote them.
    static let picturesKept = 3

    static func trimmed(_ rounds: [FaraRound]) -> [FaraRound] {
        rounds.enumerated().map { index, round in
            guard index < rounds.count - picturesKept else { return round }
            var old = round
            old.picture = nil
            return old
        }
    }

    /// The oldest round that can go when the history grows too long: never the goal, the person's words, a remembered fact or the
    /// latest rounds.
    static func oldestToDrop(_ rounds: [FaraRound]) -> Int? {
        rounds.indices.dropLast(picturesKept).first { index in
            guard index > 0, !rounds[index].isPerson else { return false }
            if let reply = rounds[index].reply, case .remember? = try? FaraStep(reply: reply).action { return false }
            return true
        }
    }
}

/// Browses towards a goal, one step at a time: picture, model, limits, act. The model decides nothing about the limits.
@MainActor @Observable
final class FaraBrowseModel {
    typealias Think = @Sendable ([FaraRound]) async throws -> String
    typealias Read = @Sendable (_ question: String, _ page: String) async throws -> String

    enum Question: Equatable {
        /// The model needs words from the person.
        case words(String)
        /// A step that could submit, buy or send something.
        case approve(String)
        /// An address off the list.
        case site(String, URL)
        /// Something only the person should type.
        case byHand(String)
        case carryOn
    }

    enum Answer: Equatable, Sendable { case yes, no, words(String) }

    struct Entry: Identifiable, Equatable {
        let id: Int
        let title: String
        let detail: String?
    }

    nonisolated static let stepsBetweenChecks = 25

    var goal = ""
    var siteText = ""
    private(set) var entries: [Entry] = []
    private(set) var question: Question?
    private(set) var marker: FaraStep.Point?
    private(set) var answer: String?
    private(set) var errorText: String?
    private(set) var didStop = false
    private(set) var isRunning = false

    @ObservationIgnored let browser: FaraBrowser
    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var waiting: CheckedContinuation<Answer, any Error>?
    @ObservationIgnored private var currentRun: UUID?

    init(browser: FaraBrowser? = nil) { self.browser = browser ?? FaraBrowser() }

    var canStart: Bool {
        !isRunning && !goal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !FaraSites(siteText).hosts.isEmpty
    }

    // MARK: The person's side

    func start(think: @escaping Think, read: @escaping Read) {
        guard canStart else { return }
        browser.sites = FaraSites(siteText)
        entries = []
        answer = nil
        errorText = nil
        didStop = false
        marker = nil
        let run = UUID()
        currentRun = run
        isRunning = true
        browser.personHasControl = false
        let first = firstAddress()
        task = Task {
            do {
                // SC-7 (gate F): browsing calls the engine itself, so it asks here, before a page opens and again at
                // every step: a session can outlast the moment Dedicated server mode is turned on.
                try RunAdmission.check(.runWindow)
                guard let first else { throw FaraError.noSite }
                let final = try await browse(
                    from: first,
                    think: { rounds in try RunAdmission.check(.runWindow); return try await think(rounds) },
                    read: { question, page in try RunAdmission.check(.runWindow); return try await read(question, page) })
                guard currentRun == run else { return }
                answer = final
            } catch {
                guard currentRun == run else { return }
                if !(error is CancellationError), !Task.isCancelled { errorText = MLXErrorGuard.sentence(for: error) }
            }
            finish()
        }
    }

    func stop() {
        guard isRunning else { return }
        task?.cancel()
        browser.stopLoading()
        didStop = true
        finish()
    }

    func reply(_ answer: Answer) {
        let waiting = waiting
        self.waiting = nil
        question = nil
        waiting?.resume(returning: answer)
    }

    func teardown() {
        stop()
        browser.close()
    }

    /// Wait for the run (tests).
    func settle() async { await task?.value }

    /// The page stays open after a run, and is the person's to use.
    private func finish() {
        currentRun = nil
        isRunning = false
        question = nil
        browser.setStepMaySubmit(false)
        browser.personHasControl = true
        let waiting = waiting
        self.waiting = nil
        waiting?.resume(throwing: CancellationError())
    }

    /// The first thing typed is where it starts: a whole address opens as written.
    private func firstAddress() -> URL? {
        let first = siteText.split(whereSeparator: { $0 == "," || $0.isWhitespace }).map(String.init).first { FaraSites.host(in: $0) != nil }
        guard let first else { return nil }
        if let url = URL(string: first), browser.mayOpen(url) { return url }
        return FaraSites.address(first)
    }

    private func ask(_ question: Question) async throws -> Answer {
        try Task.checkCancellation()
        // Only when the answer is the person's own work on the page do they get the page.
        switch question {
        case .words, .byHand: browser.personHasControl = true
        case .approve, .site, .carryOn: break
        }
        let answer = try await withCheckedThrowingContinuation { (waiting: CheckedContinuation<Answer, any Error>) in
            self.waiting = waiting
            self.question = question
        }
        try Task.checkCancellation()
        browser.personHasControl = false
        return answer
    }

    // MARK: The loop

    private func browse(from first: URL, think: Think, read: Read) async throws -> String {
        try await browser.open(first)
        if let note = try await afterStep() { log("Couldn't open the first page", note); throw FaraError.pageDidNotOpen(note) }
        let goal = goal.trimmingCharacters(in: .whitespacesAndNewlines)
        var rounds = [FaraRound(picture: try await browser.picture(), words: goal, person: goal)]
        var last: FaraStep.Action?
        var repeats = 0

        for count in 1... {
            try Task.checkCancellation()
            if count > 1, (count - 1).isMultiple(of: Self.stepsBetweenChecks), try await ask(.carryOn) != .yes { return "Stopped after \(count - 1) steps." }

            let reply = try await think(rounds)
            try Task.checkCancellation()
            rounds[rounds.count - 1].reply = reply
            let step = try FaraStep(reply: reply)
            marker = step.point
            log(step.title, step.detail)
            repeats = step.action == last ? repeats + 1 : 0
            last = step.action
            guard repeats < 4 else { throw FaraError.goingInCircles }

            let outcome = try await perform(step.action, read: read)
            if case .finished(let answer) = outcome { return answer }

            var note: String? = nil
            var person: String? = nil
            switch outcome {
            case .done, .finished: break
            case .note(let text): note = text
            case .person(let text): person = text
            }
            if let more = try await afterStep() { note = [note, more].compactMap { $0 }.joined(separator: "\n") }
            marker = nil
            rounds.append(next(picture: try await browser.picture(), note: note, person: person))
            rounds = FaraRound.trimmed(rounds)
        }
        return ""
    }

    /// The words Microsoft's agent puts beside each new picture.
    private func next(picture: CGImage, note: String?, person: String?) -> FaraRound {
        var address = ""
        if let url = browser.address {
            let shown = url.absoluteString.prefix { $0 != "?" }
            address = "Current URL: \(shown.count > 100 ? shown.prefix(100) + " ..." : shown)\n"
        }
        if let person {
            let words = [note, person].compactMap { $0 }.joined(separator: "\n")
            return FaraRound(picture: picture, words: address + words, person: person)
        }
        let ask = "Here is the next screenshot. Think about what to do next."
        return FaraRound(picture: picture, words: address + (note.map { "\($0.prefix(1_000))\n" } ?? "") + ask)
    }

    /// Lets the page settle, then deals with an address off the list. Returns what the model should know.
    private func afterStep() async throws -> String? {
        try await browser.settle()
        browser.setStepMaySubmit(false)   // a yes covers its own step and the page it led to, nothing after
        var notes = browser.takeNotes()
        // Each new site can lead to another, so this ends after a few.
        for _ in 0..<3 {
            guard let url = browser.takeBlockedAddress() else { break }
            if let refusal = try await openOffList(url) { notes.append(refusal); break }
            notes += browser.takeNotes()
        }
        return notes.isEmpty ? nil : notes.joined(separator: "\n")
    }

    /// Asks to add the site and opens the address on a yes. Returns the refusal on a no.
    private func openOffList(_ url: URL) async throws -> String? {
        let host = FaraSites.host(in: url.absoluteString) ?? url.host() ?? ""
        guard browser.opens(url), !host.isEmpty else { return "That address can't be opened here." }
        guard try await ask(.site(host, url)) == .yes else { return "The user doesn't want to open \(host). Stay on the sites already open, or stop." }
        browser.sites.add(host)
        siteText = browser.sites.hosts.joined(separator: ", ")
        log("You added \(host)", nil)
        try await browser.open(url)
        return nil
    }

    private enum Outcome { case done, note(String), person(String), finished(String) }

    private func perform(_ action: FaraStep.Action, read: Read) async throws -> Outcome {
        switch action {
        case .click(let point): return try await click(point)
        case .doubleClick(let point): return try await click(point, count: 2)
        case .tripleClick(let point): return try await click(point, count: 3)
        case .rightClick(let point): return try await click(point, right: true)
        case .move(let point): try await browser.hover(at: point)
        case .drag: return .note("Dragging doesn't work in this browser. Use another way.")
        case .type(let text): return try await type(text)
        case .press(let keys): return try await press(FaraKey(keys))
        case .scroll(let amount): try await browser.scroll(down: -amount)
        case .scrollSideways(let amount): try await browser.scroll(right: -amount)
        case .open(let text): return try await open(text)
        case .goBack: try await browser.goBack()
        case .search(let query):
            guard let url = FaraSites.search(query) else { return .note("That search can't be run.") }
            return try await open(url)
        case .readPage(let question):
            let found = try await read(question, await browser.text())
            log("Found", found)
            return .note("I read the page to answer: \(question)\nAnswer: \(found)")
        case .remember: break
        case .ask(let question):
            guard case .words(let words) = try await ask(.words(question)) else { return .person("Continue.") }
            log("You answered", words)
            return .person(words)
        case .wait(let seconds): try await Task.sleep(for: .seconds(min(max(seconds, 0), 30)))
        case .finish(let answer): return .finished(answer)
        }
        return .done
    }

    private func click(_ point: FaraStep.Point, count: Int = 1, right: Bool = false) async throws -> Outcome {
        let target = try await browser.look(at: point)
        if !target.name.isEmpty, let last = entries.popLast() { entries.append(Entry(id: last.id, title: last.title, detail: target.name)) }
        switch target.kind {
        case .foreign: return .note("That part of the page belongs to another site and can't be clicked here.")
        case .file: return .note("Files can't be chosen in this browser.")
        case .nothing: return .note("There is nothing to click there.")
        default: break
        }
        if target.clickNeedsApproval {
            let name = target.name.isEmpty ? "the marked spot" : "“\(target.name)”"
            guard try await approve("Click \(name) on \(site)?") else { return .person(Self.refusal("click \(name)")) }
        }
        guard try await browser.click(at: point, count: count, right: right) else { return .note("The page changed before the click, so nothing was clicked.") }
        if target.kind == .select {
            return .note("This is a list. Type one of its choices to pick it: \(target.options.joined(separator: "; "))")
        }
        return .done
    }

    private func type(_ text: String) async throws -> Outcome {
        // A line break at the end means Enter everywhere but in a text box of several lines.
        let sends = text.hasSuffix("\n")
        let words = sends ? String(text.dropLast()) : text
        switch try await browser.type(words) {
        case .done: return sends ? try await press(FaraKey(["enter"])) : .done
        case .secret:
            let field = try await browser.focus()
            guard try await ask(.byHand(field.name)) == .yes else { return .person(Self.refusal("fill in that field")) }
            return .note("The user dealt with that field.")
        case .nooption: return .note("The list has no such choice.")
        case .nothing: return .note("No text field is selected. Click one first.")
        }
    }

    private func press(_ key: FaraKey) async throws -> Outcome {
        let field = try await browser.focus()
        if key.needsApproval(in: field.kind) {
            let name = key.spoken
            let place = field.name.isEmpty ? "" : " in “\(field.name)”"
            guard try await approve("Press \(name)\(place) on \(site)?") else { return .person(Self.refusal("press \(name)")) }
        }
        try await browser.press(key)
        return .done
    }

    private func open(_ text: String) async throws -> Outcome {
        if !text.contains("://"), text.contains(" "), let url = FaraSites.search(text) { return try await open(url) }
        if let url = URL(string: text), browser.mayOpen(url) { return try await open(url) }
        guard let url = FaraSites.address(text) else { return .note("That address can't be opened here.") }
        return try await open(url)
    }

    private func open(_ url: URL) async throws -> Outcome {
        guard !browser.mayOpen(url) else { try await browser.open(url); return .done }
        return try await openOffList(url).map(Outcome.person) ?? .done
    }

    /// Asks, and lets this one step send a form when the answer is yes.
    private func approve(_ words: String) async throws -> Bool {
        let yes = try await ask(.approve(words)) == .yes
        log(yes ? "You said yes" : "You said no", words)
        browser.setStepMaySubmit(yes)
        return yes
    }

    private static func refusal(_ step: String) -> String { "I don't want you to \(step). Find another way, or stop." }

    private var site: String { browser.address?.host() ?? "this page" }

    private func log(_ title: String, _ detail: String?) { entries.append(Entry(id: entries.count + 1, title: title, detail: detail)) }
}
