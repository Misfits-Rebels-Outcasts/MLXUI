import AppKit
import Foundation
import MLXLMCommon
import SwiftUI
import Testing
import WebKit
@testable import MLXUIKit

/// A made-up shop served from memory under its own scheme, so no test touches the network. It records every request.
@MainActor
final class FaraTestShop: NSObject, WKURLSchemeHandler {
    static let scheme = "faratest"
    private(set) var requests: [String] = []

    static let home = """
    <html><head><title>Harbour Mugs</title><style>body{margin:0;font:20px Helvetica;height:3000px}
    #x>*{position:absolute;box-sizing:border-box;margin:0}</style></head><body><div id=x>
    <a style="left:40px;top:20px" href="/returns">Delivery and returns</a>
    <a style="left:400px;top:20px" href="faratest://elsewhere.test/">Our partner</a>
    <a style="left:700px;top:20px" href="/logout">Leave</a>
    <a style="left:900px;top:20px" href="/jump">Special offer</a>
    <form action="/search" method=get><input id=q name=q placeholder="Search" style="position:absolute;left:40px;top:100px;width:300px;height:40px"></form>
    <form action="/order" method=post>
      <input name=name placeholder="Full name" style="position:absolute;left:40px;top:200px;width:300px;height:40px">
      <input name=pw type=password placeholder="Password" style="position:absolute;left:40px;top:260px;width:300px;height:40px">
      <select name=size style="position:absolute;left:40px;top:320px;width:300px;height:40px"><option>Small</option><option>Large</option></select>
      <button style="position:absolute;left:40px;top:400px;width:300px;height:50px">Place order</button></form>
    <button id=add style="left:500px;top:200px;width:300px;height:50px" onclick="document.title='added';this.textContent='Blue mug added'">Add blue mug to cart</button>
    <button id=auto style="left:500px;top:300px;width:300px;height:50px">Swap</button>
    <iframe src="faratest://ads.test/" style="left:900px;top:200px;width:300px;height:200px"></iframe>
    <iframe srcdoc="<button style='width:200px;height:50px'>Inside</button>" style="left:900px;top:450px;width:300px;height:200px"></iframe>
    </div></body></html>
    """

    func webView(_ webView: WKWebView, start task: any WKURLSchemeTask) {
        guard let url = task.request.url else { return }
        requests.append("\(task.request.httpMethod ?? "GET") \(url.absoluteString)")
        let page: String
        switch url.path() {
        case "", "/": page = Self.home
        case "/returns": page = "<html><body><h1>Returns</h1><p>You can return a mug within 30 days.</p></body></html>"
        case "/jump": page = "<html><body><script>location.href='faratest://elsewhere.test/?secret=1'</script>Jump</body></html>"
        case "/sneaky": page = "<html><body><form id=f method=post action=/order><input name=a value=b></form><script>f.submit()</script>Sneaky</body></html>"
        default: page = "<html><body>\(url.path())</body></html>"
        }
        let data = Data(page.utf8)
        task.didReceive(URLResponse(url: url, mimeType: "text/html", expectedContentLength: data.count, textEncodingName: "utf-8"))
        task.didReceive(data)
        task.didFinish()
    }

    func webView(_ webView: WKWebView, stop task: any WKURLSchemeTask) {}
}

@Suite(.serialized)
@MainActor
struct FaraBrowseTests {
    private let shop = FaraTestShop()
    private let browser: FaraBrowser
    private let window: NSWindow

    init() {
        browser = FaraBrowser(testScheme: FaraTestShop.scheme, handler: shop)
        window = NSWindow(contentRect: CGRect(origin: .zero, size: FaraBrowser.shownSize), styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = browser.view
        window.orderBack(nil)
    }

    /// The middle of a control, from its place on the 1440 x 900 page.
    private static func at(_ x: Double, _ y: Double) -> FaraStep.Point { .init(x: x / 1_440, y: y / 900) }
    private static let returns = at(80, 32), partner = at(430, 32), logout = at(720, 32), jump = at(950, 32)
    private static let search = at(150, 120), fullName = at(150, 220), password = at(150, 280), size = at(150, 340), order = at(150, 425)
    private static let add = at(650, 225), advert = at(1_000, 300), inside = at(950, 480)

    private func openShop() async throws {
        browser.sites = FaraSites("shop.test")
        try await browser.open(try #require(URL(string: "faratest://shop.test/")))
    }

    private func value(_ script: String) async throws -> String { try await browser.view.evaluateJavaScript(script) as? String ?? "-" }

    // MARK: The list

    @Test func theListCoversNamesAndWhatSitsUnderThemOnly() throws {
        let sites = FaraSites("https://www.Example.com/a, shop.test com localhost")
        #expect(sites.hosts == ["example.com", "shop.test"])
        for (address, covered) in [("https://example.com/x", true), ("https://a.example.com", true), ("https://badexample.com", false),
                                   ("https://example.com.evil.test", false), ("https://example.com@evil.test", false), ("https://test", false)] {
            #expect(sites.covers(try #require(URL(string: address))) == covered, "\(address)")
        }
    }

    @Test func onlySecureWebAddressesPass() {
        #expect(FaraSites.address("example.com/a")?.absoluteString == "https://example.com/a")
        #expect(FaraSites.address("http://example.com")?.absoluteString == "https://example.com")
        for bad in ["file:///etc/passwd", "javascript:alert(1)", "about:blank", "data:text/html,x", "https://me@example.com", "ftp://example.com", ""] {
            #expect(FaraSites.address(bad) == nil, "\(bad)")
        }
        #expect(FaraSites.search("a & b")?.query()?.contains("&") == false)
    }

    @Test func wordsThatSoundFinalAsk() {
        for text in ["Buy now", "Add to cart", "Log out", "Jetzt bestellen", "Löschen", "Réserver", "/account/delete"] { #expect(FaraTarget.soundsFinal(text), "\(text)") }
        for text in ["Delivery and returns", "Our story", "Facebook", "Next page", "Versand", "À propos"] { #expect(!FaraTarget.soundsFinal(text), "\(text)") }
    }

    @Test func keysThatCanSetSomethingOffAsk() {
        #expect(FaraKey(["ctrl", "a"]).control && FaraKey(["ctrl+a"]).name == "a")
        #expect(!FaraKey(["ctrl", "a"]).needsApproval(in: .text) && !FaraKey(["PageDown"]).needsApproval(in: .nothing))
        for keys in [["Enter"], ["ctrl", "Enter"], ["shift", "Return"], ["space"], ["ctrl", "s"], ["d"]] {
            #expect(FaraKey(keys).needsApproval(in: .other), "\(keys)")
        }
        #expect(FaraKey(["ctrl", "r"]).spoken == "Control+r" && FaraKey(["space"]).spoken == "Space")
        #expect(FaraKey(["Enter"]).needsApproval(in: .text) && !FaraKey(["d"]).needsApproval(in: .text))
    }

    // MARK: The page

    @Test func thePageIsLaidOutAtTheTrainedSizeAndPictured() async throws {
        try await openShop()
        let width = try #require(try await browser.view.evaluateJavaScript("innerWidth") as? Double)
        #expect(abs(width - 1_440) <= 2)
        let picture = try await browser.picture()
        #expect(abs(Double(picture.width) / Double(picture.height) - 1.6) < 0.01 && picture.width >= 864)
        Attachment.record(try #require(PNGEncoder.pngData(from: picture)), named: "fara-page.png")
        #expect(!browser.view.configuration.websiteDataStore.isPersistent)
    }

    /// A long run takes many pictures, and each must be let go.
    @Test func picturesDoNotPileUp() async throws {
        try await openShop()
        var sizes: [Double] = []
        for _ in 0..<4 {
            for _ in 0..<15 { _ = try await browser.picture() }
            sizes.append(ModelSmoke.physMiB())
        }
        print("FARA-PICTURES|\(sizes)")
        #expect(try #require(sizes.last) - (try #require(sizes.first)) < 100, "\(sizes) MiB")
    }

    @Test func itKnowsWhatSitsWhere() async throws {
        try await openShop()
        for (point, kind, asks) in [(Self.returns, FaraTarget.Kind.link, false), (Self.logout, .link, true), (Self.search, .text, false),
                                    (Self.password, .secret, false), (Self.size, .select, false), (Self.order, .other, true),
                                    (Self.add, .other, true), (Self.inside, .other, true), (Self.at(1_300, 850), .other, true)] {
            let target = try await browser.look(at: point)
            #expect(target.kind == kind && target.clickNeedsApproval == asks, "\(target)")
        }
        #expect(try await browser.look(at: Self.order).name == "Place order")
        #expect(!shop.requests.contains { $0.contains("ads.test") }, "a page inside the page obeys the list too")
    }

    @Test func aSwappedButtonIsNotClicked() async throws {
        try await openShop()
        _ = try await browser.look(at: Self.add)
        _ = try await browser.view.evaluateJavaScript("add.style.top='700px'; auto.style.top='200px'; 1")
        #expect(try await browser.click(at: Self.add) == false)
        #expect(try await value("document.title") == "Harbour Mugs")
    }

    @Test func itTypesEditsAndPicks() async throws {
        try await openShop()
        #expect(try await browser.type("lost") == .nothing)
        _ = try await browser.look(at: Self.fullName)
        #expect(try await browser.click(at: Self.fullName))
        #expect(try await browser.type("Zoë Fuchs") == .done)
        #expect(try await value("document.querySelector('[name=name]').value") == "Zoë Fuchs")
        try await browser.press(FaraKey(["ctrl", "a"]))
        #expect(try await browser.type("Ada") == .done)
        #expect(try await value("document.querySelector('[name=name]').value") == "Ada")
        try await browser.press(FaraKey(["Backspace"]))
        #expect(try await value("document.querySelector('[name=name]').value") == "Ad")
        _ = try await browser.look(at: Self.password)
        #expect(try await browser.click(at: Self.password))
        #expect(try await browser.type("secret") == .secret)
        #expect(try await value("document.querySelector('[name=pw]').value") == "")
        _ = try await browser.look(at: Self.size)
        #expect(try await browser.click(at: Self.size))
        #expect(try await browser.type("large") == .done)
        #expect(try await value("document.querySelector('[name=size]').value") == "Large")
        #expect(try await browser.type("Huge") == .nooption)
        try await browser.scroll(down: 0.5)
        #expect(try #require(try await browser.view.evaluateJavaScript("scrollY") as? Double) > 300)
    }

    // MARK: The limits hold whatever a page does

    @Test func aPageCannotSendAFormOrLeaveTheListByItself() async throws {
        try await openShop()
        try await browser.open(try #require(URL(string: "faratest://shop.test/sneaky")))
        #expect(!shop.requests.contains { $0.hasPrefix("POST") })
        #expect(browser.takeNotes().contains { $0.contains("send a form") })
        try await browser.open(try #require(URL(string: "faratest://shop.test/jump")))
        #expect(browser.takeBlockedAddress()?.host() == "elsewhere.test")
        #expect(!shop.requests.contains { $0.contains("elsewhere") })
    }

    // MARK: The loop

    private func call(_ arguments: String) -> String { "Thinking.\n<tool_call>\n{\"name\": \"computer_use\", \"arguments\": \(arguments)}\n</tool_call>" }
    private func click(_ point: FaraStep.Point) -> String {
        call("{\"action\": \"left_click\", \"coordinate\": [\(Int(point.x * 1_000)), \(Int(point.y * 1_000))]}")
    }

    private actor Script {
        private var replies: [String]
        private(set) var seen: [[FaraRound]] = []
        init(_ replies: [String]) { self.replies = replies }
        func next(_ rounds: [FaraRound]) -> String { seen.append(rounds); return replies.isEmpty ? "" : replies.removeFirst() }
    }

    /// Runs a script of replies, answering each question in turn. Returns the questions asked.
    private func browse(_ replies: [String], answers: [FaraBrowseModel.Answer] = [], sites: String = "faratest://shop.test/")
        async throws -> (FaraBrowseModel, [FaraBrowseModel.Question], [[FaraRound]]) {
        let model = FaraBrowseModel(browser: browser)
        let script = Script(replies)
        model.siteText = sites
        model.goal = "Buy a mug"
        model.start(think: { await script.next($0) }, read: { question, page in "\(question) \(page.contains("30 days"))" })
        var asked: [FaraBrowseModel.Question] = []
        var answers = answers
        let end = ContinuousClock.now + .seconds(60)
        while model.isRunning, ContinuousClock.now < end {
            if let question = model.question {
                asked.append(question)
                model.reply(answers.isEmpty ? .no : answers.removeFirst())
            }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(!model.isRunning)
        return (model, asked, await script.seen)
    }

    private let done = "\n<tool_call>\n{\"name\": \"computer_use\", \"arguments\": {\"action\": \"terminate\", \"answer\": \"All done\"}}\n</tool_call>"

    @Test func aLinkOpensAndThePageIsRead() async throws {
        let (model, asked, seen) = try await browse([click(Self.returns), call(#"{"action": "read_page_answer_question", "question": "How long?"}"#), done])
        #expect(model.answer == "All done" && model.errorText == nil && asked.isEmpty)
        #expect(shop.requests.contains("GET faratest://shop.test/returns"))
        #expect(seen.last?.last?.words.contains("Answer: How long? true") == true)
        #expect(seen.last?.last?.words.hasPrefix("Current URL: faratest://shop.test/returns\n") == true)
        #expect(seen.last?.first?.words == "Buy a mug" && seen.last?.count == 3)
    }

    @Test func anOrderNeedsAYes() async throws {
        let (_, asked, seen) = try await browse([click(Self.order), done], answers: [.no])
        #expect(asked == [.approve("Click “Place order” on shop.test?")])
        #expect(!shop.requests.contains { $0.hasPrefix("POST") })
        #expect(seen.last?.last?.isPerson == true && seen.last?.last?.words.contains("I don't want you to") == true)

        let (model, _, _) = try await browse([click(Self.order), done], answers: [.yes])
        #expect(model.answer == "All done")
        #expect(shop.requests.filter { $0 == "POST faratest://shop.test/order" }.count == 1)
    }

    @Test func enterNeedsAYesAndAYesLastsOneStep() async throws {
        let typed = call(#"{"action": "type", "text": "blue mug\n"}"#)
        let (_, refused, _) = try await browse([click(Self.search), typed, done], answers: [.no])
        #expect(refused == [.approve("Press Enter in “Search” on shop.test?")])
        #expect(!shop.requests.contains { $0.contains("/search") })
        let sneaky = call(#"{"action": "visit_url", "url": "faratest://shop.test/sneaky"}"#)
        let (_, asked, _) = try await browse([click(Self.search), typed, sneaky, done], answers: [.yes])
        #expect(asked.count == 1 && shop.requests.contains { $0.contains("/search?q=blue") })
        #expect(!shop.requests.contains { $0.hasPrefix("POST") }, "the yes was for the search only")
    }

    @Test func anotherSiteNeedsAYes() async throws {
        let (_, asked, _) = try await browse([click(Self.partner), done], answers: [.no])
        guard case .site(let host, _)? = asked.first else { Issue.record("no question"); return }
        #expect(host == "elsewhere.test" && asked.count == 1 && !shop.requests.contains { $0.contains("elsewhere") })
        let (_, search, _) = try await browse([call(#"{"action": "web_search", "query": "mugs"}"#), done], answers: [.no])
        guard case .site("bing.com", _)? = search.first else { Issue.record("\(search)"); return }
        let (_, files, seen) = try await browse([call(#"{"action": "visit_url", "url": "file:///etc/passwd"}"#), done])
        #expect(files.isEmpty && seen.last?.last?.words.contains("can't be opened here") == true)
    }

    @Test func itAsksThePersonAndHandsOverPrivateFields() async throws {
        let (_, asked, seen) = try await browse(
            [call(#"{"action": "ask_user_question", "question": "Which mug?"}"#), click(Self.password), call(#"{"action": "type", "text": "guess"}"#), done],
            answers: [.words("The blue one"), .yes])
        #expect(asked == [.words("Which mug?"), .byHand("Password")])
        #expect(seen[1].last?.personWords == "The blue one")
    }

    @Test func itStopsWhenToldAndWhenItGoesInCircles() async throws {
        let scroll = call(#"{"action": "scroll", "pixels": -10}"#)
        let (circles, _, _) = try await browse(Array(repeating: scroll, count: 9))
        #expect(circles.errorText == FaraError.goingInCircles.errorDescription)

        let model = FaraBrowseModel(browser: browser)
        model.siteText = "faratest://shop.test/"
        model.goal = "Wait"
        model.start(think: { _ in try await Task.sleep(for: .seconds(60)); return "" }, read: { _, _ in "" })
        try await Task.sleep(for: .seconds(2))
        model.stop()
        await model.settle()
        #expect(model.didStop && !model.isRunning && model.errorText == nil && browser.personHasControl)

        // Stopping at a question neither hangs nor acts.
        let order = click(Self.order)
        model.start(think: { _ in order }, read: { _, _ in "" })
        while model.question == nil, model.isRunning { try await Task.sleep(for: .milliseconds(20)) }
        model.stop()
        await model.settle()
        #expect(model.question == nil && !shop.requests.contains { $0.hasPrefix("POST") })
    }

    // MARK: What the model is sent

    @Test func oldPicturesGoAndThePersonsWordsStay() throws {
        let picture = try #require(FaraPage.shop()).image
        var rounds = [FaraRound(picture: picture, words: "Goal", person: "Goal"), FaraRound(picture: picture, words: "u\nnext"),
                      FaraRound(picture: picture, words: "u\nBlue", person: "Blue")]
        rounds += (0..<3).map { _ in FaraRound(picture: picture, words: "next") }
        for index in rounds.indices.dropLast() { rounds[index].reply = "reply \(index)" }
        let trimmed = FaraRound.trimmed(rounds)
        #expect(trimmed.map { $0.picture != nil } == [false, false, false, true, true, true])
        guard case .chat(let chat) = FaraEngine.userInput(rounds: trimmed).prompt else { Issue.record("not a chat"); return }
        #expect(chat.map(\.role.rawValue) == ["system", "user", "assistant", "assistant", "user", "assistant", "user", "assistant", "user", "assistant", "user"])
        #expect(chat[1].content == "Goal" && chat[4].content == "Blue" && chat.flatMap(\.images).count == 3)
        #expect(FaraRound.oldestToDrop(trimmed) == 1)
        rounds[1].reply = call(#"{"action": "pause_and_memorize_fact", "fact": "EUR 14.50"}"#)
        #expect(FaraRound.oldestToDrop(rounds) == nil)
    }

    // MARK: The screen

    @Test func theScreenShowsThePageAndTheQuestion() async throws {
        let model = FaraBrowseModel(browser: browser)
        model.siteText = "faratest://shop.test/"
        model.goal = "Buy a blue mug"
        let order = click(Self.order)
        model.start(think: { _ in order }, read: { _, _ in "" })
        while model.question == nil, model.isRunning { try await Task.sleep(for: .milliseconds(20)) }
        let entry = try #require(JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("MLXUI/Resources/browser.json")))
            .domains.flatMap { $0.allModels }.first { $0.hfModelId == FaraCheckpoint.repository })
        let stage = try FaraSDK().makeStage(for: entry, config: .default)
        let host = NSHostingView(rootView: FaraRunView(entry: entry, handedStage: stage, browse: model).background(Color(nsColor: .windowBackgroundColor)))
        window.setContentSize(NSSize(width: 900, height: 760))
        window.contentView = host
        host.layoutSubtreeIfNeeded()
        try await Task.sleep(for: .seconds(1))
        let rep = try #require(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: rep)
        let png = try #require(rep.representation(using: .png, properties: [:]))
        Attachment.record(png, named: "fara-browse.png")
        #expect(png.count > 20_000)
        model.teardown()
        await model.settle()
    }
}
