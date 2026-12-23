import CoreGraphics
import Foundation
import WebKit

/// What sits at a place on the page, as the page script describes it.
nonisolated struct FaraTarget: Sendable, Equatable {
    enum Kind: String, Sendable { case text, secret, select, link, reveal, file, other, foreign, nothing }

    let kind: Kind
    let name: String
    let link: URL?
    let options: [String]

    init(kind: Kind, name: String = "", link: URL? = nil, options: [String] = []) {
        self.kind = kind
        self.name = name
        self.link = link
        self.options = options
    }

    init(_ value: Any?) {
        let fields = value as? [String: Any] ?? [:]
        self.init(kind: (fields["kind"] as? String).flatMap(Kind.init) ?? .other, name: fields["name"] as? String ?? "",
                  link: (fields["link"] as? String).flatMap { $0.isEmpty ? nil : URL(string: $0) },
                  options: fields["options"] as? [String] ?? [])
    }

    /// Whether a click needs the person's yes. Only what is known to be harmless passes: fields to write in, menus and tabs that
    /// open in place, and plain links. A link still asks when its words or address sound final.
    var clickNeedsApproval: Bool {
        switch kind {
        case .text, .secret, .select, .reveal, .nothing, .foreign, .file: false
        case .link: Self.soundsFinal(name) || Self.soundsFinal(link?.path(percentEncoded: false) ?? "")
            || Self.soundsFinal(link?.query(percentEncoded: false) ?? "")
        case .other: true
        }
    }

    /// Words, in English, German and French, for something that can't be taken back.
    static func soundsFinal(_ text: String) -> Bool {
        let words = text.folding(options: [.diacriticInsensitive, .caseInsensitive], locale: Locale(identifier: "en"))
            .split { !$0.isLetter }.map(String.init)
        return words.contains { finalWords.contains($0) } || zip(words, words.dropFirst()).contains { finalPairs.contains("\($0) \($1)") }
    }

    private static let finalWords: Set<String> = [
        "buy", "order", "pay", "payment", "checkout", "purchase", "book", "reserve", "subscribe", "unsubscribe", "submit", "send",
        "publish", "delete", "remove", "cancel", "confirm", "accept", "agree", "approve", "donate", "transfer", "vote", "logout", "signout",
        "kaufen", "bestellen", "bezahlen", "zahlen", "kasse", "buchen", "reservieren", "abonnieren", "abbestellen", "senden", "absenden",
        "loschen", "entfernen", "stornieren", "kundigen", "bestatigen", "akzeptieren", "zustimmen", "spenden", "abmelden",
        "acheter", "commander", "payer", "paiement", "reserver", "abonner", "desabonner", "envoyer", "publier", "supprimer", "retirer",
        "annuler", "resilier", "confirmer", "accepter", "valider", "donner", "deconnexion", "deconnecter",
    ]
    private static let finalPairs: Set<String> = ["add to", "log out", "sign out", "sign up", "in den", "au panier"]
}

/// The window Fara1.5 browses in: a page of its own that keeps nothing when it closes, shares no sign-in with any other browser,
/// and opens only the sites the person listed.
///
/// The limits sit here, below the model:
///  * every frame's address is checked, redirects included; anything off the list is stopped;
///  * a form leaves the page only during a step the person allowed, or while they hold the page themselves;
///  * downloads, file choosers, the camera, the microphone and sign-in panels are refused.
@MainActor @Observable
final class FaraBrowser: NSObject {
    /// The window the model was trained on. The page is laid out at this size whatever size it is shown at.
    nonisolated static let pageSize = CGSize(width: 1_440, height: 900)
    nonisolated static let shownSize = CGSize(width: 864, height: 540)

    @ObservationIgnored let view: WKWebView
    @ObservationIgnored var sites = FaraSites()
    /// The person may click in the page and send its forms. Off while the model works.
    var personHasControl = false
    private(set) var address: URL?

    /// The step in progress has the person's yes to send a form.
    @ObservationIgnored private var stepMaySubmit = false
    @ObservationIgnored private var blockedAddress: URL?
    @ObservationIgnored private var notes: [String] = []
    @ObservationIgnored private let world = WKContentWorld.world(name: "fara")
    @ObservationIgnored private let schemes: Set<String>

    /// Tests serve made-up pages under a scheme of their own.
    init(testScheme: String? = nil, handler: (any WKURLSchemeHandler)? = nil) {
        let setup = WKWebViewConfiguration()
        setup.websiteDataStore = .nonPersistent()
        setup.mediaTypesRequiringUserActionForPlayback = .all
        setup.preferences.javaScriptCanOpenWindowsAutomatically = true   // a link to a new window opens in this one
        if let testScheme, let handler { setup.setURLSchemeHandler(handler, forURLScheme: testScheme) }
        schemes = testScheme.map { ["https", $0] } ?? ["https"]
        view = WKWebView(frame: CGRect(origin: .zero, size: Self.shownSize), configuration: setup)
        super.init()
        view.pageZoom = Self.shownSize.width / Self.pageSize.width
        view.navigationDelegate = self
        view.uiDelegate = self
        view.allowsBackForwardNavigationGestures = false
    }

    // MARK: Moving around

    /// A kind of address this window opens at all, listed or not.
    func opens(_ url: URL) -> Bool { schemes.contains(url.scheme?.lowercased() ?? "") }
    func mayOpen(_ url: URL) -> Bool { opens(url) && sites.covers(url) }

    func open(_ url: URL) async throws {
        view.load(URLRequest(url: url))
        try await settle()
    }

    func goBack() async throws {
        guard view.canGoBack else { notes.append("There is no earlier page."); return }
        view.goBack()
        try await settle()
    }

    /// Waits for the page to load, then a moment for it to draw itself.
    func settle(quiet: Duration = .milliseconds(700), limit: Duration = .seconds(15)) async throws {
        try await Task.sleep(for: .milliseconds(150))
        let end = ContinuousClock.now + limit
        while view.isLoading, ContinuousClock.now < end { try await Task.sleep(for: .milliseconds(100)) }
        try await Task.sleep(for: quiet)
        address = view.url
    }

    func stopLoading() { view.stopLoading() }

    func close() {
        stepMaySubmit = false
        personHasControl = false
        view.stopLoading()
        view.loadHTMLString("", baseURL: nil)
    }

    /// An address off the list that the last step led to. Reading it clears it.
    func takeBlockedAddress() -> URL? {
        defer { blockedAddress = nil }
        return blockedAddress
    }

    /// What this window stopped or noticed since the last step, in words for the model and the person.
    func takeNotes() -> [String] {
        defer { notes = [] }
        return notes
    }

    /// Opens or closes the way out for forms. It never stays open past one step.
    func setStepMaySubmit(_ allowed: Bool) { stepMaySubmit = allowed }

    // MARK: Seeing

    func picture() async throws -> CGImage {
        let setup = WKSnapshotConfiguration()
        setup.afterScreenUpdates = true
        let image = try await view.takeSnapshot(configuration: setup)
        guard let picture = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else { throw FaraError.noPicture }
        return picture
    }

    func text(limit: Int = 20_000) async -> String {
        (try? await run("return pageText(limit)", ["limit": limit])) as? String ?? ""
    }

    // MARK: Acting

    func look(at point: FaraStep.Point) async throws -> FaraTarget {
        FaraTarget(try await run("return look(x, y)", ["x": point.x, "y": point.y]))
    }

    /// The field that would take typing.
    func focus() async throws -> FaraTarget { FaraTarget(try await run("return focus()")) }

    /// Clicks what `look` found. `false` when something else is there now.
    func click(at point: FaraStep.Point, count: Int = 1, right: Bool = false) async throws -> Bool {
        try await run("return click(x, y, count, button)",
                      ["x": point.x, "y": point.y, "count": count, "button": right ? 2 : 0]) as? String == "done"
    }

    func hover(at point: FaraStep.Point) async throws { try await run("return hover(x, y)", ["x": point.x, "y": point.y]) }

    enum Typed: String { case done, secret, nooption, nothing }

    func type(_ text: String) async throws -> Typed {
        (try await run("return type(text)", ["text": text]) as? String).flatMap(Typed.init) ?? .nothing
    }

    func press(_ key: FaraKey) async throws {
        try await run("return key(name, {ctrlKey: control, metaKey: command, shiftKey: shift, altKey: option})",
                      ["name": key.name, "control": key.control, "command": key.command, "shift": key.shift, "option": key.option])
    }

    /// Shares of the visible page: positive is right and down.
    func scroll(right: Double = 0, down: Double = 0) async throws {
        try await run("return scroll(right, down)", ["right": right, "down": down])
    }

    @discardableResult
    private func run(_ call: String, _ arguments: [String: Any] = [:]) async throws -> Any? {
        do {
            return try await view.callAsyncJavaScript(FaraPageScript.library + call, arguments: arguments, in: nil, contentWorld: world)
        } catch {
            // A click that opens another page can end the script before it answers. The next picture shows what happened.
            if view.isLoading { return "done" }
            throw FaraError.pageFailed
        }
    }

    // MARK: The limits

    enum Verdict: Equatable { case allow, stop, offList }

    /// `mainFrame` is false for a page inside the page.
    func verdict(for url: URL?, sends: Bool, mainFrame: Bool) -> Verdict {
        guard let url, let scheme = url.scheme?.lowercased() else { return .stop }
        if ["about", "blob", "data"].contains(scheme) { return !mainFrame || url.absoluteString == "about:blank" ? .allow : .stop }
        guard schemes.contains(scheme) else { return .stop }
        guard sites.covers(url) else { return .offList }
        return !sends || stepMaySubmit || personHasControl ? .allow : .stop
    }
}

extension FaraBrowser: WKNavigationDelegate, WKUIDelegate {
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction) async -> WKNavigationActionPolicy {
        guard !action.shouldPerformDownload else {
            notes.append("A download was stopped.")
            return .cancel
        }
        let main = action.targetFrame?.isMainFrame ?? true
        let sends = (action.request.httpMethod ?? "GET").uppercased() != "GET"
            || action.navigationType == .formSubmitted || action.navigationType == .formResubmitted
        let verdict = verdict(for: action.request.url, sends: sends, mainFrame: main)
        if main {
            switch verdict {
            case .allow: break
            case .offList: blockedAddress = action.request.url
            case .stop: notes.append(sends ? "The page tried to send a form without a yes, so it was stopped." : "An address of a kind this window doesn't open was stopped.")
            }
        }
        return verdict == .allow ? .allow : .cancel
    }

    func webView(_ webView: WKWebView, decidePolicyFor response: WKNavigationResponse) async -> WKNavigationResponsePolicy {
        if response.canShowMIMEType { return .allow }
        notes.append("A download was stopped.")
        return .cancel
    }

    func webView(_ webView: WKWebView, respondTo challenge: URLAuthenticationChallenge) async
        -> (URLSession.AuthChallengeDisposition, URLCredential?) {
        challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust
            ? (.performDefaultHandling, nil) : (.cancelAuthenticationChallenge, nil)
    }

    func webView(_ webView: WKWebView, didCommit navigation: WKNavigation) { address = webView.url }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation, withError error: any Error) {
        let error = error as NSError
        // Stopped here (102) or replaced by a newer address (-999): neither is a failure to load.
        guard error.code != 102, error.code != NSURLErrorCancelled else { return }
        notes.append("The page didn't open: \(error.localizedDescription)")
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        notes.append("The page stopped working and was loaded again.")
        webView.reload()
    }

    /// A page that opens a new window gets this one instead.
    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration, for action: WKNavigationAction,
                 windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let url = action.request.url, (action.request.httpMethod ?? "GET").uppercased() == "GET" { webView.load(URLRequest(url: url)) }
        return nil
    }

    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String, initiatedByFrame frame: WKFrameInfo) async {
        notes.append("The page said: \(message.prefix(300))")
    }

    /// A page's own "are you sure?" gets a yes only inside a step the person allowed.
    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String, initiatedByFrame frame: WKFrameInfo) async -> Bool {
        notes.append("The page asked: \(message.prefix(300)) The answer was \(stepMaySubmit ? "yes" : "no").")
        return stepMaySubmit
    }

    func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String, defaultText: String?,
                 initiatedByFrame frame: WKFrameInfo) async -> String? { nil }

    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters, initiatedByFrame frame: WKFrameInfo) async -> [URL]? {
        notes.append("The page asked for a file and got none.")
        return nil
    }

    func webView(_ webView: WKWebView, decideMediaCapturePermissionsFor origin: WKSecurityOrigin, initiatedBy frame: WKFrameInfo,
                 type: WKMediaCaptureType) async -> WKPermissionDecision { .deny }
}

/// One key press, read from the names the model writes.
nonisolated struct FaraKey: Sendable, Equatable {
    var name = ""
    var control = false, command = false, shift = false, option = false

    init(_ keys: [String]) {
        for key in keys.flatMap({ $0.count > 1 ? $0.split(separator: "+").map(String.init) : [$0] }) {
            switch key.lowercased() {
            case "ctrl", "control": control = true
            case "cmd", "meta", "super", "win", "command", "controlormeta": command = true
            case "shift": shift = true
            case "alt", "option": option = true
            case "enter", "return": name = "Enter"
            case "esc", "escape": name = "Escape"
            case "space": name = " "
            case "up", "arrowup": name = "ArrowUp"
            case "down", "arrowdown": name = "ArrowDown"
            case "left", "arrowleft": name = "ArrowLeft"
            case "right", "arrowright": name = "ArrowRight"
            case "pageup": name = "PageUp"
            case "pagedown": name = "PageDown"
            case "tab": name = "Tab"
            case "home": name = "Home"
            case "end": name = "End"
            case "backspace": name = "Backspace"
            case "delete": name = "Delete"
            default: name = key
            }
        }
    }

    /// The whole combination, as the person is asked about it.
    var spoken: String {
        let held = [(control, "Control"), (command, "Command"), (option, "Option"), (shift, "Shift")].filter(\.0).map(\.1)
        return (held + [name == " " ? "Space" : name]).joined(separator: "+")
    }

    /// Keys that only move around, edit a field or select. Everything else, Enter first of all, can set something off.
    func needsApproval(in field: FaraTarget.Kind) -> Bool {
        let moves: Set<String> = ["", "Tab", "Escape", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "PageUp", "PageDown", "Home", "End",
                                  "Backspace", "Delete"]
        if moves.contains(name) { return false }
        if name.lowercased() == "a", control || command { return false }
        return !(field == .text && name.count == 1 && !control && !command && !option)
    }
}
