import SwiftUI
import WebKit

/// The page itself. The browser owns the web view, so it outlives a redraw.
private struct FaraWebView: NSViewRepresentable {
    let browser: FaraBrowser

    func makeNSView(context: Context) -> WKWebView { browser.view }
    func updateNSView(_ view: WKWebView, context: Context) {}
}

/// Name the sites, say the goal, and watch each step happen in a page of its own. It stops and asks before anything that could
/// submit, buy or send.
struct FaraBrowseView: View {
    let modelID: String
    @Bindable var model: FaraBrowseModel

    @State private var words = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            page
            if let question = model.question { questionBar(question) } else { statusBar }
            HStack(spacing: 8) {
                TextField("Sites it may open: example.com, example.org", text: $model.siteText)
                    .frame(width: 330).disabled(model.isRunning)
                TextField("What should it do there?", text: $model.goal)
                    .onSubmit(start).disabled(model.isRunning)
                if model.isRunning {
                    Button("Stop", role: .destructive) { model.stop() }.keyboardShortcut(".", modifiers: .command)
                } else {
                    Button("Start") { start() }.disabled(!model.canStart)
                }
            }
            .textFieldStyle(.roundedBorder)
        }
        .onChange(of: model.question) { words = "" }
    }

    private var page: some View {
        ZStack {
            FaraWebView(browser: model.browser)
                // The person's clicks reach the page only while it is theirs.
                .allowsHitTesting(model.browser.personHasControl)
            if model.browser.address == nil {
                Rectangle().fill(.background)
                Text("List the sites it may open and say what to do. It keeps no sign-ins and forgets the pages when you close it.")
                    .font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center).frame(maxWidth: 420)
            } else if model.isRunning, !model.browser.personHasControl {
                Color.clear.contentShape(Rectangle())
            }
            if let point = model.marker {
                FaraMarker().position(x: FaraBrowser.shownSize.width * point.x, y: FaraBrowser.shownSize.height * point.y)
                    .allowsHitTesting(false)
            }
        }
        .frame(width: FaraBrowser.shownSize.width, height: FaraBrowser.shownSize.height)
        .clipShape(RoundedRectangle(cornerRadius: 6))
        .overlay { RoundedRectangle(cornerRadius: 6).strokeBorder(.quaternary) }
    }

    private var statusBar: some View {
        HStack(spacing: 8) {
            if model.isRunning { ProgressView().controlSize(.small) }
            VStack(alignment: .leading, spacing: 2) {
                if let answer = model.answer {
                    Text("Finished").font(.callout.weight(.medium))
                    ScrollView { Text(answer).frame(maxWidth: .infinity, alignment: .leading).textSelection(.enabled) }
                } else if let error = model.errorText {
                    RunErrorBar(message: error)
                } else if model.didStop {
                    Text("Stopped. The page is yours to use.").foregroundStyle(.secondary)
                } else if let entry = model.entries.last {
                    Text("Step \(entry.id): \(entry.title)").font(.callout.weight(.medium))
                    if let detail = entry.detail { Text(detail).foregroundStyle(.secondary).lineLimit(1) }
                } else if model.isRunning {
                    Text("Opening the first site…").foregroundStyle(.secondary)
                }
            }
            .font(.callout)
            Spacer(minLength: 0)
            if !model.entries.isEmpty { steps }
        }
        .frame(height: 54)
    }

    private var steps: some View {
        Menu("Steps") {
            ForEach(model.entries) { entry in
                Text("\(entry.id). \(entry.title)" + (entry.detail.map { ": \($0.prefix(80))" } ?? ""))
            }
        }
        .fixedSize()
    }

    @ViewBuilder private func questionBar(_ question: FaraBrowseModel.Question) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "hand.raised.fill").foregroundStyle(.orange)
            switch question {
            case .words(let text):
                Text(text).lineLimit(2).help(text)
                TextField("Your answer. Type passwords in the page, never here.", text: $words).textFieldStyle(.roundedBorder).onSubmit(answer)
                Button("Answer", action: answer).disabled(words.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            case .approve(let text):
                VStack(alignment: .leading, spacing: 2) {
                    Text(text).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle).help(text)
                    Text("This could submit, buy or send something.").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                choice("Don't Allow", "Allow Once")
            case .site(let host, let url):
                VStack(alignment: .leading, spacing: 2) {
                    Text("Let it open \(host)?").font(.callout.weight(.medium))
                    Text(url.absoluteString).font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                        .help(url.absoluteString)
                }
                Spacer()
                choice("Don't Open", "Add and Open")
            case .byHand(let field):
                Text(field.isEmpty ? "This field is private. Type it in the page yourself, then continue."
                                   : "“\(field)” is private. Type it in the page yourself, then continue.")
                Spacer()
                choice("Skip It", "Continue")
            case .carryOn:
                Text("It has taken \(FaraBrowseModel.stepsBetweenChecks) more steps. Keep going?")
                Spacer()
                choice("Finish", "Keep Going")
            }
        }
        .padding(.horizontal, 10)
        .frame(height: 54)
        .background(.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
    }

    /// Neither button answers to Return, so a key pressed for something else never says yes.
    @ViewBuilder private func choice(_ no: String, _ yes: String) -> some View {
        Button(no) { model.reply(.no) }
        Button(yes) { model.reply(.yes) }
    }

    private func answer() {
        let text = words.trimmingCharacters(in: .whitespacesAndNewlines)
        if !text.isEmpty { model.reply(.words(text)) }
    }

    private func start() {
        let directory = ModelStore.shared.directory(forModelID: modelID)
        model.start(think: { rounds in
                        try await MLXErrorGuard.guardedRun { try await FaraEngine.reply(rounds: rounds, modelDirectory: directory) }
                    },
                    read: { question, page in
                        try await MLXErrorGuard.guardedRun { try await FaraEngine.answer(question, page: page, modelDirectory: directory) }
                    })
    }
}

/// A ring with a dot at the exact place, readable on light and dark pages.
struct FaraMarker: View {
    var body: some View {
        ZStack {
            Circle().strokeBorder(.white, lineWidth: 6).frame(width: 40, height: 40)
            Circle().strokeBorder(.red, lineWidth: 3).frame(width: 37, height: 37)
            Circle().fill(.red).stroke(.white, lineWidth: 1).frame(width: 7, height: 7)
        }
        .shadow(radius: 2)
        .accessibilityLabel("The suggested place")
    }
}
