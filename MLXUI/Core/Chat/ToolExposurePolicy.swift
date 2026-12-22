import Foundation

/// MT4-1 — which tools a chat turn offers its router (`RSI/plan-chat-model-tools-2026-11.md` §3.6), as a pure function.
///
/// Two jobs:
/// 1. **Model tools** (the v1 table, `ModelToolSpec`): rules 1-4 of §3.6 under the router's tool budget (Apple Intelligence 6,
///    MLX 10), ordered, with a reason for everything left out. Not wired into the chat until MT4-2 lands the assets; table-tested
///    here.
/// 2. **The tool-picking policy** (owner ruling, Boo, 2026-11-10: "don't offer read_clipboard, write_clipboard or fetch_url
///    unless the turn calls for them"). `turnCalls(_:prompt:)` is a conservative keyword/shape heuristic over what the user typed.
///    The same rule is extended, as the implementer's call pending owner confirmation, to `calculator`, `run_javascript` and
///    `datetime`, and (MT4-2b, owner 2026-11-11) to `embed_text`, `summarize` and `semantic_search`. Only those nine names are ever gated; file tools and every other enabled tool keep today's behaviour.
///    `gateAmbiguousTools` switches the policy on: on for Apple Intelligence, off for MLX (MT4-6's eval decides MLX).
///
/// Deterministic: the same input gives the same output, in the same order.
nonisolated enum ToolExposurePolicy {

    /// What the router can take.
    struct Router: Sendable, Equatable {
        let toolBudget: Int
        let hasVision: Bool
        static let appleIntelligence = Router(toolBudget: AppleFoundationToolBudget.maxTools, hasVision: false)
        static func mlx(hasVision: Bool) -> Router { Router(toolBudget: mlxToolBudget, hasVision: hasVision) }
    }

    /// The most tools an MLX router is given (plan §3.6).
    static let mlxToolBudget = 10

    struct Input: Sendable {
        var router: Router
        /// Ruling D: on in the Chat page, off in the bench sheet. Off: no model tool is offered.
        var modelToolsEnabled: Bool
        /// Kinds of every asset in the conversation / attached to this turn.
        var conversationAssetKinds: Set<Kind> = []
        var turnAssetKinds: Set<Kind> = []
        /// Some text asset is longer than the inline budget (rule 1: `read_asset`).
        var hasOversizedTextAsset = false
        /// What the user typed this turn.
        var prompt: String = ""
        /// Model-tool name to its status; a missing name is `.none`.
        var statuses: [String: ModelToolStatus] = [:]
        /// Tools the user declined to install this turn (ruling F).
        var declinedThisTurn: Set<String> = []
        /// The user's enabled non-model tools, in today's order.
        var enabledTools: [String] = []
        var gateAmbiguousTools = false
        /// The chat has a folder attached: read_file, list_directory and search_files need no cue word then (Apple Intelligence).
        var foldersAttached = false
    }

    enum DropReason: Sendable, Equatable {
        case overBudget
        case declinedThisTurn
        /// Candidates exist but none fits this Mac; `list_capabilities` can say why.
        case cantRun(String)
        case notAvailable
        /// The router sees the image itself.
        case routerHasVision
        /// An ambiguous tool the turn does not call for.
        case notCalledFor
    }

    struct Dropped: Sendable, Equatable {
        let name: String
        let reason: DropReason
    }

    struct Output: Sendable, Equatable {
        let tools: [String]
        let dropped: [Dropped]
    }

    // MARK: - Tables

    /// Rule 2: input kind to tools, in the plan's order.
    static let toolsForInputKind: [Kind: [String]] = [
        .image: ["ocr_image", "describe_image", "upscale_image", "segment_image", "estimate_depth", "make_3d_model"],
        .audio: ["transcribe_audio"],
    ]
    /// Rule 3: generator tools, in the plan's order.
    static let generatorTools = ["speak", "translate", "generate_image", "generate_music"]

    /// The non-model tools the policy may withhold.
    static let ambiguousTools: Set<String> = ["fetch_url", "read_clipboard", "write_clipboard", "calculator", "run_javascript", "datetime",
                                              "embed_text", "summarize", "semantic_search"]

    // MARK: - The policy

    static func select(_ input: Input) -> Output {
        var tools: [String] = []
        var dropped: [Dropped] = []
        var seen = Set<String>()

        func offer(_ name: String, status: ModelToolStatus?) {
            guard seen.insert(name).inserted else { return }
            if input.declinedThisTurn.contains(name) { dropped.append(Dropped(name: name, reason: .declinedThisTurn)); return }
            if let status {
                switch status {
                case .ready, .needsDownload: break
                case .cantRun(let reason): dropped.append(Dropped(name: name, reason: .cantRun(reason))); return
                case .none: dropped.append(Dropped(name: name, reason: .notAvailable)); return
                }
            }
            tools.append(name)
        }

        /// A model tool by name, status looked up; the two model-free tools have no status.
        func modelTool(_ name: String) {
            guard let spec = ModelToolSpec.spec(named: name) else { return }
            offer(name, status: spec.task == nil ? nil : (input.statuses[name] ?? ModelToolStatus.none))
        }

        /// Ready before needsDownload, otherwise the plan's order.
        func ordered(_ names: [String]) -> [String] {
            func rank(_ n: String) -> Int {
                switch input.statuses[n] { case .ready?: return 0; case .needsDownload?: return 1; default: return 2 }
            }
            return names.enumerated().sorted { (rank($0.element), $0.offset) < (rank($1.element), $1.offset) }.map(\.element)
        }

        /// The tools of an input kind: `head` is the default tool (image: `ocr_image`; audio: its tool), `later` the other tools of the
        /// kind the prompt calls for (MT4-2b). MT4-6b F2: a cued tool that is ready goes ahead of a default that still needs a download.
        func kindTools(_ kind: Kind) -> (head: [String], later: [String]) {
            var defaults: [String] = [], cued: [String] = []
            for name in ordered(toolsForInputKind[kind] ?? []) {
                guard kind == .image, name != "ocr_image" else { defaults.append(name); continue }
                if name == "describe_image", input.router.hasVision {
                    if seen.insert(name).inserted { dropped.append(Dropped(name: name, reason: .routerHasVision)) }
                    continue
                }
                if imageToolCalled(name, prompt: input.prompt) { cued.append(name) }
            }
            let defaultNeedsDownload = defaults.contains { if case .needsDownload? = input.statuses[$0] { return true } else { return false } }
            guard defaultNeedsDownload else { return (defaults, cued) }
            let readyCued = cued.filter { if case .ready? = input.statuses[$0] { return true } else { return false } }
            return (readyCued + defaults, cued.filter { !readyCued.contains($0) })
        }

        if input.modelToolsEnabled {
            // 1. Always.
            // MT4-7-FIX-6: for Apple Intelligence it is not offered on its own (added below, once the rest is known): any armed tool
            // makes the model refuse long writing, and a turn that calls for no tool should have none.
            if !input.gateAmbiguousTools { modelTool("list_capabilities") }
            if input.hasOversizedTextAsset { modelTool("read_asset") }
            // 2. Input kind of what was attached this turn. Audio: its tool. Image (MT4-2b): `ocr_image` by default; the other
            //    image tools only after the generators below, and only when the prompt calls for them.
            var cuedLater: [String] = []
            for kind in [Kind.image, .audio] where input.turnAssetKinds.contains(kind) {
                let group = kindTools(kind)
                group.head.forEach(modelTool)
                cuedLater += group.later
            }
            // 2b. MT4-7-FIX-4 (B): a prompt that says OCR, or names an image/PDF file path, offers `ocr_image` even with nothing attached.
            if ocrCalled(prompt: input.prompt) { modelTool("ocr_image") }
            // 3. Generators, only when the prompt calls for them (ahead of the cued image tools).
            for name in ordered(generatorTools) where generatorCalled(name, prompt: input.prompt) { modelTool(name) }
            for name in cuedLater { modelTool(name) }
            // 4. Kinds already in the conversation (MT4-6b F1): an earlier turn's kind is treated exactly like this turn's in rule 2:
            //    its default tool, plus only the other tools of the kind the prompt calls for. (The conversation's assets include
            //    this turn's, so only earlier-turn kinds land here.)
            for kind in [Kind.image, .audio] where input.conversationAssetKinds.contains(kind) && !input.turnAssetKinds.contains(kind) {
                let group = kindTools(kind)
                (group.head + group.later).forEach(modelTool)
            }
        }
        // 5. The user's enabled non-model tools fill what is left, in today's order. With model tools on, a name that is also a
        //    model tool (the legacy `ocr_image` / `transcribe_audio`) belongs to rules 1-4, which check its status (MT4-6b F5).
        for name in input.enabledTools {
            if input.modelToolsEnabled, ModelToolSpec.spec(named: name) != nil { continue }
            // MT4-7-FIX-4 (A1): the shell is never offered to either router unless the typed prompt asks to run a command.
            if name == shellToolName, input.modelToolsEnabled || input.gateAmbiguousTools, !shellCalled(prompt: input.prompt) {
                if seen.insert(name).inserted { dropped.append(Dropped(name: name, reason: .notCalledFor)) }
                continue
            }
            // MT4-7-FIX-4 (A1, owner 2026-11-12 option a): for the budgeted router the file tools need a cue (or an attached folder).
            if input.gateAmbiguousTools, fileTools.contains(name),
               !fileToolCalled(name, prompt: input.prompt, foldersAttached: input.foldersAttached) {
                if seen.insert(name).inserted { dropped.append(Dropped(name: name, reason: .notCalledFor)) }
                continue
            }
            if input.gateAmbiguousTools, ambiguousTools.contains(name), !turnCalls(name, prompt: input.prompt) {
                if seen.insert(name).inserted { dropped.append(Dropped(name: name, reason: .notCalledFor)) }
                continue
            }
            offer(name, status: nil)
        }

        // MT4-7-FIX-6 (owner, 2026-11-12), Apple Intelligence only: `list_capabilities` leads when anything else is offered, or on a
        // capability cue; with nothing else the turn gets NO tools (the router then builds a session without any).
        if input.modelToolsEnabled, input.gateAmbiguousTools, !seen.contains("list_capabilities"),
           !tools.isEmpty || capabilitiesCalled(prompt: input.prompt) {
            seen.insert("list_capabilities")
            if input.declinedThisTurn.contains("list_capabilities") {
                dropped.append(Dropped(name: "list_capabilities", reason: .declinedThisTurn))
            } else {
                tools.insert("list_capabilities", at: 0)
            }
        }

        // Budget (the legacy set, with model tools off and the gate off, is never cut: it is "today's" set).
        if input.modelToolsEnabled || input.gateAmbiguousTools, tools.count > input.router.toolBudget {
            for name in tools[input.router.toolBudget...] { dropped.append(Dropped(name: name, reason: .overBudget)) }
            tools = Array(tools.prefix(input.router.toolBudget))
        }
        return Output(tools: tools, dropped: dropped)
    }

    // MARK: - turnCalls (the tool-picking policy)

    /// Does what the user typed call for this tool? Only the nine ambiguous names are ever refused; every other name is true.
    static func turnCalls(_ tool: String, prompt: String) -> Bool {
        let text = prompt.lowercased()
        switch tool {
        case "fetch_url": return matches(text, urlCue)
        case "write_clipboard": return matches(text, writeClipboardCue)
        case "read_clipboard": return !matches(text, writeClipboardCue) && matches(text, readClipboardCue)
        case "calculator": return matches(text, calculatorCue)
        case "run_javascript": return matches(text, javascriptCue)
        case "datetime": return matches(text, dateTimeCue)
        case "embed_text": return matches(text, embedCue)
        case "summarize": return matches(text, summarizeCue)
        case "semantic_search": return matches(text, searchCue)
        default: return true
        }
    }

    /// MT4-2b: does the prompt call for this (non-OCR) image tool?
    static func imageToolCalled(_ tool: String, prompt: String) -> Bool {
        let text = prompt.lowercased()
        switch tool {
        case "describe_image": return matches(text, #"\b(describe|description|caption|what('s| is| are) (in|on|shown|happening)|what do you see|look at|tell me about (this|the) (image|picture|photo))\b"#)
        case "upscale_image": return matches(text, #"\b(upscal\w*|enlarg\w*|super.?resolution|higher resolution|sharpen|increase (the )?resolution)\b"#)
        case "segment_image": return matches(text, #"\b(segment\w*|cut ?out|mask|isolate|outline|remove (the )?background)\b"#)
        // AM-HC: a bare "3d" still means depth, but "3D model", "mesh" or "GLB" is the mesh tool's cue, not this one's.
        case "estimate_depth": return matches(text, #"\b(depth|how far|distance|depth map)\b"#)
            || (matches(text, #"\b3d\b"#) && !matches(text, meshCue))
        case "make_3d_model": return matches(text, meshCue)
        default: return false
        }
    }

    /// AM-HC: a request for a 3D model of the image.
    static let meshCue = #"\b(3d ?(model|mesh|object|asset|print\w*|version)|mesh|glb|gltf|three.dimensional)\b"#

    /// The file tools the policy withholds from the gated (Apple Intelligence) router without a cue.
    static let fileTools: Set<String> = ["read_file", "list_directory", "search_files", "write_file", "edit_file"]

    /// MT4-7-FIX-4 (A1): does the prompt (or an attached folder) call for this file tool?
    /// read/list: a path, name.ext, or file/folder/directory/path; or a folder is attached. search: a search verb with a file cue,
    /// or a folder is attached. write/edit: a write/save/create/edit verb with a file cue (an attached folder alone is not enough).
    static func fileToolCalled(_ tool: String, prompt: String, foldersAttached: Bool) -> Bool {
        let text = prompt.lowercased()
        let fileCue = matches(text, #"(?:^|\s)(?:~|\.{1,2})?/\S+|\b[\w-]+\.[a-z][a-z0-9]{1,4}\b|\b(files?|folders?|director(?:y|ies)|paths?)\b"#)
        switch tool {
        case "read_file", "list_directory": return foldersAttached || fileCue
        case "search_files":
            return foldersAttached || (fileCue && matches(text, #"\b(search\w*|find|grep|look(?:ing)? (?:for|up))\b"#))
        case "write_file", "edit_file":
            return fileCue && matches(text, #"\b(write|save|create|edit|change|modify|update|append|rename|overwrite|replace|rewrite|add)\b"#)
        default: return true
        }
    }

    /// MT4-7-FIX-6: does the prompt ask what the assistant (or the user's models) can do?
    static func capabilitiesCalled(prompt: String) -> Bool {
        matches(prompt.lowercased(), #"(\bwhat (can|could) you (do|help)\b|\bcapabilit\w*|\b(which|what) (models?|tools?)\b|\b(my|your) (models?|tools?)\b|\bcan you\b.{0,40}\b(models?|tools?)\b)"#)
    }

    /// The shell tool's name (`ChatEnvironment.shellToolName`).
    static let shellToolName = "run_shell"

    /// MT4-7-FIX-4 (A1): does the typed prompt ask to run a command? "run/execute a command", "shell", "terminal", "bash"/"zsh",
    /// "command line", or a backticked command line. A bare "run OCR on /path" is not one.
    static func shellCalled(prompt: String) -> Bool {
        matches(prompt.lowercased(), #"(\b(run|execute|exec)\b.{0,24}\b(commands?|cmd)\b|\bshell\b|\bterminal\b|\bbash\b|\bzsh\b|\bcommand.?line\b|`[^`\n]*\S[^`\n]*`)"#)
    }

    /// MT4-7-FIX-4 (B): does the prompt say OCR or name an image / PDF file?
    static func ocrCalled(prompt: String) -> Bool {
        matches(prompt.lowercased(), #"(\bocr\b|\.(jpe?g|png|heic|tiff?|pdf)\b)"#)
    }

    static func generatorCalled(_ tool: String, prompt: String) -> Bool {
        let text = prompt.lowercased()
        switch tool {
        case "speak": return matches(text, #"\b(speak|say (it|this|that) aloud|read (it|this|that|aloud)|out loud|aloud|text.to.speech|narrat\w*|voice)\b"#)
        case "translate": return matches(text, #"\b(translat\w*)\b"#)
        // AM-HC: "make a 3D model of this photo" is not a request to draw; with the mesh cue only the drawing verbs count.
        case "generate_image":
            if matches(text, meshCue) { return matches(text, #"\b(draw|paint|sketch|illustrat\w*)\b"#) }
            return matches(text, #"\b(draw|paint|sketch|illustrat\w*|render|(generate|create|make)\b.{0,20}\b(image|picture|photo|illustration)|(image|picture|photo) of)\b"#)
        case "generate_music": return matches(text, musicCue)
        default: return false
        }
    }

    /// HT-FIX-music-cue: music and sound/ambience requests (en/de/fr nouns). Ordinary "sound" stays out: "sounds good", "sound like",
    /// "sound too formal", "sound check" never match; only "sound(s)/noise/audio of|for", a named ambience, a loop of something
    /// musical, or a generator verb followed by sounds/audio/track/tune/piece. A bare instrument or "loop" is not a cue ("tune a guitar", "for loop").
    static let musicCue = #"\b(music|musique|musik|song|melody|soundtrack|sound effects?|jingle|beat|lo-?fi|ambient|ambience|(sounds?|noise|audio)\s+(of|for)|(nature|rain|ocean|forest|white noise|ambient)\s+sounds?|(drum|bass|beat|audio|music|sound|synth|guitar|piano)\s+loops?|(make|create|generate|compose|produce|play)\b.{0,30}\b(sounds|audio|track|tune|piece))\b"#

    private static let urlCue = #"(https?://|www\.|\b[a-z0-9-]+\.(com|org|net|io|dev|app|ai|edu|gov|co|uk|de|fr|jp|info|me)\b|\b(website|web page|webpage|url|link|web site)\b)"#
    private static let writeClipboardCue = #"\b(copy|put|place|save|write|set|send|add)\b.{0,80}\bclipboard\b|\bcopy (this|that|it)\b"#
    private static let readClipboardCue = #"(\bclipboard\b|\b(what|that|text) i (just )?copied\b|\bpaste what i\b)"#
    private static let calculatorCue = #"(\d\s*[+\-*/×÷^]\s*\d|\d\s+x\s+\d|\d\s*%|\b(calculate|compute|calculator|percent\w*|sum of|square root|multipl\w*|divided?\b|plus|minus|times)\b.*\d|\d.*\b(plus|minus|times|divided by|multiplied by|percent)\b)"#
    private static let embedCue = #"\b(embed\w*|embedding\w*|vectori[sz]\w*|cosine|similarity)\b"#
    private static let summarizeCue = #"\b(summari[sz]\w*|tl;?dr|recap|condense)\b|\b(summary|summaries)\b(?! of (?!(this|that|these|those|it|my|the (text|document|article|attached|following|above|file|page|passage|email|conversation|meeting|chat|notes?|paper|report|transcript|recording|thread))\b))"#
    private static let searchCue = #"(\b(search\w*|index\w*|find (in|across|among)|look (up )?in)\b.{0,60}\b(my |the |our )?(documents?|docs|notes?|files?|library|knowledge base|folder)\b|\bmy (documents?|notes|files)\b|\bsemantic\b)"#
    private static let javascriptCue = #"\b(javascript|node\.?js|(run|execute) (this |the |some |a |my )?(code|script|snippet|js)|(js|script) (snippet|code))\b"#
    private static let dateTimeCue = #"(\bwhat time is it\b|\bwhat('s| is) the (current |exact )?(time|date)\s*(now|today|right now|in [a-z ]+)?\s*[?.!]?\s*$|\bcurrent (time|date)\b|\btoday'?s date\b|\bthe date today\b|\bwhat('s| is) today\b|\bwhat (day|date) (is|of the week is) (it|today|tomorrow|yesterday)\b|\bday of the week\b|\bhow many (days|weeks|months|hours|minutes) (until|till|left|since|before|are left|to go)\b|\bdays? (until|till) )"#

    private static func matches(_ text: String, _ pattern: String) -> Bool {
        text.range(of: pattern, options: .regularExpression) != nil
    }
}
