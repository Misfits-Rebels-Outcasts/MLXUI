import SwiftUI
import Observation
import UniformTypeIdentifiers

@Observable
final class AppState {
    // ── Optional domain hiding ──────────────────────────────────────────────────
    /// Set to `true` to hide the "Video Generation" domain (and every model listed
    /// under it, e.g. WAN 2.1) from the catalog UI. Flip back to `false` to restore.
    static let hideVideoGeneration = true

    /// Set to `true` to hide the "Image Segmentation" domain (and every model listed
    /// under it, e.g. SAM3) from the catalog UI. Mirrors `hideVideoGeneration`.
    static let hideImageSegmentation = false

    /// Set to `true` to hide the "Image Upscaling" domain (and every model listed
    /// under it, e.g. SeedVR2 3B) from the catalog UI. Mirrors `hideVideoGeneration`.
    static let hideSeedVR2 = false

    /// Set to `true` to hide the entire "Flows" section (sidebar, gallery, run views).
    /// When `true`, `galleryEntries` is empty and the section does not render — the app
    /// returns to its pre-Flows behavior exactly. Mirrors `hideVideoGeneration`.
    static let hideFlows = false

    /// Set to `true` to hide the **Automate → AI Workflows** gallery specifically (the
    /// sidebar section and the bundled flow badges), independently of the rest of Flows.
    /// When `true`, `galleryEntries` is empty. Mirrors `hideFlows`.
    static let hideAutomate = false

    /// Set to `true` to **disable** the "My Workflows" shelf on the Automate → AI Workflows
    /// page: the section still renders, but every control in it is non-interactive —
    /// Import Flow, the New Flow badge, and each saved flow's open/export/remove. The two
    /// bundled shelves — Basic Gallery and Advance Gallery — are unaffected.
    static let disableMyWorkflows = false //comeback

    /// Set to `true` to hide the "My Workspace" shelf (the New Workspace badge and every
    /// workspace, bundled or saved) on the Automate → AI Workflows page. Flip to `false`
    /// to show the section.
    static let hideMyWorkspace = true //comeback x

    /// Set to `true` to hide the text-only "Qwen3-Reranker-0.6B" from Browse → Infrastructure. It has no Run screen of its
    /// own; `Rerank` rows still offer it. The Rerank domain itself shows, for Qwen3-VL Reranker 2B. Mirrors `hideQwen359B`.
    static let hideQwenReranker = true

    /// Set to `true` to hide the "Qwen3.5-9B" model badge from Browse → Chat & Text. Only
    /// the text (`llm`) card is hidden — "Qwen3.5-9B Vision" under Vision is a separate
    /// entry and is unaffected. Mirrors `hideVideoGeneration`.
    static let hideQwen359B = false

    /// Set to `true` to hide the "Qwen3.8-27B" (4-bit) model badge from Browse → Chat & Text.
    /// **Only the 4-bit card is hidden** — the community 3-bit card (`Qwen3.8-27B (3-bit)`,
    /// `lukaskremla--Qwen3.8-27B-3bit-MLX`) is a different `id` and is never filtered by this
    /// flag; it is the version an 18–24 GB Mac can actually run and the one Q38-S1…S4 were run
    /// on. Owner ruling D1 (2026-10-03, `RSI/DelegateQwen38Backlog.md` Q38-0) committed it `true`
    /// until smoke row Q38-S5 passed on a 32 GB+ Mac. **Flipped to `false` by the owner on
    /// 2026-10-05 without that smoke**: the owner has no 32 GB+ Mac, the 4-bit differs from the
    /// smoked 3-bit only in `quantization.bits`, and the `ramGB` 26.0 gate keeps it off smaller
    /// Macs. Q38-S5 stays open for the first 32 GB+ user report. Mirrors `hideQwen359B`.
    static let hideQwen3827B = false

    /// Set to `true` to hide the "Advance Gallery" shelf (every bundled flow that isn't
    /// basic) on the Automate → AI Workflows page. My Workflows and Basic Gallery still
    /// render.
    static let hideAdvanceGallery = true //comeback x

    /// Set to `true` to hide **Settings → Providers** and **Settings → Privacy** from the
    /// `SettingsRootView` tab bar. Models and Tools always render regardless of this flag.
    /// `SettingsRootView` also redirects `selectedPane` back to `.models` if a prior launch
    /// left `@AppStorage("settingsPane")` pointed at a now-hidden tab.
    static let hideProvidersPrivacy = false

    /// Set to `true` to hide **every** Local Server capability (RSI/plan-local-server-2026-09.md):
    /// no Serve toggles, no Connect sheet, no Settings → Local Server pane, no menu-bar item, and
    /// the server never listens — even if an earlier launch left models marked as served. Flip to
    /// `false` to ship it. Persisted serve settings are kept, not deleted, so flipping back restores
    /// them. Every surface asks `LocalServerGate.isAvailable`, never this flag directly.
    static let hideLocalServer = false

    /// Set to `true` to hide the Chat sidebar page (MT2-2): no sidebar row, no page. Saved conversations are
    /// kept on disk, and the per-model chat sheet is unaffected. Every Chat surface asks `ChatGate.isAvailable`,
    /// never this flag directly.
    static let hideChat = false

    /// Kill switch for the Local Server's prompt cache (`RSI/DelegatePromptCacheBacklog.md` rule 10,
    /// ruling C1). **Shipped `false` (cache on) at Review PC-A, 2026-10-08.** Set it `true` to switch
    /// the cache off everywhere. Every prompt-cache path asks `PromptCache.isEnabled`, never this
    /// flag, and that also requires the Local Server to be available (`LocalServerGate`).
    static let disablePromptCache = false

    /// Set to `true` to hide the `code` and `improvise` rows from the flow editor's **Flow**
    /// tab capability-flag list. The other three flags (`network`, `offdevice`, `events`)
    /// still render. Does not change what a `.cat` can declare or how `check`/`CapabilityGate`
    /// treat those flags — a flow that already declares `code`/`improvise` keeps doing
    /// whatever it already does; this only hides the two rows from that one list.
    static let hideCodeImprovise = true

    /// Set to `true` to hide steps the picker would otherwise mark `"needs newer support"`
    /// (`TaskAvailability.State.needsNewerSupport`, e.g. "Improvise", "Inpaint") or
    /// `"refused — …"` (`.refusedByChannel`) from the flow editor's **+ Add step** picker
    /// (`FlowStepPickerView`). `.needsSetup` steps (e.g. Web Search without a provider key)
    /// still show, since those genuinely run once set up. Applies everywhere the picker
    /// appears — +New Flow, Duplicate & Edit, and plain Edit all share the same
    /// `FlowStepPickerView` instance, so there is nothing else to gate.
    static let hideNotSupportedSteps = true

    /// Hide individual gallery flows (badges) by gallery number. Numbers are the
    /// `_metadata.json` `number` field (1–94 today), stable across renames. Basic Gallery's
    /// filenames restart at `1-`…`8-` for a friendly per-shelf look, but their `number` values
    /// (**63–65, 70–76 and 78–94**) stay in the single global sequence — hiding by number never
    /// accidentally catches both an Advance Gallery flow and a same-numbered Basic Gallery one.
    /// Ranges read naturally — hide flows 60–69:
    /// `static let hiddenFlowNumbers: Set<Int> = Set(60...69)`
    /// …and also hide flow 50:
    /// `static let hiddenFlowNumbers: Set<Int> = [50] + Set(60...69)` (or `Set([50])`).
    /// Empty = show everything.
    ///
    /// BG-3 (`RSI/DelegateBasicImageFlowsBacklog.md`, owner rulings R3 + R4, 2026-10-10): the
    /// basic set used to be 70–76 only. 63/64/65 moved to the Basic shelf under owner ruling R4
    /// **keeping their numbers**, so the set is no longer one contiguous range — which is
    /// exactly why this list is written out rather than described as a range.
    ///
    /// MP7-R (owner, Boo, 2026-11-01: "Gallery: 60, 66, 69 visible; hide 61, 62, 67, 68. This supersedes the 2026-08-25 hide-60-69 ruling (CFM-R12-FIX-13)."): hide exactly the bundled
    /// 6x flows that the live gate still refuses (67 and 68, the latent/checkpoint pipelines; 61 left the set when FLUX.2 Klein learned to edit photos, 2026-12-23).
    /// `GalleryHiddenFlowsTests` pins the set to that rule, so a flow that becomes runnable (or a new refused one)
    /// shows up as a deliberate change. MC3-8 removed 62 (See Under the Surface): `Estimate Depth` is served by
    /// Depth Anything V2 Small and "Depth Pro" bridges to it with a shown substitution, so the live gate runs it.
    static let hiddenFlowNumbers: Set<Int> = [67, 68]
    
    /// The bundled gallery flows, in gallery order. Empty when `hideFlows` is true.
    var galleryEntries: [GalleryFlowMetadata] = []

    /// The "Basic Gallery" shelf — the simple bundled flows, in gallery order.
    var basicGalleryEntries: [GalleryFlowMetadata] {
        galleryEntries.filter(\.isBasic)
    }

    /// The "Advance Gallery" shelf — every bundled flow that isn't basic.
    var advanceGalleryEntries: [GalleryFlowMetadata] {
        galleryEntries.filter { !$0.isBasic }
    }

    /// CFM-R12-1: the user's saved flows (the "My Workflows" shelf), newest first. Loaded by
    /// `reloadUserFlows()` — never trusted to be current across an editor save.
    private(set) var userFlowEntries: [UserFlowStore.Entry] = []

    /// CFM-R17-3: the workspaces on the "My Workflows" shelf — every non-empty directory
    /// under `workspaces/`: one or more `.cat` files, or (KW-1-2, Q2) no `.cat` at all but
    /// some other content, so Remove can still reach it — plus the bundled ones materialised
    /// on first launch. A directory with nothing in it at all still doesn't list. Loaded by
    /// `reloadWorkspaces()`.
    private(set) var workspaceEntries: [WorkspaceStore.Workspace] = []
    var workspaceImportError: String?
    var workspaceRemoveError: String?

    /// CFM-R17-FIX-1: bundled workspace ids the user has removed. Mirrored from `UserDefaults`
    /// so the shelf and the "Restore bundled workspaces" affordance react; `reloadWorkspaces()`
    /// will not re-materialise these. A *user* workspace never has an entry here.
    private(set) var removedBundledWorkspaceIDs: Set<String> = []

    /// CFM-R12-4: the bundled flows `FlowRunner.canRun` refuses — the gallery's ⚠ badge tells
    /// the truth for every blocked flow (net/staged/agent channels, unported instant tools),
    /// not just the ~10 the metadata's `notRunnableReason` happens to name. Computed on
    /// gallery appear (`refreshGalleryBlocked()`), never at launch.
    private(set) var galleryBlocked: Set<String> = []

    /// My Workflows flows that can't run at all yet — the same hard refusal `galleryBlocked`
    /// flags for bundled flows (language/doors/tools, an unresolvable model, a RAM overrun),
    /// applied to the user's own flows. A flow with a `parseIssue` is excluded here — that's
    /// already its own, more specific ⚠. Computed on gallery appear
    /// (`refreshUserFlowReadiness()`), never at launch.
    private(set) var userFlowBlocked: Set<String> = []

    /// My Workflows flows that parse and aren't blocked, but still name at least one model
    /// that isn't installed yet — the case a Duplicate & Edit copy (or any row's Properties
    /// pointed at an "Available to download" model) leaves with no visible sign until the
    /// flow is opened. Computed alongside `userFlowBlocked`.
    private(set) var userFlowNeedsInstall: Set<String> = []

    var browserData: BrowserData?
    var loadError: String?
    var systemInfo = SystemInfo.detect()

    // Sidebar
    var selectedSection: SidebarItem = .home

    // Filters
    var filterSource: ModelSource?
    var filterRAMLimitGB: Double
    var filterCapabilities: Set<String> = []
    var sortOrder: SortOrder = .ramLowToHigh

    // Run / chat — non-nil presents the Run chat sheet for this model
    var runningModel: ModelEntry?

    // Non-nil presents the registry-driven run sheet (e.g. Whisper ASR) for this model.
    var asrRunModel: ModelEntry?

    // Comparison
    var comparisonSet: [ModelEntry] = []

    /// Catalog id to display name, for the Chat page's per-conversation model badge (MT2-3).
    var catalogDisplayNames: [String: String] {
        var names: [String: String] = [:]
        for model in browserData?.domains.flatMap({ $0.allModels }) ?? [] { names[model.id] = model.displayName }
        for model in importedEntries { names[model.id] = model.displayName }
        return names
    }

    /// Installed models the chat can run (`runnerKind == .llm`), in catalog order, then the imported ones. The Chat page picks
    /// from these.
    var installedChatModels: [ModelEntry] {
        ((browserData?.domains.flatMap { $0.allModels } ?? []) + importedEntries)
            .filter { $0.runnerKind == .llm && installedModelIDs.contains($0.id) }
    }

    /// MT3-3: re-resolve the Chat page's model (Apple Intelligence first when ready; see `ChatDefaultRouter`).
    func refreshChatPage() {
        let catalog = (browserData?.domains.flatMap { $0.allModels } ?? []).filter { $0.runnerKind == .llm }
        chat.refreshPageModel(installedChatModels: installedChatModels, catalog: catalog, totalRAMGB: systemInfo.totalRAMGB,
                              isRunnable: { claimableModelIDs.contains($0.id) })
    }

    // Installation
    var installManager = InstallManager()
    var modelRunner = ModelRunner()
    /// MT2-1: the one API chat views use; the runner above stays the single generation engine.
    @ObservationIgnored lazy var chat = ChatController(runner: modelRunner)
    /// S1-5 — the Local Server's view-model. Only ever used through `LocalServerGate`.
    let localServer = LocalServerController.shared

    // Model module registry — resolves non-LLM models (e.g. Whisper ASR) to their run UI.
    let registry = ModelRegistry()
    var installedModelIDs: Set<String> = []

    /// CFM-R14-2 — the catalog models the registry can claim (`bestModule(for:) != nil`),
    /// precomputed once after `browserData` loads. The nonisolated model-pool derivation
    /// (`TaskModels.derivedModels`) reads this instead of touching the `@MainActor` registry —
    /// the deliberate choice the R14-2 contract offers ("AppState precomputes a claim table
    /// the nonisolated path can read").
    var claimableModelIDs: Set<String> = []
    var installedModels: InstalledModels?
    /// IM-2: the registry records of imported models, by id. Their ids are in `installedModelIDs` too.
    private(set) var importedModels: [String: InstalledModel] = [:]
    /// IM-3: the imported models as entries, by name, so Chat, Serve and the details page treat them like any other model.
    /// Not in `browserData`: Browse and AI Workflows list the catalog only.
    private(set) var importedEntries: [ModelEntry] = []

    private func setImportedModels(_ models: [String: InstalledModel]) {
        importedModels = models
        importedEntries = models.map { ImportedModels.entry(id: $0.key, record: $0.value) }
            .sorted { $0.displayName.localizedStandardCompare($1.displayName) == .orderedAscending }
    }

    /// WW3-1-FIX-1: what flows read as "installed" — `installedModelIDs` (the registry, which uninstall counts
    /// references against and which stays untouched) plus every card whose download's marker exists, so a card that
    /// shares a download with an installed one is ready (see `InstallManager.readyModelIDs`). Every flow-facing
    /// reader uses this; `installedModelIDs` itself is for the registry and the "installed" lists.
    var flowReadyModelIDs: Set<String> {
        installManager.readyModelIDs(registered: installedModelIDs,
                                     catalog: browserData?.domains.flatMap { $0.allModels } ?? [])
    }
    private let installedURL: URL

    // Search
    var showCommandPalette = false
    var searchQuery = ""

    /// Non-nil surfaces a "Remove Flow" failure (unreadable / access denied) as an alert.
    var flowRemoveError: String?

    /// Non-nil surfaces a My Workflows Import failure as an alert.
    var flowImportError: String?

    /// Non-nil surfaces a My Workflows Export failure as an alert.
    var flowExportError: String?

    /// WA-5 (owner ruling Q2, 2026-09-19 — "go with what you recommend"): the whole detail
    /// stack over **one** path, replacing the four independently-set `selectedModel`/
    /// `selectedFlow`/`editingFlow`/`selectedWorkspace` optionals this comment block used to
    /// document. Each was bound to its own root-level `navigationDestination(item:)`
    /// modifier (`MLXUIApp.swift`), and all four attached to the same root `Group` — so
    /// pushing a workspace (`selectedWorkspace`) then a flow inside it (`editingFlow`) left
    /// both non-nil and the stack never reached depth 2: Back from a workspace flow skipped
    /// the workspace and landed on the gallery (`RSI/DelegateWorkspaceAdvisoryBacklog.md`,
    /// root cause 4). `MLXUIApp.swift` now runs one `NavigationStack(path: $appState.route)`
    /// with one `.navigationDestination(for: FlowRoute.self)`. Appending pushes; SwiftUI's
    /// own Back button pops (as does `route.removeLast()`).
    var route: [FlowRoute] = []

    /// A stable identity for the editor's navigation destination.
    struct EditorNavigation: Hashable { var id = UUID() }

    /// Flow ids whose required models are currently downloading. Lives here (not in the
    /// per-view `FlowRunSession`) so the "Installing Models" state survives navigating away
    /// from the flow and back (smoke-30 finding).
    var installingFlowIDs: Set<String> = []

    // R5-5: a `.cat` file the user opened from disk. Non-nil shows `OpenedFlowView`
    // in the Flows detail area. Read-only — parsed + validated, never written.
    var openedCatFlow: OpenedCatFlow?
    var showOpenCatPanel = false
    /// Non-nil surfaces an Open .cat… failure (unreadable / access denied / invalid).
    var openCatFlowError: String?

    init() {
        filterRAMLimitGB = SystemInfo.detect().totalRAMGB
        installedURL = ModelStore.shared.installedRegistryURL
        loadInstalledModels()
        for module in installedModules { module.register(into: registry) }
        if !Self.hideFlows, !Self.hideAutomate {
            galleryEntries = GalleryLoader.loadMetadata()
                .filter { !Self.hiddenFlowNumbers.contains($0.number) }
        }
        reloadUserFlows()
        removedBundledWorkspaceIDs = BundledWorkspaceTombstones.load()
        reloadWorkspaces()
        // MT1-3: the chat's model tools read the catalog and install state as they are at the start of each turn.
        modelRunner.modelToolRuntimeProvider = { [weak self] in self.map { ModelToolRuntime.live(appState: $0) } }
        // MT4-3: the install card downloads through the app's own install path, and only from its button.
        modelRunner.installCoordinator.installer = AppModelInstaller(appState: self)
    }

    /// CFM-R12-1: refresh the "My Workflows" shelf from the flow folder. Called at launch and
    /// every time the gallery reappears, so a just-saved or just-duplicated flow shows up.
    func reloadUserFlows() {
        let bundled = Set(galleryEntries.map(\.flowID))
        userFlowEntries = UserFlowStore.scan(workspace: FlowWorkspace.shared,
                                             bundledFlowIDs: bundled)
    }

    /// CFM-R17-3: materialise every bundled workspace into `workspaces/` (idempotent — a
    /// user's edits are left alone), then refresh the workspace shelf. A bundled workspace's
    /// scratch copy lists like any other, so it is **not** excluded here (unlike a gallery
    /// flow's working directory) — it is a real, editable workspace the user can run.
    func reloadWorkspaces() {
        let ws = FlowWorkspace(root: ModelStore.shared.workspacesDirectory)
        // CFM-R17-FIX-1: a tombstoned bundled workspace is not re-materialised — Remove means
        // removed until the user restores it.
        BundledWorkspaces.prepareAll(into: ws, removed: removedBundledWorkspaceIDs)
        workspaceEntries = WorkspaceStore.scan(workspace: ws)
    }

    /// Delete a workspace's whole directory, refresh the shelf, and clear any navigation
    /// pointing into it. For a *bundled* workspace this also writes a tombstone
    /// (CFM-R17-FIX-1) so `reloadWorkspaces()` does not put it straight back; the user brings
    /// it back with `restoreBundledWorkspaces()`.
    func removeWorkspace(workspaceID: String) {
        do {
            try WorkspaceStore.remove(workspaceID: workspaceID,
                                      workspace: FlowWorkspace(root: ModelStore.shared.workspacesDirectory))
            if BundledWorkspaces.isBundled(workspaceID) {
                removedBundledWorkspaceIDs.insert(workspaceID)
                BundledWorkspaceTombstones.save(removedBundledWorkspaceIDs)
            }
            reloadWorkspaces()
            route.removeAll { entry in
                switch entry {
                case .workspace(let w): return w.workspaceID == workspaceID
                case .flow(let f): return f.workspace?.workspaceID == workspaceID
                case .editor(let t): return t.workspace?.workspaceID == workspaceID
                case .model: return false
                }
            }
        } catch {
            workspaceRemoveError = (error as CustomStringConvertible).description
        }
    }

    /// CFM-R17-FIX-1: bring back every bundled workspace the user has removed. Their flows and
    /// stock corpus are re-materialised on the next `reloadWorkspaces()`; a bundled workspace
    /// the user still has on disk (never removed) is untouched, as is every user workspace.
    func restoreBundledWorkspaces() {
        guard !removedBundledWorkspaceIDs.isEmpty else { return }
        removedBundledWorkspaceIDs.removeAll()
        BundledWorkspaceTombstones.save([])
        reloadWorkspaces()
    }

    /// Delete a user flow's folder from disk, refresh the shelf, and clear any navigation
    /// (detail or editor) that points at it — the current view pops back to the gallery.
    /// Only user flows reach here: the My Workflows shelf and a user flow's list.
    func removeUserFlow(flowID: String) {
        do {
            try UserFlowStore.remove(flowID: flowID, workspace: FlowWorkspace.shared)
            Task { await localServer.setWorkflowServed(flowID, false) }
            reloadUserFlows()
            route.removeAll { entry in
                switch entry {
                case .flow(let f): return f.flowID == flowID
                case .editor(let t): return t.flowID == flowID
                default: return false
                }
            }
        } catch {
            flowRemoveError = (error as CustomStringConvertible).description
        }
    }

    /// CFM-R12-4: recompute which bundled flows are refused (the ⚠ badges) from the **live**
    /// gates — `FlowRunner.canRun` + the model preflight, never a stale metadata string
    /// (CFM-R12-FIX-1). Called when the gallery appears.
    func refreshGalleryBlocked() {
        let catalog = browserData?.domains.flatMap { $0.allModels } ?? []
        var blocked: Set<String> = []
        for flow in galleryEntries {
            if let doc = try? GalleryLoader.loadDocument(flowID: flow.flowID),
               FlowRunnability.refusalReason(for: doc, catalog: catalog,
                                             installed: flowReadyModelIDs,
                                             totalRAMGB: systemInfo.totalRAMGB,
                                             claimableModelIDs: claimableModelIDs) != nil {
                blocked.insert(flow.flowID)
            }
        }
        galleryBlocked = blocked
    }

    /// The My Workflows analogue of `refreshGalleryBlocked()` — same two gates
    /// (`FlowRunner.canRun`, then `FlowPreflight.blockedReason`), same order, applied to the
    /// user's own saved flows instead of the bundled ones. Also captures, for a flow that
    /// clears both gates, whether it still has a model to download — `FlowPreflight`'s
    /// `downloadSet`, the same thing that drives the editor's "Install Required Models"
    /// button — so the badge can show it before the flow is even opened. Called when the
    /// gallery appears.
    func refreshUserFlowReadiness() {
        let catalog = browserData?.domains.flatMap { $0.allModels } ?? []
        var blocked: Set<String> = []
        var needsInstall: Set<String> = []
        for entry in userFlowEntries {
            guard entry.parseIssue == nil, let doc = try? UserFlowStore.loadDocument(entry: entry) else { continue }
            if case .notRunnable = FlowRunner.canRun(doc) {
                blocked.insert(entry.flowID)
                continue
            }
            let preflight = FlowPreflight.run(doc, catalog: catalog, installedModelIDs: flowReadyModelIDs,
                                              totalRAMGB: systemInfo.totalRAMGB, claimableModelIDs: claimableModelIDs)
            if FlowPreflight.blockedReason(preflight, totalRAMGB: systemInfo.totalRAMGB) != nil {
                blocked.insert(entry.flowID)
            } else if !preflight.downloadSet.isEmpty {
                needsInstall.insert(entry.flowID)
            }
        }
        userFlowBlocked = blocked
        userFlowNeedsInstall = needsInstall
    }

    // ── Visible sidebar sections ──
    var visibleSections: [SidebarSection] {
        guard let data = browserData else { return [] }
        return data.sidebarSections.filter { $0.modelCount(in: data) > 0 }
    }

    /// Domain ids for a browse section, minus domains hidden by `hideVideoGeneration` /
    /// `hideImageSegmentation` / `hideSeedVR2`.
    private func domainIDsForSection(_ sectionID: String) -> [String] {
        guard let data = browserData else { return [] }
        let ids = data.sidebarSections.first(where: { $0.id == sectionID })?.domainIds ?? []
        return ids.filter {
            !(Self.hideVideoGeneration && $0 == "videogen")
                && !(Self.hideImageSegmentation && $0 == "segmentation")
                && !(Self.hideSeedVR2 && $0 == "upscale")
        }
    }

    // ── Sources actually present in the catalog ──
    // The bundled catalog is mlx-only today, so the source picker collapses to a
    // single option (and the UI hides it). Computed from the data so it adapts if
    // non-mlx models are ever added.
    var availableSources: [ModelSource] {
        guard let data = browserData else { return [] }
        let present = Set(data.domains.flatMap { $0.allModels }.map { $0.source })
        return [.mlx, .coreai, .coreml, .research].filter { present.contains($0) }
    }

    // ── Installed models (catalog entries the user has downloaded) ──
    var installedEntries: [ModelEntry] {
        guard let data = browserData else { return [] }
        var seen = Set<String>()
        return data.domains.flatMap { $0.allModels }
            .filter { installedModelIDs.contains($0.id) }
            .filter { seen.insert($0.id).inserted }
            .sorted { $0.displayName.localizedStandardCompare($1.displayName) == .orderedAscending }
    }

    // ── RAM slider upper bound, scaled to this machine ──
    var ramSliderMax: Double {
        max(8, systemInfo.totalRAMGB.rounded(.up))
    }

    // ── Filtered models ──
    var filteredModels: [ModelEntry] {
        guard let data = browserData else { return [] }
        var models: [ModelEntry] = []
        if case .browse(let sectionID) = selectedSection {
            let domainIds = domainIDsForSection(sectionID)
            for domain in data.domains where domainIds.contains(domain.id) {
                models.append(contentsOf: domain.allModels)
            }
            if Self.hideQwen359B {
                models.removeAll { $0.id == "mlx-community--Qwen3.5-9B-MLX-4bit" }
            }
            if Self.hideQwenReranker {
                models.removeAll { $0.id == "mlx-community--Qwen3-Reranker-0.6B-4bit" }
            }
            if Self.hideQwen3827B {
                models.removeAll { $0.id == "mlx-community--Qwen3.8-27B-4bit" }
            }
        }
        if let source = filterSource {
            models = models.filter { $0.source == source }
        }
        if !filterCapabilities.isEmpty {
            models = models.filter { model in
                guard let tags = model.taskTags else { return false }
                return !filterCapabilities.isDisjoint(with: Set(tags))
            }
        }
        models.sort(by: sortOrder.comparator)
        return models
    }

    // ── Grouped models ──
    var groupedModels: [(domain: DomainNode, models: [ModelEntry])] {
        guard let data = browserData else { return [] }
        var result: [(DomainNode, [ModelEntry])] = []
        if case .browse(let sectionID) = selectedSection {
            let domainIds = domainIDsForSection(sectionID)
            let modelSet = Set(filteredModels.map { $0.id })
            for domain in data.domains where domainIds.contains(domain.id) {
                for leaf in domain.leafDomains {
                    let leafModels = (leaf.models?.filter { modelSet.contains($0.id) } ?? [])
                        .sorted(by: sortOrder.comparator)
                    if !leafModels.isEmpty {
                        result.append((leaf, leafModels))
                    }
                }
            }
        }
        return result
    }

    // ── Available capabilities for current section ──
    var availableCapabilities: [String] {
        var tags = Set<String>()
        if case .browse = selectedSection {
            for m in filteredModels {
                if let t = m.taskTags { tags.formUnion(t) }
            }
        }
        return Array(tags).sorted()
    }

    // ── Model count label ──
    var modelCountLabel: String {
        let count = filteredModels.count
        let dimmed = filteredModels.filter { $0.ramGB > filterRAMLimitGB }.count
        if dimmed > 0 {
            return "\(count) models · \(dimmed) exceed RAM"
        }
        return "\(count) models"
    }

    // ── Load ──
    func loadBrowserData() {
        // Load the curated MVP catalog (browser.json).
        guard let url = RuntimeResources.url(forResource: "browser", withExtension: "json") else {
            loadError = "browser.json not found in bundle"
            return
        }
        do {
            let data = try Data(contentsOf: url)
            let decoder = JSONDecoder()
            browserData = try decoder.decode(BrowserData.self, from: data)
            recomputeClaimableModelIDs()
            // MoC-5-FIX-1: `loadInstalledModels()` first ran in `init()` before the catalog
            // existed, so any card whose on-disk directory is repo-keyed away from its own id
            // (`Qwen3.5 9B Vision`, sharing the `Qwen3.5 9B` download) was checked at the
            // wrong path and dropped. Re-run now that the catalog can map id → repo; a
            // second pass is a no-op for every card that was already resolved (MoC-5-3).
            loadInstalledModels()
            loadFilters()
        } catch let DecodingError.keyNotFound(key, context) {
            let path = context.codingPath.map { $0.stringValue }.joined(separator: " → ")
            loadError = "Missing key '\(key.stringValue)' at \(path)"
            print("DECODE ERROR: \(loadError!)")
            print("  Context: \(context.debugDescription)")
        } catch let DecodingError.typeMismatch(type, context) {
            let path = context.codingPath.map { $0.stringValue }.joined(separator: " → ")
            loadError = "Type mismatch: expected \(type) at \(path)"
            print("DECODE ERROR: \(loadError!)")
            print("  Context: \(context.debugDescription)")
        } catch let DecodingError.valueNotFound(type, context) {
            let path = context.codingPath.map { $0.stringValue }.joined(separator: " → ")
            loadError = "Null value for non-optional \(type) at \(path)"
            print("DECODE ERROR: \(loadError!)")
            print("  Context: \(context.debugDescription)")
        } catch let DecodingError.dataCorrupted(context) {
            let path = context.codingPath.map { $0.stringValue }.joined(separator: " → ")
            loadError = "Corrupted data at \(path): \(context.debugDescription)"
            print("DECODE ERROR: \(loadError!)")
        } catch {
            loadError = "Failed to parse: \(error.localizedDescription)"
            print("DECODE ERROR: \(error)")
        }
    }

    /// CFM-R14-2 — recompute which catalog models the registry can claim. Called after
    /// `browserData` decodes (the registry is populated at init). The claim table is what the
    /// nonisolated model-pool derivation reads instead of the `@MainActor` registry.
    func recomputeClaimableModelIDs() {
        let catalog = browserData?.domains.flatMap { $0.allModels } ?? []
        claimableModelIDs = Set(catalog.filter { registry.bestModule(for: $0) != nil }.map(\.id))
    }

    // ── Installed models persistence ──
    func loadInstalledModels() {
        print("[AppState] Loading installed from \(installedURL.path)")
        guard FileManager.default.fileExists(atPath: installedURL.path),
              let data = try? Data(contentsOf: installedURL) else {
            print("[AppState] No installed.json found")
            return
        }
        installedModels = try? JSONDecoder().decode(InstalledModels.self, from: data)
        if let models = installedModels?.models {
            print("[AppState] Loaded \(models.count) models from registry: \(models.keys)")
            // MoC-5-FIX-1: at launch this runs from `init()` before `browserData` is decoded,
            // so `catalog` is empty and every id resolves card-keyed (correct for the 38
            // single-card entries). `loadBrowserData()` re-runs this once the catalog exists,
            // which is when a shared-repo card (`Qwen3.5 9B Vision`) gets resolved by repo.
            let catalog = browserData?.domains.flatMap { $0.allModels } ?? []
            installedModelIDs = installManager.loadInstalled(modelIDs: Set(models.keys), catalog: catalog)
            setImportedModels(ImportedModels.records(in: models).filter { installedModelIDs.contains($0.key) })
            print("[AppState] Verified \(installedModelIDs.count) still on disk")
        }
    }

    func saveInstalledModels() {
        installManager.saveRegistry(installedIDs: installedModelIDs, browserData: browserData, imported: importedModels)
    }

    /// IM-2: the files are already in place (`ModelImporter.run`); this records them.
    func registerImportedModel(_ model: ImportedModel) {
        var models = importedModels
        models[model.id] = InstalledModel(
            installedAt: ISO8601DateFormatter().string(from: Date()), variant: model.hfModelID, path: "models/\(model.id)",
            sizeBytes: model.sizeBytes, source: InstalledModel.importedSource, displayName: model.displayName,
            originalPath: model.originalPath)
        setImportedModels(models)
        installedModelIDs.insert(model.id)
        saveInstalledModels()
    }

    /// Removes the app's copy. The folder it was imported from is not touched.
    func uninstallImportedModel(_ id: String) {
        guard let model = importedModels[id] else { return }
        installManager.uninstallImported(id)
        // Its page has nothing to go back to: there is no download to offer.
        route.removeAll { if case .model(let shown) = $0 { shown.id == id } else { false } }
        setImportedModels(importedModels.filter { $0.key != id })
        installedModelIDs.remove(id)
        saveInstalledModels()
        Task { await localServer.modelUninstalled(model.variant) }
    }

    func installModel(_ model: ModelEntry) {
        guard ModelSupport.installationUnavailableReason(for: model) == nil else { return }   // TRELLIS.2: until AM4e
        guard !ImportedModels.isImported(hfModelID: model.hfModelId) else { return }    // there is no such repository
        installManager.install(model) { [weak self] modelId in
            self?.installedModelIDs.insert(modelId)
            self?.saveInstalledModels()
        }
    }

    func cancelInstall(_ model: ModelEntry) {
        installManager.cancel(model)
    }

    /// MoC-5-2: reference-counted — `installManager.uninstall` derives whether another
    /// installed card shares this model's HF repo from the live catalog + the current
    /// installed-ids set, both already at hand here.
    func uninstallModel(_ model: ModelEntry) {
        if importedModels[model.id] != nil { return uninstallImportedModel(model.id) }
        let catalog = browserData?.domains.flatMap { $0.allModels } ?? []
        installManager.uninstall(model, catalog: catalog, installedModelIDs: installedModelIDs)
        installedModelIDs.remove(model.id)
        saveInstalledModels()
        // S1-5d: an uninstalled model is no longer served (nor loaded).
        let hfModelID = model.hfModelId
        Task { await localServer.modelUninstalled(hfModelID) }
    }

    func runModel(_ model: ModelEntry) {
        // LLMs open the chat sheet. Everything else routes through the registry: a
        // registered module (e.g. Whisper ASR) opens its run sheet; otherwise fall back
        // to the legacy ModelRunner, which shows the "unsupported" alert.
        // MC2: dispatch on the corrected `runnerKind`, never `modelType`. TranslateGemma is cataloged as `.llm`
        // (text-only Gemma 3) but routes as `.translate`, so testing `modelType` here would open the chat sheet
        // and bypass its module — the exact collision Trap 5 warns about.
        if model.runnerKind == .llm {
            chat.acquire(.bench, model: model)
            runningModel = model
        } else if registry.bestModule(for: model) != nil {
            asrRunModel = model
        } else {
            modelRunner.run(model)
        }
    }

    /// `false` when the user declined the "stop keeping a served model ready?" question (SC-5a-b).
    @discardableResult
    func sendPrompt(_ text: String, attachments: [URL] = []) async -> Bool {
        guard runningModel != nil else { return true }
        return await chat.send(text, attachments: attachments, from: .bench)
    }

    /// HC-FIX-1 (ruling I): land on Home from anywhere. Selecting Home when it is already selected changes nothing by
    /// itself, so a pushed model/flow/workspace page would stay on top; this drops those too (`HomeRoutePolicy`).
    func goHome() {
        selectedSection = .home
        route = HomeRoutePolicy.remaining(route)
    }

    /// MT2-5: the chat sheet's "Open in Chat". The caller dismisses the sheet; this hands the conversation over and
    /// selects the Chat item. `false` (nothing changed) when the gate is closed or the sheet is waiting.
    @discardableResult
    func openBenchInChat() -> Bool {
        guard chat.openBenchInChat(installedChatModels: installedChatModels) else { return false }
        goHome()
        return true
    }

    /// MT4-5: a Run UI's "Ask in Chat". Writes the result to a file, starts a new Chat-page conversation with it waiting
    /// in the composer, and selects the Chat item. `false` (nothing changed) when the gate is closed, a turn is running or
    /// the file could not be written. The caller dismisses its sheet on `true`.
    @discardableResult
    func askInChat(_ result: AskInChatResult) -> Bool {
        guard chat.canAskInChat, let file = try? result.writeTemporaryFile() else { return false }
        guard chat.askInChat(files: [file]) else { return false }
        goHome()
        return true
    }

    func stopModel() {
        chat.stop(from: .bench)
    }

    // ── Comparison ──
    func toggleComparison(_ model: ModelEntry) {
        if let idx = comparisonSet.firstIndex(where: { $0.id == model.id }) {
            comparisonSet.remove(at: idx)
        } else if comparisonSet.count < 5 {
            comparisonSet.append(model)
        }
    }

    func isInComparison(_ model: ModelEntry) -> Bool {
        comparisonSet.contains(where: { $0.id == model.id })
    }

    func resetFilters() {
        filterSource = nil
        filterRAMLimitGB = systemInfo.totalRAMGB
        filterCapabilities = []
        saveFilters()
    }

    func saveFilters() {
        let defaults = UserDefaults.standard
        defaults.set(filterSource?.rawValue, forKey: "filterSource")
        defaults.set(filterRAMLimitGB, forKey: "filterRAMLimitGB")
        defaults.set(Array(filterCapabilities), forKey: "filterCapabilities")
        defaults.set(sortOrder.rawValue, forKey: "sortOrder")
    }

    func loadFilters() {
        let defaults = UserDefaults.standard
        if let raw = defaults.string(forKey: "filterSource") {
            filterSource = ModelSource(rawValue: raw)
        }
        filterRAMLimitGB = defaults.double(forKey: "filterRAMLimitGB")
        if filterRAMLimitGB < 2 { filterRAMLimitGB = systemInfo.totalRAMGB }
        if let caps = defaults.array(forKey: "filterCapabilities") as? [String] {
            filterCapabilities = Set(caps)
        }
        if let raw = defaults.string(forKey: "sortOrder"),
           let order = SortOrder(rawValue: raw) {
            sortOrder = order
        }
    }

    // ── R5-5: Open .cat… ──────────────────────────────────────────────────────────

    /// Parse + validate a `.cat` file from disk and stage it as `openedCatFlow`.
    /// `bookmarkData` (if any) is kept so a later launch can re-grant access; the file's
    /// contents are captured here, so the security-scoped access can be released after.
    /// Throws `OpenCatFlowError` on any failure — the caller surfaces `description`.
    func openCatFlow(at url: URL, bookmarkData: Data? = nil) throws {
        let rawText: String
        do {
            rawText = try String(contentsOf: url, encoding: .utf8)
        } catch {
            throw OpenCatFlowError.unreadable(path: url.path, reason: error.localizedDescription)
        }
        let parsed: ParsedFlow
        do {
            parsed = try CatParser.parseForValidation(rawText)
        } catch {
            throw OpenCatFlowError.parseFailed(path: url.path, message: String(describing: error))
        }
        openedCatFlow = OpenedCatFlow(
            url: url,
            displayName: url.deletingPathExtension().lastPathComponent,
            rawText: rawText,
            parsed: parsed,
            issues: FlowValidator.checkFlow(parsed, registry: CuratedManifest.installedFlowRegistry()),
            bookmarkData: bookmarkData
        )
    }

    /// Present the read-only Open panel, then parse + validate the picked file.
    /// A security-scoped bookmark is created so the choice survives a relaunch.
    func presentOpenCatPanel() {
        let panel = NSOpenPanel()
        panel.title = "Open a CAT Flow"
        panel.prompt = "Open"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        let catType = UTType(filenameExtension: "cat") ?? .plainText
        let catPipelineType = UTType(filenameExtension: "catpipeline") ?? .plainText
        panel.allowedContentTypes = [.plainText, .data, catType, catPipelineType]
        panel.begin { [weak self] response in
            guard response == .OK, let self, let url = panel.url else { return }
            let accessed = url.startAccessingSecurityScopedResource()
            defer { if accessed { url.stopAccessingSecurityScopedResource() } }
            var bookmark: Data?
            do {
                bookmark = try url.bookmarkData(
                    options: .withSecurityScope,
                    includingResourceValuesForKeys: nil,
                    relativeTo: nil
                )
            } catch {
                bookmark = nil  // non-fatal: the file is still readable this session
            }
            do {
                try self.openCatFlow(at: url, bookmarkData: bookmark)
            } catch {
                self.openCatFlowError = (error as CustomStringConvertible).description
            }
        }
    }
}

// ── Supporting Types ──

enum SidebarItem: Hashable {
    case home
    /// Offered only in MLXUI's own apps (`EnvironmentValues.offersWhatsNew`).
    case whatsNew
    case browse(String)
    case overview
    case aiWorkflows
    /// SC-4b: the Local Server screen; offered only while `LocalServerGate.isEnabled`.
    case server
    var isHome: Bool { if case .home = self { return true }; return false }
}

/// A gallery flow selected from the "AI Workflows" badge grid, pushed onto the detail
/// stack so the sidebar selection ("AI Workflows") stays highlighted and a back button
/// is available.
struct FlowSelection: Hashable, Identifiable {
    let flowID: String
    /// CFM-R12-1: whether this is a user flow (the shelf) or a bundled gallery flow.
    let isUserFlow: Bool
    /// CFM-R17-3: set when this flow lives inside a workspace — `FlowListView` then resolves
    /// its `.cat` paths against the shared workspace directory, not `flows/<flowID>/`.
    let workspace: WorkspaceRef?
    /// CFM-R17-4: `FlowListView` runs the flow once as soon as it loads — the workspace
    /// index card's Build / Ask verbs open the flow and start it.
    let autoRun: Bool

    init(flowID: String, isUserFlow: Bool = false, workspace: WorkspaceRef? = nil,
         autoRun: Bool = false) {
        self.flowID = flowID
        self.isUserFlow = isUserFlow
        self.workspace = workspace
        self.autoRun = autoRun
    }

    var id: String {
        let run = autoRun ? "!" : ""
        if let workspace { return "w\(run)-\(workspace.workspaceID)/\(workspace.flowFile)" }
        return "\(isUserFlow ? "u" : "g")\(run)-\(flowID)"
    }
}

/// WA-5 — one case per detail-stack destination, replacing the four independently-toggled
/// optionals `AppState.route`'s doc comment describes. `Hashable` for
/// `NavigationStack(path:)`; each payload type was already `Hashable` (`ModelEntry`,
/// `FlowSelection`, `FlowEditTarget`, `WorkspaceStore.Workspace`), so this is a pure
/// regrouping, not a new identity scheme.
enum FlowRoute: Hashable {
    case model(ModelEntry)
    case flow(FlowSelection)
    case editor(FlowEditTarget)
    case workspace(WorkspaceStore.Workspace)
}

extension [FlowRoute] {
    /// WA-5 — the editor target on top of the stack, or nil. Lets a view's
    /// `.onChange(of: appState.route)` ask "did the editor I opened just close" the same way
    /// it used to ask `appState.editingFlow == nil`, without reaching into route internals.
    var topEditor: FlowEditTarget? {
        if case .editor(let target)? = last { return target }
        return nil
    }
}

enum SortOrder: String, CaseIterable, Identifiable {
    case ramLowToHigh, ramHighToLow, name
    var id: String { rawValue }
    var label: String {
        switch self {
        case .ramLowToHigh: "RAM: Low→High"
        case .ramHighToLow: "RAM: High→Low"
        case .name: "Name"
        }
    }
    func comparator(_ a: ModelEntry, _ b: ModelEntry) -> Bool {
        switch self {
        case .ramLowToHigh: a.ramGB < b.ramGB
        case .ramHighToLow: a.ramGB > b.ramGB
        case .name: a.displayName.localizedStandardCompare(b.displayName) == .orderedAscending
        }
    }
}

struct InstalledModels: Codable {
    var version: Int
    var models: [String: InstalledModel]
}

struct InstalledModel: Codable {
    let installedAt: String
    let variant: String
    let path: String
    let sizeBytes: Int
    /// IM-2: set only on a model the person imported from their own folder. The catalog doesn't know it, so its name lives
    /// here. All three are absent in files written before imports existed.
    var source: String?
    var displayName: String?
    /// Where it was imported from. For display only; the app keeps its own copy and never reads this path.
    var originalPath: String?

    static let importedSource = "imported"
}
