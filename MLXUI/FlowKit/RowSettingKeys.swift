/// AS-2 / AS-3 (AS-R3) — the thin lookup behind the Step tab's *Add a setting…* menu: a row →
/// the ordered key sets on the types that read its settings. No key is typed here; each set
/// carries the file and line that reads it. Tool, human, Improvise and trigger rows are looked
/// up by task name (`keys(for:)`); a model row depends on its model too (`menu(for:catalog:)`).
nonisolated enum RowSettingKeys {
    /// Empty for a task this table doesn't list. The tool rows that take no fixed `key=value`
    /// setting are not listed: the other `Read *`/`Save *` rows and `Save`/`Read Context` read only
    /// the path (File section / File name box); `Count`, `Compare` and `Calculate` read a bare word
    /// or nothing; `Template`'s settings string is the whole pattern; `Set Field`/`Append Row` read
    /// every `column=value` pair, so no fixed set exists; `Stage Print` refuses any setting;
    /// `Stage Send`/`Stage Post` read only a bare destination; `Count Context`, `Detect Pose`,
    /// `Extract Audio`, `Mux` and `Join Video` read none.
    static func keys(for task: String) -> [String] {
        switch task {
        case "Replace": return ReplaceSettings.knownKeys
        case "Save File": return SaveFileSettings.keys
        case "Make PDF": return MakePdfSettings.keys
        case "Read Barcode": return BarcodeSettings.readKeys
        case "Make Barcode": return BarcodeSettings.makeKeys

        case "Split": return SplitTool.settingKeys
        case "Filter": return FilterTool.settingKeys
        case "Dedupe": return DedupeTool.settingKeys
        case "Sort": return SortTool.settingKeys
        case "Extract": return ExtractTool.settingKeys
        case "Join Text": return JoinTextTool.settingKeys
        case "Diff": return DiffTool.settingKeys

        case "Read Images": return ReadImagesTool.settingKeys
        case "Read Files": return ReadFilesTool.settingKeys
        case "Save Images": return SaveImagesTool.settingKeys

        case "Web Fetch": return WebFetchTool.settingKeys
        case "HTTP Get": return HTTPGetTool.settingKeys
        case "Fetch Feed": return FetchFeedTool.settingKeys
        case "Download File": return DownloadFileTool.settingKeys
        case "Web Search": return WebSearchTool.settingKeys

        case "Resize": return ResizeTool.settingKeys
        case "Crop": return CropTool.settingKeys
        case "Convert": return ConvertTool.settingKeys
        case "Watermark": return WatermarkTool.settingKeys
        case "Overlay Text": return OverlayTextTool.settingKeys
        case "Contact Sheet": return ContactSheetTool.settingKeys
        case "Extract Frame": return ExtractFrameTool.settingKeys
        case "Trim": return TrimTool.settingKeys
        case "Detect Edges": return DetectEdgesTool.settingKeys
        case "Range": return RangeTool.settingKeys
        case "Chart": return ChartTool.settingKeys

        case "Store Index": return StoreIndexTool.settingKeys
        case "Retrieve": return RetrieveTool.settingKeys
        case "Keyword Search": return KeywordSearchTool.settingKeys

        case "Read CSV": return TableTool.readCSVKeys
        case "Read JSON": return TableTool.readJSONKeys
        case "Query Table": return TableTool.queryTableKeys
        case "Table to Text": return TableTool.tableToTextKeys
        case "Merge Record": return TableTool.mergeRecordKeys
        case "Store Read": return StoreTool.storeReadKeys
        case "Store Query": return StoreTool.storeQueryKeys
        case "Store Write": return StoreTool.storeWriteKeys

        case "Ask Human", "Human Input": return FlowValidator.humanSettingKeys
        case "Improvise": return FlowValidator.improviseSettingKeys
        case "On File": return FlowArmSession.onFileSettingKeys + FlowValidator.rateBudgetSettingKeys
        case "On Schedule": return FlowArmSession.onScheduleSettingKeys + FlowValidator.rateBudgetSettingKeys
        case "On Flow": return FlowValidator.rateBudgetSettingKeys
        default: return []
        }
    }
}

// MARK: - AS-3: model rows

nonisolated extension RowSettingKeys {
    /// Shown where the menu would be on a model row that names no model.
    static let chooseModelMessage = "Choose a model first"

    /// A model row with no model can't run, so there is nothing to offer yet. `Text to Table` is the
    /// exception: `RealExecutor.runTextToTable` runs it without one.
    static func needsModelChoice(for row: Row) -> Bool {
        guard row.model == nil, let desc = TaskCatalog.get(row.task ?? ""), desc.taskClass == .model else { return false }
        return desc.refName != "engines.llm.text_to_table"
    }

    /// The menu for `row`, branching in `RealExecutor`'s own dispatch order: system slot, provider
    /// slot, decider, then the model's runner kind and the task's ref name. A model's manifest
    /// settings are offered only where the path it takes reads them; a name that doesn't resolve
    /// offers nothing.
    static func menu(for row: Row, catalog: [ModelEntry]) -> [String] {
        let task = row.task ?? ""
        guard let desc = TaskCatalog.get(task) else { return [] }
        guard desc.taskClass == .model else { return keys(for: task) }
        guard let display = row.model else {
            return desc.refName == "engines.llm.text_to_table" ? TextToTableStage.settingKeys : []
        }
        guard case .runnable(let slot, _, _) = CatalogBridge.resolve(display, catalog: catalog) else { return [] }
        let isDecider = TaskCatalog.deciderTasks[task] != nil
        switch slot {
        case .system:
            // Apple Foundation Models runs deciders and framed tasks, and refuses the rest. It reads
            // nothing but the frame's own placeholders.
            guard !isDecider, desc.refKind == .frame else { return [] }
            return FrameRenderer.settingKeys(forFrame: desc.refName)
        case .provider(let ref):
            guard task != "Think" else { return [] }   // refused by `runProviderDecider`
            let frameKeys = !isDecider && desc.refKind == .frame
                ? FrameRenderer.settingKeys(forFrame: desc.refName).filter { accepts($0, ref.manifest) }
                : []
            return frameKeys + mapped(RealExecutor.providerMaxTokensReads, ref.manifest)
        case .cataloged(let model):
            // A local decider reads no `key=value` setting.
            return isDecider ? [] : localMenu(desc, model: model, manifest: manifest(for: display))
        }
    }

    /// `RealExecutor.runModel`'s branches, in its order, then `stageConfig`'s.
    private static func localMenu(_ desc: TaskDescriptor, model: ModelEntry, manifest: CuratedManifest?) -> [String] {
        switch desc.refName {
        case "engines.llm.text_to_table": return TextToTableStage.settingKeys
        case "engines.llm.extract_structured": return []        // the settings string is the column schema
        case "engines.diarize.identify_speakers": return []     // refuses any setting
        case "engines.asr.align": return declared(AlignRowRequest.acceptedSettings, manifest)
        case "engines.forecast.forecast": return declared(ForecastRowRequest.acceptedSettings, manifest)
        default: break
        }
        let llm = mapped(RealExecutor.llmRunConfigReads, manifest)
        if model.runnerKind == .translate { return TranslateRowRequest.settingKeys + llm }
        if model.runnerKind == .redact { return mapped(RedactRowSettings.keys, manifest) }
        if desc.refKind == .frame {
            let frameKeys = FrameRenderer.settingKeys(forFrame: desc.refName)
                .filter { key in manifest.map { accepts(key, $0) } ?? true }
            return frameKeys + llm
        }
        if desc.refName.hasPrefix("engines.rerank.") { return RealExecutor.rerankSettingKeys }
        switch desc.refName {
        case "engines.tts.speak": return declared(RealExecutor.speakSettingKeys, manifest)
        case "engines.asr.transcribe": return RealExecutor.transcribeSettingKeys
        case "engines.audio_clean.clean_audio", IsolateVocalsRow.refName, RemoveSilenceRow.refName, VectorizeImageRow.refName, EraseObjectRow.refName, "engines.colorize.colorize_image", "engines.denoise.denoise_photo", DetectObjectsRow.refName, "engines.dewarp.flatten_page", "engines.matte.remove_background", "engines.diffusion.estimate_depth": return []   // refuse settings
        case "engines.trellis2.reconstruct":
            return model.runnerKind == .mesh ? declared(RealExecutor.meshSettingKeys, manifest) : []
        case "engines.llm.generate": return llm
        default: break
        }
        guard desc.refName.hasPrefix("engines.diffusion.") else { return [] }
        let klein = Flux2KleinBooking.isKlein(model) ? RealExecutor.kleinSettingKeys : []
        if desc.refName == PhotoEditRow.refName {
            guard !klein.isEmpty else { return [] }
            let strength = desc.name == "Edit Image" ? RealExecutor.editImageSettingKeys : []
            return declared(RealExecutor.diffusionSettingKeys + strength + klein, manifest)
        }
        return declared(RealExecutor.diffusionSettingKeys + klein, manifest)
    }

    /// The curated manifest the executor reads for this name (`llmRunConfig`, `redactCategories`).
    private static func manifest(for display: String) -> CuratedManifest? {
        CatalogBridge.entry(for: display).flatMap { CuratedManifest.load(manifestFile: $0.manifestFile) }
    }

    /// The reads the manifest declares under the same name.
    private static func declared(_ reads: [String], _ manifest: CuratedManifest?) -> [String] {
        reads.filter { manifest?.settings[$0] != nil }
    }

    /// The row keys whose engine argument name (`maps_to`, else the key itself) is one of `reads`.
    private static func mapped(_ reads: [String], _ manifest: CuratedManifest?) -> [String] {
        reads.compactMap { read in
            manifest?.settings.first { ($0.value.mapsTo ?? $0.key) == read }?.key
        }
    }

    /// Whether `resolveEngineSettings` lets `key` through: it checks nothing when the manifest
    /// declares no setting, and otherwise refuses an undeclared key.
    private static func accepts(_ key: String, _ manifest: CuratedManifest) -> Bool {
        manifest.settings.isEmpty || manifest.settings[key] != nil
    }
}

// MARK: - SH-4: the path behind a model row's menu

/// The branch `menu` takes for a model row, for the help that describes it (owner ruling SH-Q5).
nonisolated struct ModelRowReading: Sendable {
    enum Path: Sendable, Equatable {
        case textToTable, system, provider, align, translate, redact, frame, rerank, speak, transcribe, generate, diffusion, photoEdit
        case mesh, forecast
    }

    let path: Path
    /// The catalog entry the row loads; nil without a model, on Apple's slot and on a provider.
    var model: ModelEntry? = nil
    /// The manifest the path reads the row's settings against.
    var manifest: CuratedManifest? = nil
    var provider: ProviderModelRef? = nil
}

nonisolated extension RowSettingKeys {
    /// `menu`'s branches, in its order, naming the path instead of the keys; nil where no branch offers any. A test holds
    /// the two together for every task and model.
    static func modelReading(for row: Row, catalog: [ModelEntry]) -> ModelRowReading? {
        let task = row.task ?? ""
        guard let desc = TaskCatalog.get(task), desc.taskClass == .model else { return nil }
        guard let display = row.model else {
            return desc.refName == "engines.llm.text_to_table" ? ModelRowReading(path: .textToTable) : nil
        }
        guard case .runnable(let slot, _, _) = CatalogBridge.resolve(display, catalog: catalog) else { return nil }
        let isDecider = TaskCatalog.deciderTasks[task] != nil
        switch slot {
        case .system:
            return !isDecider && desc.refKind == .frame ? ModelRowReading(path: .system) : nil
        case .provider(let ref):
            return task != "Think" ? ModelRowReading(path: .provider, manifest: ref.manifest, provider: ref) : nil
        case .cataloged(let model):
            guard !isDecider, let path = localPath(desc, model: model) else { return nil }
            return ModelRowReading(path: path, model: model, manifest: manifest(for: display))
        }
    }

    /// `localMenu`'s branches.
    private static func localPath(_ desc: TaskDescriptor, model: ModelEntry) -> ModelRowReading.Path? {
        switch desc.refName {
        case "engines.llm.text_to_table": return .textToTable
        case "engines.llm.extract_structured", "engines.diarize.identify_speakers": return nil
        case "engines.asr.align": return .align
        case "engines.forecast.forecast": return .forecast
        default: break
        }
        if model.runnerKind == .translate { return .translate }
        if model.runnerKind == .redact { return .redact }
        if desc.refKind == .frame { return .frame }
        if desc.refName.hasPrefix("engines.rerank.") { return .rerank }
        switch desc.refName {
        case "engines.tts.speak": return .speak
        case "engines.asr.transcribe": return .transcribe
        case "engines.audio_clean.clean_audio", IsolateVocalsRow.refName, RemoveSilenceRow.refName, VectorizeImageRow.refName, EraseObjectRow.refName, "engines.colorize.colorize_image", "engines.denoise.denoise_photo", DetectObjectsRow.refName, "engines.dewarp.flatten_page", "engines.matte.remove_background", "engines.diffusion.estimate_depth": return nil
        case "engines.trellis2.reconstruct": return model.runnerKind == .mesh ? .mesh : nil
        case "engines.llm.generate": return .generate
        default: break
        }
        if desc.refName == PhotoEditRow.refName { return Flux2KleinBooking.isKlein(model) ? .photoEdit : nil }
        return desc.refName.hasPrefix("engines.diffusion.") ? .diffusion : nil
    }
}
