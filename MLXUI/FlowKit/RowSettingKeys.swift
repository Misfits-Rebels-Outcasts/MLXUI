/// AS-2 (AS-R3) — the thin lookup behind the Step tab's *Add a setting…* menu for tool, human,
/// Improvise and trigger rows: task name → the ordered key set on the type that reads those
/// keys. No key is typed here; each set carries the file and line that reads it. Model rows are
/// not in this table.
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
