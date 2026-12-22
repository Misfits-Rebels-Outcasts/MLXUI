import SwiftUI
import Charts
import UniformTypeIdentifiers

/// `ModelUI` for Chronos-2: the Forecast Run screen (issue #15, decision 8).
///
/// The sheet's `LeasingStage` is the registry identity that let `RunSheetHost` open this view; it is deliberately not
/// used for the run, because a forecast's input is a `{columns, rows}` table and `MediaKind` has no table case. The
/// view's model calls `Chronos2Engine.forecast` directly, and the engine books
/// the run's memory itself — `Chronos2SDK` is `StageBooksOwnWeights`, so nothing is charged twice.
struct Chronos2UI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore {
        Chronos2SDK().claim(model)
    }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(Chronos2RunView(
            modelDisplayName: model.displayName,
            license: model.license,
            licenseURL: model.licenseUrl,
            modelID: model.id,
            handedStage: stage,
            model: ForecastRunModel(
                modelID: model.id,
                displayName: model.displayName,
                modelDirectory: Chronos2Engine.installedModelDirectory(id: model.id))))
    }
}

/// The Forecast screen. The view binds to ``ForecastRunModel`` and does nothing else: open or drop a `.csv`, pick the
/// target column and (optionally) the time column, a horizon, a band, then Forecast. The result is the Swift Charts
/// line chart (history, median, shaded band) and the decision 5 table, with Export CSV. No Stop — one run is well
/// under a second. Errors are one plain sentence.
struct Chronos2RunView: View {
    @Environment(\.dismiss) private var dismiss

    let modelDisplayName: String
    let license: String?
    let licenseURL: String?
    let modelID: String
    /// The sheet's stage (see the `Chronos2UI` note). Kept so the view is the registry's Run surface; the run itself is
    /// the model's engine step.
    let handedStage: any PipelineStage

    @State private var model: ForecastRunModel
    @State private var showImporter = false
    @State private var isDropTargeted = false
    @State private var exportDocument: ForecastCSVDocument?
    @State private var isExporting = false

    /// `model` is injectable so a test can host a finished run state without running one (Depth Anything's pattern).
    @MainActor init(modelDisplayName: String, license: String?, licenseURL: String?, modelID: String,
                    handedStage: any PipelineStage, model: ForecastRunModel? = nil) {
        self.modelDisplayName = modelDisplayName
        self.license = license
        self.licenseURL = licenseURL
        self.modelID = modelID
        self.handedStage = handedStage
        _model = State(initialValue: model ?? ForecastRunModel(
            modelID: modelID, displayName: modelDisplayName,
            modelDirectory: Chronos2Engine.installedModelDirectory(id: modelID)))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            Divider()
            fileRow
            controlsRow
            if let error = model.errorMessage { RunErrorBar(message: error) }
            if let note = model.truncationNote {
                Label(note, systemImage: "scissors")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if model.isRunning { runningRow }
            chartSection
            if model.hasResult { tableSection }
            Spacer(minLength: 0)
            Text(ForecastRunModel.caption)
                .font(.caption).foregroundStyle(.secondary)
            footer
        }
        .padding(18)
        // A sheet's ideal size (the other Run screens' convention); the flexible maximum lets a render test or a
        // resized sheet use the whole area (the `RunChatView` sizing).
        .frame(minWidth: 980, idealWidth: 980, maxWidth: .infinity,
               minHeight: 780, idealHeight: 780, maxHeight: .infinity)
        .fileImporter(isPresented: $showImporter,
                      allowedContentTypes: [.commaSeparatedText],
                      allowsMultipleSelection: false) { result in
            if case let .success(urls) = result, let url = urls.first { model.open(url) }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard !model.isRunning else { return false }
            model.drop(urls)
            return true
        } isTargeted: { isDropTargeted = $0 }
        .overlay {
            if isDropTargeted {
                RoundedRectangle(cornerRadius: 10)
                    .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 2, dash: [6]))
                    .padding(6)
                    .allowsHitTesting(false)
            }
        }
        .onDisappear { model.teardown() }
    }

    // MARK: - Sections

    private var header: some View {
        HStack(spacing: 8) {
            Image(systemName: ModelType.forecast.sfSymbol).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(modelDisplayName).font(.headline)
                Text("Give it one column of past values; it predicts the next values, with a low–high band.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
        }
    }

    private var fileRow: some View {
        HStack(spacing: 8) {
            Text("Table").font(.callout.weight(.medium))
            Button("Open…") { showImporter = true }.disabled(model.isRunning)
            if let source = model.sourceName {
                Text(source).font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
            }
            Spacer()
            if model.hasTable {
                Text("\(model.rows.count) rows · \(model.columns.count) columns")
                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
            Button("Clear") { model.clear() }.disabled(model.isRunning || !model.hasTable)
        }
    }

    private var controlsRow: some View {
        HStack(spacing: 16) {
            Picker("Target column", selection: Binding(
                get: { model.targetColumn }, set: { model.selectTarget($0) })) {
                if model.columns.isEmpty { Text("None").tag(String?.none) }
                ForEach(model.columns, id: \.self) { column in
                    Text(column).tag(Optional(column))
                }
            }
            .frame(maxWidth: 200)
            .disabled(!model.hasTable || model.isRunning)

            Picker("Time column", selection: Binding(
                get: { model.timeColumn }, set: { model.selectTime($0) })) {
                Text("None").tag(String?.none)
                ForEach(model.columns, id: \.self) { column in
                    Text(column).tag(Optional(column))
                }
            }
            .frame(maxWidth: 180)
            .disabled(!model.hasTable || model.isRunning)

            Stepper(value: Binding(get: { model.horizon }, set: { model.setHorizon($0) }),
                    in: ForecastRunModel.horizonRange) {
                Text("Horizon: \(model.horizon)").monospacedDigit()
            }
            .disabled(model.isRunning)

            Picker("Band", selection: Binding(
                get: { model.band }, set: { model.selectBand($0) })) {
                ForEach(ForecastBand.allCases) { band in
                    Text(band.label).tag(band)
                }
            }
            .pickerStyle(.segmented)
            .frame(maxWidth: 220)
            .disabled(model.isRunning)
            Spacer()
        }
    }

    private var runningRow: some View {
        HStack(spacing: 8) {
            ProgressView().controlSize(.small)
            Text("Forecasting…").font(.callout).foregroundStyle(.secondary)
            Spacer()
        }
        .padding(8)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 8))
    }

    @ViewBuilder private var chartSection: some View {
        if let data = model.chartData, !data.isEmpty {
            Chart {
                ForEach(data.band) { point in
                    AreaMark(x: .value("Position", point.x),
                             yStart: .value("Low", point.lower),
                             yEnd: .value("High", point.upper))
                        .foregroundStyle(Color.accentColor.opacity(0.18))
                }
                ForEach(data.history) { point in
                    LineMark(x: .value("Position", point.x), y: .value("Value", point.value))
                        .foregroundStyle(by: .value("Series", "History"))
                }
                ForEach(data.median) { point in
                    LineMark(x: .value("Position", point.x), y: .value("Value", point.value))
                        .foregroundStyle(by: .value("Series", "Forecast (p50)"))
                }
            }
            .chartForegroundStyleScale([
                "History": Color.secondary,
                "Forecast (p50)": Color.accentColor,
            ])
            .chartLegend(position: .top, alignment: .leading)
            .chartYScale(domain: .automatic(includesZero: false))
            .chartXAxis {
                AxisMarks { value in
                    AxisGridLine()
                    AxisTick()
                    AxisValueLabel {
                        if let x = value.as(Int.self) { Text(data.label(at: x)) }
                    }
                }
            }
            .frame(minHeight: 240)
        } else {
            HStack(spacing: 8) {
                Image(systemName: "chart.line.uptrend.xyaxis").foregroundStyle(.secondary)
                Text(model.isRunning
                     ? "Forecasting…"
                     : "Open a .csv file, pick the column to forecast, then press Forecast. The history, the median and the band appear here.")
                    .font(.callout).foregroundStyle(.secondary)
                Spacer()
            }
            .frame(maxWidth: .infinity, minHeight: 160, alignment: .leading)
        }
    }

    private var tableSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Forecast table").font(.callout.weight(.medium))
                Spacer()
                Text("\(model.tableRows.count) rows").font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 0) {
                    tableRow(model.tableColumns, header: true)
                    Divider()
                    ForEach(Array(model.tableRows.enumerated()), id: \.offset) { _, cells in
                        tableRow(cells.map(ForecastRunModel.tableCellText), header: false)
                    }
                }
                .padding(6)
            }
            .frame(minHeight: 110, maxHeight: 190)
            .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 6))
        }
    }

    private func tableRow(_ cells: [String], header: Bool) -> some View {
        HStack(spacing: 0) {
            ForEach(Array(cells.enumerated()), id: \.offset) { _, cell in
                Text(cell)
                    .font(header ? .caption.weight(.semibold) : .caption.monospacedDigit())
                    .frame(minWidth: 96, maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }
        }
        .padding(.vertical, 2)
    }

    private var footer: some View {
        HStack {
            if let license {
                Text("License: \(DataNormalizer.normalizeLicense(license))")
                    .font(.caption).foregroundStyle(.secondary)
                if let licenseURL, let url = URL(string: licenseURL) {
                    Link("Read the license", destination: url).font(.caption)
                }
            }
            Spacer()
            Button("Export CSV…") {
                exportDocument = model.exportDocument()
                isExporting = exportDocument != nil
            }
                .disabled(!model.canExport)
                .fileExporter(isPresented: $isExporting, document: exportDocument, contentType: .commaSeparatedText,
                              defaultFilename: ForecastRunModel.suggestedFileName(sourceName: model.sourceName)) {
                    model.finishExport($0)
                }
            Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            Button(model.isRunning ? "Forecasting…" : "Forecast") { model.start() }
                .keyboardShortcut(.defaultAction)
                .disabled(!model.canForecast)
        }
    }
}
