import SwiftUI

struct ModelDetailView: View {
    let model: ModelEntry
    @Environment(AppState.self) private var appState

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                // Hero
                HStack(alignment: .top, spacing: 16) {
                    Image(systemName: model.modelType.sfSymbol)
                        .font(.system(size: 48))
                        .foregroundStyle(.secondary)
                        .frame(width: 80, height: 80)
                        .background(.quaternary, in: RoundedRectangle(cornerRadius: 12))

                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text(model.displayName)
                                .font(.title)
                                .fontWeight(.bold)
                            SourceBadge(source: model.source)
                            if let score = model.qualityScore {
                                StarRating(rating: score)
                            }
                        }
                        Text(model.paramSize)
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                        Text(model.displaySummary)
                            .font(.body)
                            .foregroundStyle(.secondary)
                            .padding(.top, 4)
                    }
                }

                // Action buttons — kept directly under the header/description so Run and
                // Uninstall are reachable without scrolling past the model's details.
                actionButtons

                // Flag models whose architecture has no MLX runner yet (see ModelSupport /
                // backlog § "Model support gaps"): install works, but Run will error.
                if let reason = ModelSupport.unsupportedReason(for: model) {
                    Label(reason, systemImage: "exclamationmark.triangle.fill")
                        .font(.caption)
                        .foregroundStyle(.orange)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 8))
                }

                if let notice = model.licenseNotice {
                    Label(notice, systemImage: "exclamationmark.triangle.fill")
                        .font(.caption)
                        .foregroundStyle(.orange)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 8))
                }

                // WW2-3-7: shown, not failed — a model that needs a newer macOS is dimmed with the reason.
                if let needs = ModelSupport.osRequirement(for: model) {
                    Label("\(ModelSupport.osRequirementTitle(needs)): this model's audio can't be run safely on this macOS.",
                          systemImage: "exclamationmark.triangle.fill")
                        .font(.caption)
                        .foregroundStyle(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 8))
                }

                if let record = appState.importedModels[model.id] {
                    Divider()
                    importedInfo(record)
                } else if !ImportedModels.isImported(hfModelID: model.hfModelId) {
                    catalogInfo
                }
            }
            .padding(24)
        }
    }

    /// IM-3: only what the model's own files say. There are no downloads, benchmarks or speeds for it.
    private func importedInfo(_ record: InstalledModel) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            LazyVGrid(columns: [GridItem(.flexible(), alignment: .leading), GridItem(.flexible(), alignment: .leading)],
                      spacing: 12) {
                if let window = model.contextWindow {
                    infoTile("Context Window", "\(window >= 1000 ? "\(window / 1000)K" : "\(window)") tokens")
                }
                if let architecture = model.architecture { infoTile("Architecture", architecture) }
                if !model.format.isEmpty { infoTile("Weights", model.format) }
                infoTile("Size on Disk", formatBytes(Int64(record.sizeBytes)))
                infoTile("RAM", "about \(String(format: "%.1f", model.ramGB)) GB")
                if let date = ISO8601DateFormatter().date(from: record.installedAt) {
                    infoTile("Imported", date.formatted(date: .abbreviated, time: .omitted))
                }
            }
            if let path = record.originalPath {
                infoTile("Imported From", path)
                    .textSelection(.enabled)
            }
        }
    }

    private var catalogInfo: some View {
        VStack(alignment: .leading, spacing: 24) {
                Divider()

                // Quick Info — columns are `.leading` so short tiles (RAM, License, Updated)
                // don't get centered in their column (which left a gap on the left).
                LazyVGrid(
                    columns: [
                        GridItem(.flexible(), alignment: .leading),
                        GridItem(.flexible(), alignment: .leading),
                    ],
                    spacing: 12
                ) {
                    if let ctx = model.contextWindow {
                        infoTile("Context Window", "\(ctx >= 1000 ? "\(ctx / 1000)K" : "\(ctx)") tokens")
                    }
                    infoTile("RAM", "\(String(format: "%.1f", model.ramGB)) GB")
                    if let speed = model.speedTokensPerSec {
                        infoTile("Speed", "~\(Int(speed)) tok/s")
                    }
                    infoTile("Download", DataNormalizer.downloadSize(gb: model.downloadSizeGB))
                    infoTile("License", DataNormalizer.normalizeLicense(model.license))
                    if let arch = model.architecture {
                        infoTile("Architecture", DataNormalizer.normalizeArchitecture(arch))
                    }
                    if let date = model.lastUpdated {
                        infoTile("Updated", date)
                    }
                    infoTile("Downloads", model.formattedDownloads())
                }

                // About (full model-card description)
                if let desc = model.description,
                   !desc.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                   desc != model.displaySummary {
                    Divider()
                    VStack(alignment: .leading, spacing: 8) {
                        Text("About")
                            .font(.headline)
                        Text(descriptionMarkdown(desc))
                            .font(.body)
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                        if let src = model.descriptionSource,
                           src != "generated", src != "curated" {
                            Text("Source: \(src)")
                                .font(.caption)
                                .foregroundStyle(.tertiary)
                        }
                        if AceStepLicenceNotices.applies(toModelID: model.hfModelId) {
                            AceStepLicenceNoticesView()
                        }
                    }
                }

                Divider()

                // Variant
                if let variant = model.variants?.first {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Variant")
                            .font(.headline)
                        HStack {
                            Image(systemName: "checkmark.circle.fill")
                                .foregroundStyle(.green)
                            Text(variant.quantization)
                                .fontWeight(.medium)
                            Text("· \(String(format: "%.1f", variant.ramGB)) GB · \(DataNormalizer.downloadSize(gb: variant.downloadSizeGB))")
                                .foregroundStyle(.secondary)
                        }
                        .font(.subheadline)
                    }
                }

                Divider()

                // Benchmarks
                VStack(alignment: .leading, spacing: 8) {
                    Text("Benchmarks")
                        .font(.headline)
                    if let b = model.benchmarks {
                        LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                            benchmarkItem("MMLU", b.mmlu)
                            benchmarkItem("HumanEval", b.humanEval)
                            benchmarkItem("GSM8K", b.gsm8k)
                            benchmarkItem("HellaSwag", b.hellaswag)
                            benchmarkItem("ARC", b.arc)
                            benchmarkItem("TruthfulQA", b.truthfulQA)
                        }
                    } else {
                        Text("Benchmark data is not yet available for this model.")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                }
        }
    }

    /// Install / Run / Uninstall controls, driven by the model's current install state.
    @ViewBuilder private var actionButtons: some View {
        let state = appState.installManager.modelStates[model.id] ?? .idle
        HStack(spacing: 12) {
            switch state {
            case .downloading(let progress, let downloaded, let total):
                VStack(alignment: .leading, spacing: 4) {
                    ProgressView(value: progress)
                        .frame(width: 200)
                    Text("\(formatBytes(downloaded)) / \(formatBytes(total))")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Button("Cancel") { appState.cancelInstall(model) }
                        .buttonStyle(.plain)
                        .font(.caption)
                        .foregroundStyle(.red)
                }
            case .installed:
                installedControls(state: state)
            case .error(let msg, let canRetry):
                VStack(alignment: .leading, spacing: 4) {
                    Text(msg).font(.caption).foregroundStyle(.red)
                    if canRetry {
                        Button("Retry") { appState.installModel(model) }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                    }
                }
            case .needsAuth(let msg):
                VStack(alignment: .leading, spacing: 6) {
                    Label(msg, systemImage: "lock.fill")
                        .font(.caption).foregroundStyle(.orange)
                    HStack(spacing: 8) {
                        SettingsOpener(pane: .models) { Text("Open Settings") }
                            .buttonStyle(.borderedProminent).controlSize(.small)
                        Button("Retry") { appState.installModel(model) }
                            .buttonStyle(.bordered).controlSize(.small)
                    }
                }
            case .resolving:
                HStack { ProgressView().scaleEffect(0.8); Text("Resolving...").font(.caption) }
            case .verifying:
                Text("Verifying...").font(.caption).foregroundStyle(.secondary)
            default:
                if isInstalledOnDisk {
                    installedControls(state: state)
                } else if ImportedModels.isImported(hfModelID: model.hfModelId) {
                    Text("This model was uninstalled.").font(.caption).foregroundStyle(.secondary)
                } else if model.exceedsRAM(appState.systemInfo.totalRAMGB) {
                    Button {} label: {
                        Label("Needs \(String(format: "%.0f", model.ramGB)) GB RAM", systemImage: "xmark.circle")
                            .frame(minWidth: 120)
                    }
                    .buttonStyle(.bordered).disabled(true)
                } else {
                    Button { appState.installModel(model) } label: {
                        Label("Install", systemImage: "arrow.down.circle").frame(minWidth: 120)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(ModelSupport.installationUnavailableReason(for: model) != nil)
                    .help(ModelSupport.installationUnavailableReason(for: model) ?? "")
                }
            }
            Spacer(minLength: 0)
        }
    }

    /// `appState.installedModelIDs` / the on-disk marker — what the `default:` (idle) branch uses to
    /// decide a model is installed.
    private var isInstalledOnDisk: Bool {
        appState.installedModelIDs.contains(model.id) || appState.installManager.isInstalled(model)
    }

    /// Run · Uninstall · Serve — **the one place** an installed model's controls are built, used by
    /// both the `.installed` and the idle-but-installed branches of `actionButtons`. S1-5 added the
    /// Serve toggle to only one of them, so a model in the `.installed` state never showed it
    /// (S1-B hand check, S1-5b); keeping a single copy means the branches can't drift again.
    @ViewBuilder private func installedControls(state: InstallState) -> some View {
        HStack(spacing: 12) {
            Button { appState.runModel(model) } label: {
                Label("Run", systemImage: "play.fill").frame(minWidth: 100)
            }
            .buttonStyle(.borderedProminent)
            .disabled(ModelSupport.osRequirement(for: model) != nil || ModelSupport.unsupportedReason(for: model) != nil)
            .help(ModelSupport.osRequirement(for: model).map { "This model " + $0 + "." }
                  ?? ModelSupport.unsupportedReason(for: model) ?? "")
            Button { appState.uninstallModel(model) } label: {
                Label("Uninstall", systemImage: "trash").frame(minWidth: 100)
            }
            .buttonStyle(.bordered)
            serveToggle(state: state)
        }
    }

    /// S1-5 — only an installed MLX chat model can be served, and only while the Local Server is
    /// enabled (the "Enable Local Server" option, SC-4a). The rule is `ServeToggleVisibility.shouldShow` (pure, tested);
    /// the gate is read through `LocalServerGate`, never the flag (rule 14).
    @ViewBuilder private func serveToggle(state: InstallState) -> some View {
        if appState.localServer.surfacesVisible,      // observed: appears when the option is turned on
           model.hfModelId != InklingEngine.repository,
           ServeToggleVisibility.shouldShow(state: state, isInstalledOnDisk: isInstalledOnDisk,
                                            runnerKind: model.runnerKind) {
            // "Reachable now" = in the served list AND the master switch on (S1-5c, `ServeReach`); a
            // model too big for this Mac can't be switched on (the same rule that swaps Run for
            // "Needs N GB RAM"), but a reachable one can always be switched off.
            let blocked = ServeMemory.blockedReason(modelRAMGB: model.ramGB, systemRAMGB: appState.systemInfo.totalRAMGB)
            let reachable = appState.localServer.isReachable(model.hfModelId)
            Toggle("Serve", isOn: Binding(
                get: { reachable },
                set: { on in Task { await appState.localServer.setServed(model.hfModelId, on) } }))
                .toggleStyle(.switch)
                .disabled(ServeMemory.isToggleDisabled(blockedReason: blocked, isReachable: reachable))
                .help(blocked ?? "Let other apps on this Mac use this model.")
        }
    }

    /// Renders the model-card description: strips block heading markers (#) so
    /// they read as plain lines, and interprets inline markdown (bold, links)
    /// while preserving paragraph breaks.
    private func descriptionMarkdown(_ raw: String) -> AttributedString {
        let cleaned = raw.replacingOccurrences(
            of: "(?m)^#{1,6}[ \t]*", with: "", options: .regularExpression)
        return (try? AttributedString(
            markdown: cleaned,
            options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)))
            ?? AttributedString(cleaned)
    }

    private func infoTile(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.subheadline)
                .fontWeight(.medium)
        }
    }

    private func benchmarkItem(_ name: String, _ value: Double?) -> some View {
        HStack(spacing: 4) {
            Text(name)
                .font(.caption)
                .foregroundStyle(.secondary)
            if let v = value {
                Text(String(format: "%.1f", v))
                    .font(.subheadline)
                    .fontWeight(.medium)
                    .monospacedDigit()
            } else {
                Text("—")
                    .font(.subheadline)
                    .foregroundStyle(.tertiary)
            }
        }
        .padding(8)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 6))
    }

    private func formatBytes(_ bytes: Int64) -> String {
        if bytes >= 1_000_000_000 { return String(format: "%.1f GB", Double(bytes) / 1e9) }
        if bytes >= 1_000_000 { return String(format: "%.1f MB", Double(bytes) / 1e6) }
        if bytes >= 1_000 { return String(format: "%.0f KB", Double(bytes) / 1e3) }
        return "\(bytes) B"
    }
}
