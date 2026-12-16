import Foundation
import Testing

struct PlatformImportBaselineTests {
    // Removing AppKit from a source file also removes the file from this baseline.
    private static let appKitImports: Set<String> = [
        "Core/Agent/ComputeTools.swift",
        "Core/Chat/AttachmentImporter.swift",
        "Core/Chat/ChatFilePreview.swift",
        "FlowKit/AssetStage.swift",
        "FlowKit/FlowWorkspace.swift",
        "FlowKit/Tools/CalcTools.swift",
        "FlowKit/Tools/ImageTools.swift",
        "FlowKit/Tools/VisionTools.swift",
        "Modules/AceStep/AceStepRunView.swift",
        "Modules/DeepFilterNet/DeepFilterNetUI.swift",
        "Modules/DepthAnything/DepthAnythingRunView.swift",
        "Modules/Flux/FluxUI.swift",
        "Modules/Flux2Klein/Flux2KleinRunView.swift",
        "Modules/ForcedAligner/ForcedAlignerUI.swift",
        "Modules/LFMAudio/LFMAudioFileModels.swift",
        "Modules/LFMAudio/LFMAudioMic.swift",
        "Modules/LFMAudio/LFMAudioUI.swift",
        "Modules/MusicGen/MusicGenUI.swift",
        "Modules/PrivacyFilter/PrivacyFilterRunView.swift",
        "Modules/PrivacyFilter/RedactRunModel.swift",
        "Modules/RIFE/RIFERunView.swift",
        "Modules/SAMAudio/SAMAudioUI.swift",
        "Modules/SeedVR2/SeedVR2RunView.swift",
        "Modules/SegmentAnything/SegmentAnythingRunView.swift",
        "Modules/Sortformer/SortformerUI.swift",
        "Modules/StableDiffusion/SDXLTurboUI.swift",
        "Modules/Tools/Tools_Audio/AudioStages.swift",
        "Modules/TranslateGemma/TranslateGemmaUI.swift",
        "Modules/TripoSplat/TripoSplatRunView.swift",
        "Modules/WanVideo/WanVideoRunView.swift",
        "Services/ModelRunner.swift",
        "Views/Chat/ApprovalPanel.swift",
        "Views/Chat/ModelToolChipView.swift",
        "Views/Components/VideoPreview.swift",
        "Views/Flows/FlowGalleryView.swift",
        "Views/Flows/FlowInspectorPane.swift",
        "Views/Flows/FlowListView.swift",
        "Views/Flows/PlainCatTextInput.swift",
        "Views/Flows/SystemPrintPresenter.swift",
        "Views/Flows/WorkspaceListView.swift",
        "Views/Run/ASRRunView.swift",
        "Views/Run/ChatInspectorView.swift",
        "Views/Run/ConversationExportPanel.swift",
        "Views/Run/EmbeddingImagesRunView.swift",
        "Views/Run/ImageQARunView.swift",
        "Views/Run/OCRRunView.swift",
        "Views/Run/RunChatSheetResizer.swift",
        "Views/Run/RunErrorBar.swift",
        "Views/Run/TTSRunView.swift",
        "Views/Server/ConnectAppSheet.swift",
        "Views/Settings/FolderAccessPanel.swift",
        "Views/Settings/LocalServerSettingsView.swift",
        "Views/Settings/ModelsSettingsView.swift",
    ]
    private static let platformGuardSites: Set<String> = []

    @Test func appKitImportsAndPlatformGuardsMatchBaselines() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("MLXUI", isDirectory: true)
        let files = try #require(FileManager.default.enumerator(atPath: root.path))
        let appKitImport = try NSRegularExpression(
            pattern: #"(?m)^[\t ]*(?:(?:@\w+(?:\([^\r\n]*?\))?|public|package|internal|fileprivate|private)[\t ]+)*import[\t ]+(?:(?:typealias|struct|class|enum|protocol|let|var|func)[\t ]+)?AppKit\b"#
        )
        let platformGuard = try NSRegularExpression(
            pattern: #"(?m)^[\t ]*#(?:if|elseif)\b[^/\r\n]*?\b(?:os\s*\(\s*macOS\s*\)|canImport\s*\(\s*AppKit\b)"#
        )
        var imports: Set<String> = []
        var guards: Set<String> = []

        for case let path as String in files where path.hasSuffix(".swift") {
            let source = try String(contentsOf: root.appendingPathComponent(path), encoding: .utf8)
            let range = NSRange(source.startIndex..., in: source)
            if appKitImport.firstMatch(in: source, range: range) != nil {
                imports.insert(path)
            }
            for match in platformGuard.matches(in: source, range: range) {
                let site = try #require(Range(match.range, in: source))
                let line = source[..<site.lowerBound].filter(\.isNewline).count + 1
                guards.insert("\(path):\(line)")
            }
        }

        check(imports, against: Self.appKitImports, kind: "AppKit imports")
        check(guards, against: Self.platformGuardSites, kind: "macOS/AppKit platform guards")
    }

    private func check(_ found: Set<String>, against baseline: Set<String>, kind: String) {
        let added = found.subtracting(baseline).sorted()
        let removed = baseline.subtracting(found).sorted()
        #expect(added.isEmpty, "\(kind) added at \(added). Adding to this list needs the owner's approval.")
        #expect(removed.isEmpty, "\(kind) removed at \(removed). Remove it from the list.")
    }
}
