//
//  GenerationSection.swift
//  MLXUI — parameter audit, PA-2 (`RSI/DelegatePABacklog.md`).
//
//  A collapsed "Generation" group shared by the bench chat sheet's inspector and the image Q&A Run UI.
//  A field the user has not typed in is stored as nil and follows the model's own default; typing makes it
//  explicit (clamped to `GenerationLimits`). The Run UI reads the result through `GenerationSettingsStore.effective`.
//

import SwiftUI
import MLXLMCommon

struct GenerationSection: View {
    let modelID: String
    let modelDirectory: URL
    let kind: GenerationKind
    /// The HF repo id when `modelID` is a catalog/slug id; Inkling is recognised by it (IK-Q1).
    var hfModelID: String? = nil
    var store = GenerationSettingsStore()

    @State private var isExpanded = false
    @State private var loaded = false
    @State private var modelDefaults = ModelGenerationDefaults()
    /// PA-Q9: `modelDefaults` came from the model card because the repo ships no sampling defaults.
    @State private var defaultsAreCard = false
    @State private var temperature = ""
    @State private var topP = ""
    @State private var topK = ""
    @State private var minP = ""
    @State private var repetition = ""
    @State private var presence = ""
    @State private var maxTokens = ""
    @State private var seed = ""

    private var builtIn: GenerateParameters { kind.builtIn }
    private var isInkling: Bool { Self.isInkling(modelID: hfModelID ?? modelID) }

    static let allControls = ["Temperature", "Top P", "Top K", "Min P", "Repetition penalty", "Max tokens", "Seed"]
    static let inklingControls = ["Temperature", "Max tokens"]

    /// IK-Q1: Inkling honours only temperature and max tokens; the other sampling controls are not offered.
    static func isInkling(modelID: String) -> Bool { InklingGeneration.isInkling(hfModelID: modelID) }

    /// The control names shown for a model, in order.
    static func visibleControls(modelID: String) -> [String] {
        isInkling(modelID: modelID) ? inklingControls : allControls
    }

    var body: some View {
        DisclosureGroup("Generation", isExpanded: $isExpanded) {
            VStack(alignment: .leading, spacing: 8) {
                field("Temperature", text: $temperature, range: "0–2",
                      label: label(modelDefaults.temperature,
                                   isInkling ? InklingGeneration.defaultTemperature : builtIn.temperature))
                if !isInkling {
                    field("Top P", text: $topP, range: "0.01–1",
                          label: label(modelDefaults.topP, builtIn.topP))
                    field("Top K", text: $topK, range: "0–200, 0 = off",
                          label: label(modelDefaults.topK, builtIn.topK))
                    field("Min P", text: $minP, range: "0–1, 0 = off",
                          label: label(modelDefaults.minP, builtIn.minP))
                    field("Repetition penalty", text: $repetition, range: "1–2, 1 = off",
                          label: label(modelDefaults.repetitionPenalty, builtIn.repetitionPenalty ?? 1))
                    field("Presence penalty", text: $presence, range: "0–2, 0 = off",
                          label: label(modelDefaults.presencePenalty, builtIn.presencePenalty ?? 0, builtInText: "off"))
                }
                if isInkling {
                    field("Max tokens", text: $maxTokens, range: "1–\(InklingPrompt.maxOutputTokens)",
                          label: label(modelDefaults.maxTokens.map { min($0, InklingPrompt.maxOutputTokens) },
                                       InklingPrompt.maxOutputTokens))
                    Text("Other sampling controls don't apply to this model.")
                        .font(.caption2).foregroundStyle(.secondary)
                } else {
                    field("Max tokens", text: $maxTokens, range: "1–32768",
                          label: label(modelDefaults.maxTokens, builtIn.maxTokens ?? 0))
                    field("Seed", text: $seed, range: "digits; blank = random", label: nil)
                }
                if !isInkling && effectiveTemperature == 0 {
                    Text("top_p, top_k, min_p and seed have no effect at temperature 0.")
                        .font(.caption2).foregroundStyle(.secondary)
                }
                Button("Reset to model defaults") { reset() }
                    .controlSize(.small)
            }
            .padding(.top, 6)
        }
        .onAppear(perform: load)
        .onChange(of: temperature) { commit() }
        .onChange(of: topP) { commit() }
        .onChange(of: topK) { commit() }
        .onChange(of: minP) { commit() }
        .onChange(of: repetition) { commit() }
        .onChange(of: presence) { commit() }
        .onChange(of: maxTokens) { commit() }
        .onChange(of: seed) {
            let digits = GenerationFieldParsing.digitsOnly(seed)
            if digits != seed { seed = digits } else { commit() }
        }
    }

    private var effectiveTemperature: Float {
        GenerationFieldParsing.float(temperature, GenerationLimits.temperature)
            ?? modelDefaults.temperature ?? builtIn.temperature
    }

    private func label<T: CustomStringConvertible>(_ modelValue: T?, _ builtInValue: T, builtInText: String? = nil) -> String {
        if let modelValue { return "\(defaultsAreCard ? "model card" : "model default"): \(modelValue)" }
        return "built-in: \(builtInText ?? builtInValue.description)"
    }

    private func field(_ title: String, text: Binding<String>, range: String, label: String?) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title).font(.caption)
                Spacer(minLength: 4)
                TextField("", text: text, prompt: Text(label == nil ? "random" : "default"))
                    .textFieldStyle(.roundedBorder)
                    .multilineTextAlignment(.trailing)
                    .frame(width: 80)
            }
            Text([range, label].compactMap { $0 }.joined(separator: " · "))
                .font(.caption2).foregroundStyle(.secondary)
        }
    }

    private func load() {
        guard !loaded else { return }
        loaded = true
        let layer = GenerationSettingsStore.defaultsLayer(
            file: ModelGenerationDefaults.load(directory: modelDirectory),
            card: hfModelID.flatMap { ModelGenerationDefaults.cardDefaults(forRepository: $0) })
        (modelDefaults, defaultsAreCard) = (layer.defaults, layer.isCard)
        let s = store.load(modelID: modelID)
        temperature = GenerationFieldParsing.text(s.temperature)
        topP = GenerationFieldParsing.text(s.topP)
        topK = GenerationFieldParsing.text(s.topK)
        minP = GenerationFieldParsing.text(s.minP)
        repetition = GenerationFieldParsing.text(s.repetitionPenalty)
        presence = GenerationFieldParsing.text(s.presencePenalty)
        maxTokens = GenerationFieldParsing.text(s.maxTokens)
        seed = GenerationFieldParsing.text(s.seed)
    }

    /// Saves exactly what is typed (blank = nil), clamped; the text is left as typed.
    private func commit() {
        guard loaded else { return }
        if isInkling {
            store.save(ChatGenerationSettings(
                temperature: GenerationFieldParsing.float(temperature, GenerationLimits.temperature),
                maxTokens: GenerationFieldParsing.int(maxTokens, InklingGeneration.maxTokensRange)), modelID: modelID)
            return
        }
        store.save(ChatGenerationSettings(
            temperature: GenerationFieldParsing.float(temperature, GenerationLimits.temperature),
            topP: GenerationFieldParsing.float(topP, GenerationLimits.topP),
            topK: GenerationFieldParsing.int(topK, GenerationLimits.topK),
            minP: GenerationFieldParsing.float(minP, GenerationLimits.minP),
            repetitionPenalty: GenerationFieldParsing.float(repetition, GenerationLimits.repetitionPenalty),
            presencePenalty: GenerationFieldParsing.float(presence, GenerationLimits.presencePenalty),
            seed: GenerationFieldParsing.seed(seed),
            maxTokens: GenerationFieldParsing.int(maxTokens, GenerationLimits.maxTokens)), modelID: modelID)
    }

    private func reset() {
        store.reset(modelID: modelID)
        loaded = false
        load()
    }
}
