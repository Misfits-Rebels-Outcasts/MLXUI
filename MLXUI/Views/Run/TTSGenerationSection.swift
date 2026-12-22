//
//  TTSGenerationSection.swift
//  MLXUI — parameter audit, PA-3a (`RSI/DelegatePABacklog.md`).
//
//  A collapsed "Generation" group for the MLXAudio TTS Run UI (Qwen3-TTS, chatterbox, orpheus): temperature, top_p,
//  repetition penalty and seed. A blank field follows the model's own defaults; they are not read for display because that
//  would mean loading the weights, so the placeholder says "model default" with no number.
//

import SwiftUI

struct TTSGenerationSection: View {
    let modelID: String
    @Binding var settings: ChatGenerationSettings
    var store = TTSGenerationStore.make()

    @State private var isExpanded = false
    @State private var loaded = false
    @State private var temperature = ""
    @State private var topP = ""
    @State private var repetition = ""
    @State private var seed = ""

    var body: some View {
        DisclosureGroup("Generation", isExpanded: $isExpanded) {
            VStack(alignment: .leading, spacing: 8) {
                field("Temperature", text: $temperature, range: "0–2")
                field("Top P", text: $topP, range: "0.01–1")
                field("Repetition penalty", text: $repetition, range: "1–2, 1 = off")
                field("Seed", text: $seed, range: "digits; blank = random", placeholder: "random")
                Text("Blank fields use the model's own defaults.")
                    .font(.caption2).foregroundStyle(.secondary)
                Button("Reset to model defaults") { reset() }
                    .controlSize(.small)
            }
            .padding(.top, 6)
        }
        .onAppear(perform: load)
        .onChange(of: temperature) { commit() }
        .onChange(of: topP) { commit() }
        .onChange(of: repetition) { commit() }
        .onChange(of: seed) {
            let digits = GenerationFieldParsing.digitsOnly(seed)
            if digits != seed { seed = digits } else { commit() }
        }
    }

    private func field(_ title: String, text: Binding<String>, range: String,
                       placeholder: String = "model default") -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title).font(.caption)
                Spacer(minLength: 4)
                TextField("", text: text, prompt: Text(placeholder))
                    .textFieldStyle(.roundedBorder)
                    .multilineTextAlignment(.trailing)
                    .frame(width: 110)
            }
            Text(range).font(.caption2).foregroundStyle(.secondary)
        }
    }

    private func load() {
        guard !loaded else { return }
        loaded = true
        let s = store.load(modelID: modelID)
        temperature = GenerationFieldParsing.text(s.temperature)
        topP = GenerationFieldParsing.text(s.topP)
        repetition = GenerationFieldParsing.text(s.repetitionPenalty)
        seed = GenerationFieldParsing.text(s.seed)
        settings = s
    }

    private func commit() {
        guard loaded else { return }
        let s = ChatGenerationSettings(
            temperature: GenerationFieldParsing.float(temperature, GenerationLimits.temperature),
            topP: GenerationFieldParsing.float(topP, GenerationLimits.topP),
            repetitionPenalty: GenerationFieldParsing.float(repetition, GenerationLimits.repetitionPenalty),
            seed: GenerationFieldParsing.seed(seed))
        store.save(s, modelID: modelID)
        settings = s
    }

    private func reset() {
        store.reset(modelID: modelID)
        loaded = false
        load()
    }
}

/// The TTS Run UI's store: its own key prefix, so it never collides with the chat or VLM keys.
nonisolated enum TTSGenerationStore {
    static let prefix = "generation.tts"
    static func make(defaults: UserDefaults = .standard) -> GenerationSettingsStore {
        GenerationSettingsStore(defaults: defaults, prefix: prefix)
    }
}
