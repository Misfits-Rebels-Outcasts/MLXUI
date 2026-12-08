//
//  MusicGenGenerationSection.swift
//  MLXUI — parameter audit, PA-3b (`RSI/DelegatePABacklog.md`).
//
//  A collapsed "Generation" group for the MusicGen Run UI: temperature, top_k, guidance scale. Blank = the engine default,
//  shown in each label from `MusicGenDefaults`.
//

import SwiftUI

struct MusicGenGenerationSection: View {
    let modelID: String
    @Binding var sampling: MusicGenSampling
    var store = MusicGenSamplingStore()

    @State private var isExpanded = false
    @State private var loaded = false
    @State private var temperature = ""
    @State private var topK = ""
    @State private var guidance = ""

    var body: some View {
        DisclosureGroup("Generation", isExpanded: $isExpanded) {
            VStack(alignment: .leading, spacing: 8) {
                field("Temperature", text: $temperature,
                      hint: "0.1–2 · default: \(fmt(MusicGenDefaults.temperature))",
                      placeholder: fmt(MusicGenDefaults.temperature))
                field("Top K", text: $topK,
                      hint: "1–2000, whole number · default: \(MusicGenDefaults.topK)",
                      placeholder: "\(MusicGenDefaults.topK)")
                field("Guidance scale", text: $guidance,
                      hint: "1–10, 1 = no guidance · default: \(fmt(MusicGenDefaults.guidanceScale))",
                      placeholder: fmt(MusicGenDefaults.guidanceScale))
                Button("Reset to defaults") { reset() }
                    .controlSize(.small)
            }
            .padding(.top, 6)
        }
        .onAppear(perform: load)
        .onChange(of: temperature) { commit() }
        .onChange(of: topK) {
            let digits = GenerationFieldParsing.digitsOnly(topK)
            if digits != topK { topK = digits } else { commit() }
        }
        .onChange(of: guidance) { commit() }
    }

    private func fmt(_ v: Float) -> String { String(format: "%g", v) }

    private func field(_ title: String, text: Binding<String>, hint: String, placeholder: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title).font(.caption)
                Spacer(minLength: 4)
                TextField("", text: text, prompt: Text(placeholder))
                    .textFieldStyle(.roundedBorder)
                    .multilineTextAlignment(.trailing)
                    .frame(width: 110)
            }
            Text(hint).font(.caption2).foregroundStyle(.secondary)
        }
    }

    private func load() {
        guard !loaded else { return }
        loaded = true
        let s = store.load(modelID: modelID)
        temperature = GenerationFieldParsing.text(s.temperature)
        topK = GenerationFieldParsing.text(s.topK)
        guidance = GenerationFieldParsing.text(s.guidanceScale)
        sampling = s
    }

    private func commit() {
        guard loaded else { return }
        let s = MusicGenSampling(
            temperature: GenerationFieldParsing.float(temperature, MusicGenDefaults.temperatureRange),
            topK: GenerationFieldParsing.int(topK, MusicGenDefaults.topKRange),
            guidanceScale: GenerationFieldParsing.float(guidance, MusicGenDefaults.guidanceRange))
        store.save(s, modelID: modelID)
        sampling = s
    }

    private func reset() {
        store.reset(modelID: modelID)
        loaded = false
        load()
    }
}
