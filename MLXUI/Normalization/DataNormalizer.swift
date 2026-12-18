import Foundation

enum DataNormalizer {
    /// A download size for display: megabytes under 0.1 GB ("23 MB"), never "0.0 GB".
    static func downloadSize(gb: Double) -> String {
        gb < 0.1 ? "\(Int((gb * 1000).rounded())) MB" : String(format: "%.1f GB", gb)
    }

    static func normalizeLicense(_ raw: String?) -> String {
        guard let raw else { return "Unknown" }
        let map: [String: String] = [
            "apache-2.0": "Apache 2.0", "apache-2": "Apache 2.0",
            "mit": "MIT",
            "cc-by-nc-4.0": "CC BY-NC 4.0", "cc-by-4.0": "CC BY 4.0",
            "llama3": "Llama 3 Community", "llama3.1": "Llama 3.1 Community",
            "gemma": "Gemma License", "other": "Custom", "openrail": "OpenRAIL",
            "bigcode-openrail-m": "BigCode OpenRAIL-M",
            "flux-1-dev-non-commercial-license": "FLUX.1-dev Non-Commercial",
            "stability-ai-community-license": "Stability AI Community License (RAIL++-M)",
            "lfm1.0": "LFM Open License v1.0",   // MP6-2: the HF card's license_name for LFM2.5-Audio
            "sam-license": "SAM License",   // MC1: the HF card's license_name for facebook/sam-audio-base
            // MC2: Google's terms for TranslateGemma (the HF card's `license: gemma`), named as the owner's decision 11
            // spells it. An exact key, checked before the substring loop below: the raw string contains "gemma", so
            // the substring pass would otherwise return "Gemma License" — and Dictionary iteration order is not
            // insertion order, so which one won would be arbitrary.
            "gemma-terms-of-use": "Gemma Terms of Use",
        ]
        let lower = raw.lowercased()
        // TRELLIS.2 AM2: a combined licence line kept whole. Exact match only, outside `map`, so the substring pass below
        // (which would read "mit" and drop DINOv3) never sees it and no other entry's display changes.
        let exactOnly: [String: String] = ["mit / dinov3": "MIT / DINOv3"]
        if let exact = exactOnly[lower] { return exact }
        if let exact = map[lower] { return exact }
        for (key, value) in map where lower.contains(key) {
            return value
        }
        return raw.capitalized
    }

    static func normalizeArchitecture(_ raw: String?, config: [String: Any]? = nil) -> String {
        guard let raw else { return "Transformer" }
        let classMap: [String: String] = [
            "Qwen3ForCausalLM": "Qwen3", "Qwen2ForCausalLM": "Qwen2",
            "LlamaForCausalLM": "Llama", "GemmaForCausalLM": "Gemma",
            "Gemma2ForCausalLM": "Gemma 2", "MistralForCausalLM": "Mistral",
            "PhiForCausalLM": "Phi", "Phi3ForCausalLM": "Phi-3",
            "DeepseekV2ForCausalLM": "DeepSeek", "GPT2LMHeadModel": "GPT-2",
            "WhisperForConditionalGeneration": "Whisper", "BertModel": "BERT",
            "T5ForConditionalGeneration": "T5", "StableLmForCausalLM": "StableLM",
            "OlmoForCausalLM": "OLMo", "FalconForCausalLM": "Falcon",
            "WanDiT": "Wan DiT",
        ]
        var result = classMap[raw] ?? raw
            .replacingOccurrences(of: "ForCausalLM", with: "")
            .replacingOccurrences(of: "ForConditionalGeneration", with: "")
        if let config {
            let numKV = config["num_key_value_heads"] as? Int
            let numHeads = config["num_attention_heads"] as? Int
            if let kv = numKV, let heads = numHeads {
                result += kv < heads ? " (GQA)" : " (MHA)"
            }
        }
        return result
    }

    static func normalizeTaskTags(_ raw: [String]?, domainId: String) -> [String] {
        let tagMap: [String: String] = [
            "text-generation": "chat", "conversational": "chat",
            "automatic-speech-recognition": "speech-to-text",
            "text-to-speech": "text-to-speech", "image-to-text": "ocr",
            "visual-question-answering": "vision", "fill-mask": "nlp",
            "token-classification": "nlp",
            "image-segmentation": "segmentation", "segment-anything": "segmentation",
            "text-to-video": "video", "video-generation": "video",
            "image-super-resolution": "upscaling", "image-upscaling": "upscaling",
            "video-restoration": "restoration",
        ]
        var tags = (raw ?? []).compactMap { tagMap[$0] }
        tags = Array(Set(tags))
        if tags.isEmpty {
            let domainMap: [String: [String]] = [
                "natural-language": ["chat"], "conversational-ai": ["chat"],
                "code-software-engineering": ["code"],
                "vision": ["vision"], "audio": ["speech-to-text"],
                "music": ["music"], "video": ["video"],
                "videogen": ["video"],
                "segmentation": ["segmentation"],
                "upscale": ["upscaling"],
            ]
            tags = domainMap[domainId] ?? []
        }
        return tags
    }
}
