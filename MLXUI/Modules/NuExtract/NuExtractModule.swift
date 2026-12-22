import Foundation

/// Bundles the NuExtract3 SDK and UI. Runs only the installed files; claims only the `nuextract` family.
enum NuExtractModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "nuextract",
        displayName: "NuExtract3 (structured extraction, MLX)",
        modalities: ["text", "image"],
        modelTypes: [.vision],
        backingPackage: "ml-explore/mlx-swift-lm",
        packageLicense: "MIT",
        maintainers: ["NuMind", "Apple MLX"],
        notes: """
        A document (text or a page image) and a JSON template in, JSON with the same fields out, via mlx-swift-lm's qwen3_5 \
        vision runner. One greedy call per document with thinking off; a reply that is cut off or isn't JSON is an error.
        """
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: NuExtractSDK(), ui: NuExtractUI(), descriptor: descriptor)
    }
}
