// swift-tools-version: 6.2
import PackageDescription

let swiftSettings: [SwiftSetting] = [
    .defaultIsolation(MainActor.self),
    .swiftLanguageMode(.v5),
    .enableUpcomingFeature("NonisolatedNonsendingByDefault"),
    .enableUpcomingFeature("InferIsolatedConformances"),
    .enableUpcomingFeature("InferSendableFromCaptures"),
    .enableUpcomingFeature("DisableOutwardActorInference"),
    .enableUpcomingFeature("GlobalActorIsolatedTypesUsability"),
    .enableUpcomingFeature("MemberImportVisibility"),
]

let package = Package(
    name: "MLXUIKit",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "MLXUIKit", targets: ["MLXUIKit"]),
        .library(name: "MLXUIKitDirect", targets: ["MLXUIKitDirect"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.1"),
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", exact: "3.33.0"),
        .package(url: "https://github.com/Misfits-Rebels-Outcasts/mlx-audio-swift", exact: "0.2.2"),
        .package(url: "https://github.com/argmaxinc/WhisperKit.git", exact: "1.0.0"),
        .package(url: "https://github.com/swhitty/FlyingFox", exact: "0.26.2"),
        .package(url: "https://github.com/modelcontextprotocol/swift-sdk", exact: "1.0.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", exact: "1.4.0"),
    ],
    targets: [
        .target(
            name: "PaddleOCRVL",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Hub", package: "swift-transformers"),
            ],
            path: "Vendor/PaddleOCRVL/Sources/PaddleOCRVL",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        // TRELLIS.2 mesh export: MIT C++ from appautomaton/mlx-spatial `native/spatialkit/` (TR-0 Q2, policies.md).
        .target(
            name: "SpatialKit",
            path: "Vendor/SpatialKit/Sources/SpatialKit",
            publicHeadersPath: "include",
            linkerSettings: [.linkedFramework("Foundation"), .linkedFramework("Metal")]
        ),
        .target(
            name: "MLXUIKit",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXEmbedders", package: "mlx-swift-lm"),
                .product(name: "MLXGuidedGeneration", package: "mlx-swift-lm"),
                .product(name: "MLXAudioCore", package: "mlx-audio-swift"),
                .product(name: "MLXAudioCodecs", package: "mlx-audio-swift"),
                .product(name: "MLXAudioSTT", package: "mlx-audio-swift"),
                .product(name: "MLXAudioSTS", package: "mlx-audio-swift"),
                .product(name: "MLXAudioTTS", package: "mlx-audio-swift"),
                .product(name: "MLXAudioVAD", package: "mlx-audio-swift"),
                .product(name: "WhisperKit", package: "WhisperKit"),
                .product(name: "FlyingFox", package: "FlyingFox"),
                .product(name: "MCP", package: "swift-sdk"),
                "PaddleOCRVL",
                "SpatialKit",
            ],
            path: "MLXUI",
            exclude: [
                "MLXUI.entitlements", "MLXUI-AppStore.entitlements", "MLXUI-Direct.entitlements",
            ],
            resources: [
                .process("Assets.xcassets"),
                .process("Resources/browser.json"),
                .process("Modules/Inkling/LICENSE-APACHE-2.0.txt"),
                .copy("Resources/Gallery"), .copy("Resources/BasicGallery"),
                .copy("Resources/Workspaces"), .copy("Resources/CatFlow"),
                .copy("Resources/Samples"), .copy("Resources/AceStep"),
                .copy("Resources/TripoSplat"), .copy("Resources/Overview"),
                .copy("Resources/Trellis2"), .copy("Resources/WhatsNew"),
            ],
            swiftSettings: swiftSettings
        ),
        .target(
            name: "MLXUIKitDirect",
            dependencies: ["MLXUIKit", .product(name: "MLXLMCommon", package: "mlx-swift-lm")],
            path: "MLXUIDirect",
            swiftSettings: swiftSettings
        ),
    ],
    cxxLanguageStandard: .cxx20
)
