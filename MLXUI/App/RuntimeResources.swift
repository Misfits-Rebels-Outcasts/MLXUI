import Foundation

nonisolated enum RuntimeResources {
    static let bundle = Bundle.module
    static var resourceURL: URL? { bundle.resourceURL }

    // Existing gallery and workspace manifests name assets by their unique basenames.
    // Index the packaged tree once so those manifests can keep their original names.
    private static let files: [String: URL] = {
        guard let root = bundle.resourceURL,
              let enumerator = FileManager.default.enumerator(
                at: root, includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles, .skipsPackageDescendants])
        else { return [:] }

        var files: [String: URL] = [:]
        for case let url as URL in enumerator {
            guard (try? url.resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile == true
            else { continue }
            files[url.lastPathComponent] = url
        }
        return files
    }()

    static func file(named name: String, in directory: URL) -> URL {
        if directory == resourceURL, let packaged = files[name] {
            return packaged
        }
        return directory.appendingPathComponent(name)
    }

    static func url(forResource name: String, withExtension ext: String, bundle: Bundle = bundle) -> URL? {
        bundle.url(forResource: name, withExtension: ext)
            ?? (bundle == Self.bundle ? files["\(name).\(ext)"] : nil)
    }

    static func manifestURLs(in bundle: Bundle) -> [URL] {
        bundle.urls(forResourcesWithExtension: "json",
                    subdirectory: bundle == Self.bundle ? "CatFlow/models" : nil) ?? []
    }
}
