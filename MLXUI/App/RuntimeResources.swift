import Foundation

nonisolated enum RuntimeResources {
    static let bundle = Bundle.module
    static var resourceURL: URL? { bundle.resourceURL }

    // Gallery and workspace manifests address packaged files by basename.
    private static let index = FileIndex(root: resourceURL)
    static var duplicateFileNames: [String] { index.duplicates.sorted() }

    nonisolated struct FileIndex {
        private var files: [String: URL] = [:]
        private(set) var duplicates: Set<String> = []

        init(root: URL?) {
            guard let root,
                  let entries = FileManager.default.enumerator(
                    at: root, includingPropertiesForKeys: [.isRegularFileKey])
            else { return }

            for case let url as URL in entries {
                guard (try? url.resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile == true
                else { continue }

                let name = url.lastPathComponent
                guard !duplicates.contains(name) else { continue }
                if files.removeValue(forKey: name) != nil {
                    duplicates.insert(name)
                } else {
                    files[name] = url
                }
            }
        }

        subscript(name: String) -> URL? {
            files[name]
        }
    }

    static func file(named name: String, in directory: URL) -> URL? {
        if directory == resourceURL {
            return index[name]
        }
        return directory.appendingPathComponent(name)
    }

    static func url(forResource name: String, withExtension ext: String, bundle: Bundle = bundle) -> URL? {
        if bundle == Self.bundle {
            return index["\(name).\(ext)"]
        }
        return bundle.url(forResource: name, withExtension: ext)
    }

    static func manifestURLs(in bundle: Bundle) -> [URL] {
        bundle.urls(forResourcesWithExtension: "json",
                    subdirectory: bundle == Self.bundle ? "CatFlow/models" : nil) ?? []
    }
}
