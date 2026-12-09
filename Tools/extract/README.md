# MLXUIKit embedded runtime trial

The trial starts at PipelineStudio `bf17989`. Open `MLXUI.xcodeproj` for either shipping app and `Samples/HostSample/HostSample.xcodeproj` for the independent sandboxed host. The host links the repository root as a local package and uses its own bundle identifier and container.

## Build and review

Use Xcode on an Apple Silicon Mac. The Swift package uses tools version 6.2. In the commands below, disabling automatic resolution keeps Xcode on the checked-in lock, including the transitive pins.

```sh
xcodebuild -project MLXUI.xcodeproj -scheme MLXUI-Direct \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath /tmp/mlxuikit-build \
  -disableAutomaticPackageResolution build

xcodebuild -project MLXUI.xcodeproj -scheme MLXUI \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath /tmp/mlxuikit-build \
  -disableAutomaticPackageResolution -parallel-testing-enabled NO test

Tools/extract/check-edition-binaries.sh \
  /tmp/mlxuikit-build/Build/Products/Debug/MLXUI.app \
  '/tmp/mlxuikit-build/Build/Products/Debug/MLXUI Pro.app'

xcodebuild -project Samples/HostSample/HostSample.xcodeproj -scheme HostSample \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath /tmp/mlxuikit-build \
  -disableAutomaticPackageResolution build
```

The binary check scans Mach-O symbols in the App Store bundle and verifies that the Direct bundle has the expected symbols as a positive control. Run it against Debug builds or other builds with symbols available.

## Replay

1. In a new worktree at current `main`, run `bash <trial-worktree>/Tools/extract/extract.sh <trial-branch>`.
2. Add the extraction script from the trial and commit the mechanical changes.
3. Cherry-pick the integration and any follow-up code commits from the trial. Review the project-file diff against the target and package steps printed by the script.
4. Build both schemes and the sample with the pinned dependencies. Re-run the suite and the binary check.

The trial used a directly edited, Xcode-validated project file with the original target identifiers, schemes and app entitlements. The extraction script leaves project wiring to the integration commit. MLXUITests imports the package through its existing host app. Linking the same automatic library product a second time caused Xcode to construct dynamic copies of transitive dependencies and fail linking yyjson. The repository already uses the capitalized `Tools` directory.

## Host sample

- **MLXUI** opens the shared root view. Check Browse, an install, a model's Run UI, AI Workflows, and the loopback Local Server.
- **Ask** uses the shared chat. With a tool-capable model selected, ask for `sample_status`, then ask it to call `sample_receipt` with a label. The receipt tool presents the normal approval UI.
- **Workflow** runs the bundled approval example. Approve the row and check the returned receipt.
- **OCR** runs the bundled sample image. With no OCR model installed, it offers the same install card used by MLXUI's model tools. Confirm the download to run OCR, or cancel to leave the model uninstalled.

The sample uses the same five remote dependency pins and the vendored PaddleOCRVL package. Hosts that consume the package by path should retain equivalent transitive pins in their resolution lock. This trial uses the package by path. A versioned distribution would need to account for SwiftPM's rules on revision and local dependencies.

## Trial measurements

Both baseline app targets used Swift 5 mode with MainActor default isolation on macOS 14.0. They enabled approachable concurrency and member import visibility. The package compiler invocation carries the same default isolation and six upcoming features emitted by the baseline compiler invocation. The Xcode test target retained its Swift 5 mode and macOS 26.4 floor.

| Debug image | Baseline bytes | Trial bytes |
| --- | ---: | ---: |
| App Store debug dylib | 248,196,400 | Pending |
| Pro debug dylib | 195,843,968 | 196,139,920 |
| Host sample debug dylib | — | Pending |

Fresh-checkout replay at `bf17989` produced the same source tree as the integration commit, with 0.61 seconds for extraction and 0.12 seconds to apply the integration patch. Those timings exclude the checkout, Git bookkeeping and builds.
