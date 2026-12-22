# MLXUIKit embedded runtime trial

The trial starts at PipelineStudio `bf17989`. Open `MLXUI.xcodeproj` for either shipping app and `Samples/HostSample/HostSample.xcodeproj` for the independent sandboxed host. The host links the repository root as a local package and uses its own bundle identifier and container. Close one project before opening the other in Xcode. Keeping both open can make the second build fail with `Missing package product 'MLXUIKit'`.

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

1. In a new worktree at current `main`, run the extraction script from the first trial commit with the trial branch as its argument.
2. Add that copy of the extraction script and commit the mechanical changes.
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
| App Store debug dylib | 248,196,400 | 248,806,864 |
| Pro debug dylib | 195,843,968 | 196,139,920 |
| Host sample debug dylib | — | 175,032,032 |

The sample app occupied 189,528 KiB on disk before the temporary probe. The first process was observed 106 ms after requesting launch. It used 65,696 KiB RSS two seconds later. The launch measurement ends at process creation.

Fresh-checkout replay at `bf17989` produced the same source tree. The extraction command took 0.61 seconds and applying the integration patch took 0.12 seconds. Those timings exclude the checkout, Git bookkeeping and builds.

## Review status

| Check | Result |
| --- | --- |
| App Store, Direct and HostSample Debug builds | Built with Xcode 27.2 on arm64. |
| Edition isolation | The App Store binary scan found zero Direct-only symbols. The Pro build supplied the positive control. |
| Full test suite | Both runs reported 6,187 tests in 756 suites. The catalog count assertion in `Qwen3VLEmbeddingCatalogTests` expects 65 entries and sees 66 on both revisions. |
| Focused regression checks | The settings coverage, media-setting help, fixture sync and model-setting help suites passed in follow-up runs. The final model-setting run passed all 37 tests. |
| Fixture integrity | `CatFlowFixtureSyncTests` passed from the trial worktree. The tracked fixtures and goldens have no diff. |
| Sample workflow | A CLI-triggered probe of the sandboxed build loaded all 66 catalog entries, answered the bundled human row, and received a receipt with one completed row. |
| Interactive smoke | Accepted by Boo on 2026-12-10 for `eb4df02`. Both editions built and launched. Browse, install, the VoxCPM2 Run UI, chat with a model tool, gallery flow 19 and Local Server startup passed. Pro showed its file and shell tools, and App Store omitted them. All four HostSample tabs passed, with OCR run outside Xcode. Boo waived the Local Server request check for this merge. |

The baseline test execution took 481 seconds and the first trial execution took 549 seconds. The initial baseline snapshot lacked the Git-ignored CLM fixture weights and exposed a test-path issue with the `/tmp` alias. The trial ran from its attached worktree with symlinks to the existing CLM fixture weights, and the CLM and path-scan suites passed there. The trial test run exposed stale source citations for code moved during the extraction. Follow-up commits updated the citations and reader paths while retaining the checks.

## Review follow-up on 2026-12-10

- The App Store Debug target ran `Tools/extract/check-edition-binaries.sh` against its launcher and Debug dylib under Xcode's script sandbox. Both images passed. The checker also refused a Mach-O with a Direct marker and a missing input.
- The focused Debug runs passed 71 tests across eight suites. They covered the sole host-version bundle read, unique basenames in the 301-file resource bundle, refusal to resolve a duplicate basename, one process AppState, the App Store capability gate, and existing resource and launch regressions.
- The sandboxed HostSample Debug build passed with the explicit runtime initializer.
- **Release scan passed.** Xcode 27.2 built the arm64 App Store and Pro schemes in the standard Release configuration. Running the checker on both Release app bundles found zero Direct-only symbols in the App Store app and found Direct symbols in the Pro positive control. The App Store executable was 156,259,232 bytes.

## Smoke follow-ups on 2026-12-10

The shared `HostSample` Run action disables Metal API Validation to avoid the
GLM-OCR crash observed with validation enabled. The workflow receipt uses singular
wording for one completed row.

Boo accepted the interactive smoke rows. The merge requires the owner’s
catalog-count fix on `main`.
