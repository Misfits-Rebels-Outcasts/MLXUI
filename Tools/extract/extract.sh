#!/bin/bash
set -euo pipefail

# Invoke from a clean pre-extraction checkout with the trial branch or commit
# containing Package.swift, or pass the manifest file itself.
if [[ $# != 1 ]]; then
    printf 'Usage: %s <trial-ref-or-manifest>\n' "$0" >&2
    exit 2
fi

if [[ -f "$1" ]]; then
    manifest=$(cat "$1")
else
    manifest=$(git show "$1:Package.swift")
fi

cd "$(git rev-parse --show-toplevel)"
if [[ -n "$(git status --porcelain)" || -e Package.swift || -e MLXUIApp || -e MLXUIDirect ]]; then
    printf 'Start in a clean checkout before the MLXUIKit extraction.\n' >&2
    exit 1
fi

printf '%s\n' "$manifest" > Package.swift
mkdir -p MLXUIApp/Assets.xcassets MLXUIDirect
cp MLXUI/Assets.xcassets/Contents.json MLXUIApp/Assets.xcassets/
cp -R MLXUI/Assets.xcassets/AccentColor.colorset MLXUIApp/Assets.xcassets/
git mv MLXUI/Assets.xcassets/AppIcon.appiconset MLXUIApp/Assets.xcassets/
git mv MLXUI/MLXUIApp.swift MLXUIApp/
git mv Apps/Direct/*.swift MLXUI/FlowKit/FencedRunner.swift MLXUIDirect/

find MLXUITests -name '*.swift' -exec perl -pi -e 's/^(\@testable import MLXUI)\r?$/${1}Kit/' {} +
find MLXUI -name '*.swift' ! -name ConversationExportPanel.swift -exec perl -pi -e '
    s/Bundle\.main\.(url\(|resourceURL)/RuntimeResources.$1/g;
    s/bundle: Bundle = \.main/bundle: Bundle = RuntimeResources.bundle/g;
' {} +

cat <<'STEPS'
Apply the integration commits and open MLXUI.xcodeproj in Xcode.
For both app targets, set the synchronized source folder to MLXUIApp.
Remove the old individual dependency products and package references.
Add the repository root as a local package. Link MLXUIKit to MLXUI and
MLXUI-Direct. Link MLXUIKitDirect only to MLXUI-Direct. MLXUITests
imports MLXUIKit via the existing MLXUI test host.
Keep the app identifiers, entitlements, test host and schemes.
Build and test with automatic package resolution disabled to keep the lock.
STEPS
