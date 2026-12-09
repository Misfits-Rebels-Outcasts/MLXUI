#!/bin/bash
set -euo pipefail

if [[ $# != 2 ]]; then
    printf 'Usage: %s <App Store .app> <Direct .app>\n' "$0" >&2
    exit 2
fi

pattern='MLXUIKitDirect|ProcessShell|FencedRunner|DirectFileScope|DirectTools'
symbols() {
    local bundle=$1 binary
    [[ -d "$bundle/Contents/MacOS" ]] || return 2
    while IFS= read -r -d '' binary; do
        if file -b "$binary" | grep 'Mach-O' >/dev/null; then
            xcrun nm -a -j "$binary" | awk -v direct="$pattern" '$0 == "_main" || $0 ~ direct'
        fi
    done < <(find "$bundle/Contents" -type f -perm +111 -print0)
}

store_symbols=$(symbols "$1")
direct_symbols=$(symbols "$2")
if [[ -z "$store_symbols" ]] || ! grep -E "$pattern" <<< "$direct_symbols" >/dev/null; then
    printf 'Use symbol-bearing builds of both editions. The Direct build is the positive control.\n' >&2
    exit 1
fi
if grep -E "$pattern" <<< "$store_symbols"; then
    printf 'Direct-only code is present in the App Store product.\n' >&2
    exit 1
fi

printf 'The App Store product contains no Direct-only symbols. The Direct control does.\n'
