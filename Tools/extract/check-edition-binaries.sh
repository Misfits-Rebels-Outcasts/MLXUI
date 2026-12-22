#!/bin/bash
set -euo pipefail

pattern='MLXUIKitDirect|ProcessShell|FencedRunner|DirectFileScope|DirectTools'

image_symbols() {
    xcrun nm -a -j "$1" | awk -v direct="$pattern" '$0 == "_main" || $0 ~ direct'
}

check_store_symbols() {
    if ! grep -Fx '_main' <<< "$1" >/dev/null; then
        printf 'error: The App Store scan requires a symbol-bearing main executable.\n' >&2
        exit 1
    fi
    if grep -E "$pattern" <<< "$1"; then
        printf 'error: Direct-only code is present in the App Store product.\n' >&2
        exit 1
    fi
}

if [[ ${1:-} == --app-store-images ]]; then
    shift
    if [[ $# -eq 0 ]]; then
        printf 'Usage: %s --app-store-images <Mach-O image>...\n' "$0" >&2
        exit 2
    fi
    store_symbols=$(
        for image in "$@"; do
            image_symbols "$image" || exit 1
        done
    )
    check_store_symbols "$store_symbols"
    printf 'The App Store images contain no Direct-only symbols.\n'
    exit 0
fi

if [[ $# != 2 ]]; then
    printf 'Usage: %s <App Store .app> <Direct .app>\n' "$0" >&2
    exit 2
fi

symbols() {
    local bundle=$1 binary
    [[ -d "$bundle/Contents/MacOS" ]] || return 2
    while IFS= read -r -d '' binary; do
        if file -b "$binary" | grep 'Mach-O' >/dev/null; then
            image_symbols "$binary" || return 1
        fi
    done < <(find "$bundle/Contents" -type f -perm +111 -print0)
}

store_symbols=$(symbols "$1")
direct_symbols=$(symbols "$2")
if ! grep -E "$pattern" <<< "$direct_symbols" >/dev/null; then
    printf 'Use symbol-bearing builds of both editions. The Direct build is the positive control.\n' >&2
    exit 1
fi
check_store_symbols "$store_symbols"

printf 'The App Store product contains no Direct-only symbols. The Direct control does.\n'
