#!/usr/bin/env bash
# Generate payload.sha256 over code/ and deploy/ (portable across macOS & Linux).
set -euo pipefail
export LC_ALL=C

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$ROOT_DIR"

if command -v sha256sum >/dev/null 2>&1; then
    HASH_CMD=(sha256sum)
elif command -v shasum >/dev/null 2>&1; then
    HASH_CMD=(shasum -a 256)
else
    echo "[ERROR] Neither sha256sum nor shasum found" >&2
    exit 1
fi

TMP_FILE="$ROOT_DIR/.payload.sha256.tmp.$$"
trap 'rm -f "$TMP_FILE"' EXIT

find code deploy -type f ! -name '.*' ! -path '*/__pycache__/*' | sort | while IFS= read -r relpath; do
    "${HASH_CMD[@]}" "$relpath"
done > "$TMP_FILE"

mv "$TMP_FILE" "$ROOT_DIR/payload.sha256"
echo "[build_payload_sha256] Wrote $(wc -l < "$ROOT_DIR/payload.sha256" | tr -d ' ') entries to $ROOT_DIR/payload.sha256"
