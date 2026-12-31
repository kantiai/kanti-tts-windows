#!/bin/sh
# Delegates to the unified repository engine sync script at the root of kanti-sdk.
set -eu
exec "$(cd "$(dirname "$0")/../.." && pwd)/engine/sync.sh" "$@"
