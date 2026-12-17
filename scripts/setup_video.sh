#!/usr/bin/env bash
# Convenience entry point for installing MooM with direct video input.
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/setup_environment.sh" --video "$@"
