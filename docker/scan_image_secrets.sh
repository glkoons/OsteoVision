#!/bin/bash
# Mandatory secret scan before any push of an OsteoVision image (standing rule
# since 2026-11-20). The checks live in scan_image_secrets.py next to this file;
# see its docstring. Exit 0 clean, 1 secret found, 2 tooling error.
set -uo pipefail
command -v docker >/dev/null || { echo "docker not found" >&2; exit 2; }
command -v python3 >/dev/null || { echo "python3 not found" >&2; exit 2; }
: "${1:?image required}"
exec python3 "$(dirname "$(readlink -f "$0")")/scan_image_secrets.py" "$@"
