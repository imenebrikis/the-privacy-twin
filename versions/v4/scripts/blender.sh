#!/usr/bin/env bash
# Runs Blender 5.3 headless with the project-only profile. Usage: scripts/blender.sh script.py [args]
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export BLENDER_USER_RESOURCES="$(cygpath -w "$ROOT/tools/blender-profile")"
S="$(cygpath -w "$(realpath "$1")")"; shift
exec "/c/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background --offline-mode --python-exit-code 1 --python "$S" -- "$@" </dev/null
