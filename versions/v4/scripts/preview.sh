#!/usr/bin/env bash
# Renders views in two parallel Blender processes. Usage: scripts/preview.sh [draft] view...
cd "$(dirname "$0")/.."; D=""; [ "$1" = draft ] && { D=draft; shift; }
A=(); B=(); i=0; for v in "$@"; do if ((i++ % 2)); then B+=("$v"); else A+=("$v"); fi; done
bash scripts/blender.sh scripts/render_previews.py $D "${A[@]}" & [ ${#B[@]} -gt 0 ] && bash scripts/blender.sh scripts/render_previews.py $D "${B[@]}" & wait
