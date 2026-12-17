#!/usr/bin/env bash
set -e

if [ ! -d "models/versions" ]; then
  echo "[INFO] No versions found in models/versions/."
  exit 0
fi

echo "=== Model Versions Registry ==="
for d in models/versions/*/; do
  [ -d "$d" ] || continue
  v=$(basename "$d")
  if [ -f "$d/meta.json" ]; then
    info=$(python3 -c "import json; m=json.load(open('$d/meta.json')); print(f\"Date: {m.get('date')} | Model: {m.get('model_id')}\")")
    echo "[$v] $info"
  else
    echo "[$v] meta.json missing"
  fi
done
