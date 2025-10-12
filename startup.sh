#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="./best.pt"
PORT="${PORT:-8000}"

if [ -n "${MODEL_GS_URI:-}" ]; then
  echo "Downloading model from GCS: $MODEL_GS_URI"
  gsutil cp "$MODEL_GS_URI" "$MODEL_PATH"
elif [ -n "${MODEL_URL:-}" ]; then
  echo "Downloading model from URL: $MODEL_URL"
  curl -L "$MODEL_URL" -o "$MODEL_PATH"
elif [ -n "${MODEL_FILE_ID:-}" ]; then
  echo "Downloading model from Google Drive using gdown (file id: $MODEL_FILE_ID)"
  python -m pip install --no-cache-dir gdown
  gdown "$MODEL_FILE_ID" -O "$MODEL_PATH"
else
  echo "No MODEL_GS_URI / MODEL_URL / MODEL_FILE_ID provided. Expecting best.pt in repo root."
fi

echo "Starting uvicorn on 0.0.0.0:$PORT"
exec uvicorn server:app --host 0.0.0.0 --port "$PORT" --workers 1
