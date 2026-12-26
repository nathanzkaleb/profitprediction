#!/usr/bin/env bash
# Train the model and start the API.
set -euo pipefail
cd "$(dirname "$0")"
python -m src.train
exec uvicorn src.api:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"
