#!/usr/bin/env bash
set -e

API_URL="${API_URL:-http://127.0.0.1:8000}"

curl -s -X POST "${API_URL}/predict" \
  -H "Content-Type: application/json" \
  -d @examples/predict_request.json | python3 -m json.tool
