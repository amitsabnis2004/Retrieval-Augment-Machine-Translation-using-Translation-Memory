#!/bin/sh
# One-time setup on Linux or Mac: sh setup.sh <folder with the two ramt-*.zip files>
set -eu
cd "$(dirname "$0")"
if [ $# -ne 1 ] || [ ! -d "$1" ]; then
  echo "Usage: sh setup.sh <folder with ramt-base-models.zip and ramt-<run>.zip>" >&2
  exit 1
fi
zips=$(cd "$1" && pwd)
docker compose build
mkdir -p bundle
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$zips:/zips:ro" -v "$(pwd)/bundle:/out" \
  ramt-api python -m src.app.bundle unpack --from /zips --to /out
echo "Setup is done. Start the app with: docker compose up"
