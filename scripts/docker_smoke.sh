#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
image="${IMAGE:-route-lab:1.0.0}"
port="${PORT:-8010}"
if [[ "${SKIP_BUILD:-0}" != 1 ]]; then
  test -f work/releases/index.json || { echo "Сначала выполните bash scripts/demo.sh"; exit 1; }
  docker build -t "$image" .
fi
container=""
cleanup() {
  if [[ -n "$container" ]]; then docker rm -f "$container" >/dev/null || true; fi
}
trap cleanup EXIT
for target in candidate stable; do
  container=$(docker run --rm -d --cpus=1 --memory=768m -p "127.0.0.1:$port:8000" \
               -e ROUTE_RELEASE="$target" "$image")
  python -m scripts.smoke --url "http://127.0.0.1:$port" --expect "$target" || {
    docker logs "$container"; exit 1;
  }
  cleanup
  container=""
done
