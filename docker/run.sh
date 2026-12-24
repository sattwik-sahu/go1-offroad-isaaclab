#!/usr/bin/env bash
# Run every project command inside Docker. Results always land in this folder on the host.
#
#   docker/run.sh build                      build the image
#   docker/run.sh shell                      interactive shell
#   docker/run.sh test                       unit tests
#   docker/run.sh smoke                      tiny training run to check the whole pipeline
#   docker/run.sh train [key=value ...]      full training, detached (survives closing the terminal)
#   docker/run.sh resume <run|latest> [...]  continue from a checkpoint, detached
#   docker/run.sh play  [args ...]           roll out the newest policy and record a video
#   docker/run.sh export [args ...]          export the newest policy with LEAPP
#   docker/run.sh logs | stop                follow / stop the detached training container
#   docker/run.sh exec <cmd ...>             run anything else in a fresh container
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd)
NAME=${GO1_CONTAINER:-go1-offroad-train}
mkdir -p "$ROOT"/.docker-cache/{wandb,warp,xdg} "$ROOT/logs"

# Settings from docker/.env (git-ignored) and, if no key is set, the existing `wandb login`.
[ -f .env ] && { set -a; . ./.env; set +a; }
if [ -z "${WANDB_API_KEY:-}" ] && [ -f ~/.netrc ]; then
  WANDB_API_KEY=$(python3 -c 'import netrc; a=netrc.netrc().authenticators("api.wandb.ai"); print(a[2] if a else "")' 2>/dev/null || true)
fi
export WANDB_API_KEY
export GO1_UID=${GO1_UID:-$(id -u)} GO1_GID=${GO1_GID:-$(id -g)}

tty_flag() { [ -t 0 ] && [ -t 1 ] || echo "-T"; }
run() { docker compose run --rm $(tty_flag) train "$@"; }
run_detached() {
  if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "$NAME is already running. Use: docker/run.sh logs | stop" >&2; exit 1
  fi
  docker rm "$NAME" >/dev/null 2>&1 || true
  docker compose run -d --name "$NAME" train "$@"
  echo "Training detached as '$NAME'. Follow: docker/run.sh logs   Stop: docker/run.sh stop"
}

cmd=${1:-help}; shift || true
case "$cmd" in
  # --builder default: other buildx builders cannot see local images and would download the 34 GB base again
  build)  docker buildx build --builder default --load -t "${GO1_IMAGE:-go1-offroad:latest}" \
            --build-arg BASE_IMAGE="${GO1_BASE_IMAGE:-nvcr.io/nvidia/isaac-lab:3.0.0}" "$@" . ;;
  shell)  run bash ;;
  test)   run python -m pytest -p no:cacheprovider "$@" ;;
  smoke)  run python scripts/train.py experiment=smoke "$@" ;;
  train)  run_detached python scripts/train.py "$@" ;;
  resume) run_detached python scripts/train.py resume="${1:-latest}" "${@:2}" ;;
  play)   run python scripts/play.py "$@" ;;
  export) run python scripts/export_policy.py "$@" ;;
  logs)   docker logs -f --tail 80 "$NAME" ;;
  stop)   docker stop -t 60 "$NAME" ;;
  exec)   run "$@" ;;
  *)      sed -n '2,15p' run.sh ;;
esac
