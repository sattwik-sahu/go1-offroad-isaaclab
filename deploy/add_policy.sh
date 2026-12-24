#!/usr/bin/env bash
# Make a trained checkpoint available on the robot, as deploy/policies/<name>.
#
#   deploy/add_policy.sh <checkpoint.pt> <name>     export the checkpoint, then add it. ONLY ON THE TRAINING PC (GPU)
#   deploy/add_policy.sh <leapp folder> <name>      add a bundle that is already exported. Works anywhere
set -euo pipefail
[ $# -eq 2 ] || { sed -n '2,5p' "$0"; exit 1; }
cd "$(dirname "$0")/.."
source=${1#"$PWD"/} name=$2
[[ $name =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "Use only letters, digits, _ . - in the name."; exit 1; }
target=deploy/policies/$name
[ ! -e "$target" ] || { echo "$target exists already. Delete it first or choose another name."; exit 1; }
if [[ $source == *.pt ]]; then
  bundle=$(dirname "$source")/leapp
  if [ "$(cat "$bundle/checkpoint.txt" 2>/dev/null)" != "$(basename "$source")" ]; then
    nvidia-smi >/dev/null 2>&1 || {
      echo "Exporting a checkpoint needs the training PC with its GPU. Run this there, then copy $target here."; exit 1; }
    # The export always writes to <run>/leapp. Keep a bundle of another checkpoint that is there.
    kept=""
    if [ -d "$bundle" ]; then kept=$bundle.kept; mv "$bundle" "$kept"; fi
    restore() { if [ -n "$kept" ]; then rm -rf "$bundle"; mv "$kept" "$bundle"; fi; }
    trap restore EXIT
    docker/run.sh export "$source"
  fi
else
  bundle=$source
fi
[ -f "$bundle/Go1Offroad-Locomotion-GO1.onnx" ] || { echo "No exported policy in $bundle."; exit 1; }
cp -r "$bundle" "$target"
chmod -R a+rX "$target"
echo "$source" > "$target/source.txt"
echo "Added $target. Copy the folder to the Jetson, see docs/deploy_jetson.md."
