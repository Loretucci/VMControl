#!/usr/bin/env bash
# Sets up MuJoCo Menagerie and links custom environments for mujoco-vmc
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$REPO_ROOT"

if [ ! -d "mujoco_menagerie" ]; then
    echo "==> Cloning Google DeepMind MuJoCo Menagerie..."
    git clone https://github.com/google-deepmind/mujoco_menagerie.git mujoco_menagerie
else
    echo "==> MuJoCo Menagerie already present."
fi

echo "==> Linking custom environments..."
python3 -c "from mujoco_vmc import sync_custom_envs; sync_custom_envs()"
echo "==> Setup complete! You are ready to run all examples."

