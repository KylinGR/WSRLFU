#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=${ROBUST_SOLVER_CACHE:-${XDG_CACHE_HOME:-"$HOME/.cache"}/wsrlfu-modern-robust}
mkdir -p "$base"
obtain() {
    local url=$1 path=$2 ref=$3
    if [[ ! -d "$path/.git" ]]; then
        git clone "$url" "$path"
        git -C "$path" checkout --detach "$ref"
    fi
    [[ $(git -C "$path" rev-parse HEAD) == "$ref" ]]
}
obtain 'https://github.com/ai-fm/Code-for-Multi-Environment-POMDPs-Discrete-Model-Uncertainty-Under-Partial-Observability.git' "$base/ab" b80ea2370f3fe6457f5323eda83753d618b47b3d
obtain 'https://github.com/SUMI-lab/KAPS.git' "$base/kaps" 4d35eef6c442521139d1786e31c6d6fbf322788f
if [[ ! -x "$base/ab-env/bin/python" ]]; then
    uv venv --python 3.10 "$base/ab-env"
fi
if [[ ! -x "$base/kaps-env/bin/python" ]]; then
    uv venv --python 3.13 "$base/kaps-env"
fi
uv pip install --python "$base/ab-env/bin/python" numpy==1.26.4 scipy==1.15.3 gurobipy==13.0.2
uv pip install --python "$base/kaps-env/bin/python" numpy==2.5.5 scipy==1.18.1 gymnasium==1.4.0 rich==15.0.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$here"
sha256sum -c protocol.sha256
sha256sum -c implementation.sha256
sha256sum -c addition.sha256
py="$base/ab-env/bin/python"
args=(--ab "$base/ab" --kaps "$base/kaps" --kpython "$base/kaps-env/bin/python")
"$py" benchmark.py "${args[@]}"
"$py" run.py fit "${args[@]}"
"$py" run.py test
"$py" blind_menu.py fit
"$py" blind_menu.py test
"$py" verify.py
