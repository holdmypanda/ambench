#!/usr/bin/env bash

set -euo pipefail

AMBENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

git -C "$AMBENCH_ROOT" submodule update --init --recursive ext/pyroki ext/acados

# Pin the jaxls API used by the vendored Pyroki IK costs.
uv pip install --overrides <(echo 'jaxls @ git+https://github.com/brentyi/jaxls.git@b4c81518e237070f8627ad97274a1eb0dd4f9301') \
  -e "$AMBENCH_ROOT/ext/pyroki" "numpy>=2" "jax[cpu]>=0.6,<0.7"

cmake -S "$AMBENCH_ROOT/ext/acados" \
  -B "$AMBENCH_ROOT/ext/acados/build" \
  -DACADOS_WITH_QPOASES=ON
cmake --build "$AMBENCH_ROOT/ext/acados/build" --target install --parallel 4
uv pip install -e "$AMBENCH_ROOT/ext/acados/interfaces/acados_template"

uv pip install -e "$AMBENCH_ROOT/source/ambench"
uv pip install -e "$AMBENCH_ROOT/source/ambench_learn"

echo "AM-Bench and its Pyroki and acados dependencies are installed."
