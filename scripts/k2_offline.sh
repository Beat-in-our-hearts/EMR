#!/usr/bin/env bash
# Reproduce the 100STYLE validation set in outputs/k2 with the locally generated K2 fits.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p outputs/k2
if [[ "${REBUILD:-0}" == 1 ]]; then
    python scripts/setup/derive_k2.py --src "${K2_SRC:?Set K2_SRC to the source model directory}"
    python scripts/setup/fit_collision_spheres.py --robot kepler_k2 > outputs/k2/spheres.log 2>&1
    python scripts/setup/fit_collision_capsules.py --robot kepler_k2 --mirror --shrink-mm 5 --shrink-mm-links wrist=1,hip_roll=1 > outputs/k2/caps.log 2>&1
    python scripts/setup/fit_floor_points.py --robot kepler_k2 >outputs/k2/floor.log 2>&1
fi
python scripts/retarget/locomotion.py --robot kepler_k2 --motion data/datasets/locomotion/100style_soma_bench800/{Neutral_FW,Neutral_SW,March_FW,Waving_FW,Aeroplane_FW,Neutral_TR1}.npz --devices 3 --out-dir k2/soma > outputs/k2/soma.log 2>&1
python scripts/eval/locomotion.py --run soma=k2/soma --out k2/eval_soma > outputs/k2/eval_soma.log 2>&1
python scripts/retarget/locomotion.py --robot kepler_k2 --motion data/datasets/locomotion/100style_smplx_bench800/{Neutral_FW,Waving_FW}.npz --devices 2 --out-dir k2/smplx > outputs/k2/smplx.log 2>&1
python scripts/eval/locomotion.py --run smplx=k2/smplx --out k2/eval_smplx > outputs/k2/eval_smplx.log 2>&1
python scripts/tools/check_k2.py
if [[ "${VIDEO:-0}" == 1 ]]; then
    python scripts/visualize/k2.py outputs/k2/{soma,smplx}/*.npz
fi
