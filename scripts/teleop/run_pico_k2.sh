#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD:${XR_DEPS:-$PWD/../xr_deps}${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export DISPLAY="${DISPLAY:-:0}"
mkdir -p outputs/k2_pico
if [[ " $* " != *" --demo "* ]] && ! pgrep -x RoboticsService >/dev/null; then
    service="${PICO_SERVICE:-../pico/app/opt/apps/roboticsservice/runService.sh}"
    [[ -f "$service" ]] || { echo "Set PICO_SERVICE or start RoboticsService first" >&2; exit 1; }
    nohup bash "$service" >outputs/k2_pico/service.log 2>&1 </dev/null
    sleep 2
fi
exec .venv/bin/python -u scripts/teleop/pico_k2.py "$@"
