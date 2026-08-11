#!/usr/bin/env bash
# ============================================================================
# SA-NODE long-horizon experiment pipeline.
#   ./run_all.sh smoke     quick validation pass (~30-45 min CPU)
#   ./run_all.sh full      paper-scale runs (~5-8 h CPU); requires smoke first
# Order: experiments -> figures -> tables -> checks.
# ============================================================================
set -euo pipefail

STAGE="${1:-smoke}"
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
PY="${PYTHON:-python3}"

if [ "$STAGE" = "full" ] && [ ! -d "results/smoke" -o -z "$(ls -A results/smoke 2>/dev/null)" ]; then
  echo "ERROR: run './run_all.sh smoke' first and review the results." >&2
  exit 1
fi

echo "== [1/7] P1 pendulum =="
"$PY" experiments/run_P1_pendulum.py --config "configs/$STAGE/P1.yaml"
echo "== [2/7] P2 N-vs-T sweep =="
"$PY" experiments/run_P2_NvsT.py --config "configs/$STAGE/P2.yaml"
echo "== [3/7] P3 eps sweep =="
"$PY" experiments/run_P3_eps_sweep.py --config "configs/$STAGE/P3.yaml"
echo "== [4/7] P4 Duffing =="
"$PY" experiments/run_P4_duffing.py --config "configs/$STAGE/P4.yaml"
echo "== [5/7] F1 certification =="
"$PY" experiments/run_F1_certification.py --config "configs/$STAGE/F1.yaml"
echo "== [6/7] C1 head-to-head =="
"$PY" experiments/run_C1_head2head.py --config "configs/$STAGE/C1.yaml"
echo "== [7/7] F3 oscillation measurement =="
"$PY" experiments/run_F3_oscillation.py --config "configs/$STAGE/F3.yaml"

echo "== P5: predicted-IC deployment (reuses P1 windows, no training) =="
"$PY" experiments/run_P5_predicted_ic.py --config "configs/$STAGE/P5.yaml"

echo "== left-limit postprocess: unify error convention across archives =="
STAGE="$STAGE" "$PY" experiments/recompute_left_limit.py

echo "== F4: orbital hypotheses + phase sweep (reuses F1 checkpoints) =="
"$PY" experiments/run_F4_orbital.py --config "configs/$STAGE/F4.yaml"

echo "== F0: autonomous arm (Thm 4.13 / Cor 4.18 regime) =="
"$PY" experiments/run_F0_autonomous.py --config "configs/$STAGE/F0.yaml"
STAGE="$STAGE" "$PY" experiments/reanalyze_F0.py

echo "== F5: warm-started autonomous arm (reuses F1 checkpoints) =="
"$PY" experiments/run_F5_warmstart.py --config "configs/$STAGE/F5.yaml"

echo "== W0: single-window width sweep =="
"$PY" experiments/run_W0_width.py --config "configs/$STAGE/W0.yaml"

echo "== A1: analysis supplements (no training) =="
STAGE="$STAGE" "$PY" experiments/run_A1_supplements.py

if [ "$STAGE" = "full" ]; then
  echo "== figures =="
  for f in figures/fig_*.py; do "$PY" "$f"; done
  echo "== tables =="
  "$PY" tables/make_tables.py
  echo "== checks =="
  "$PY" checks/check_no_grey.py
  "$PY" checks/check_aspect.py
  "$PY" checks/check_numbers.py
fi

echo "DONE ($STAGE). Results under results/$STAGE/"
