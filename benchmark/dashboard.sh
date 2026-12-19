#!/usr/bin/env bash
# Open the benchmark dashboard (Trackio, local only). Run trackio_mirror.py --watch alongside it.
set -euo pipefail
export TRACKIO_DIR="${TRACKIO_DIR:-$HOME/.cache/sedenoss/trackio}"
# Colours follow run order: dprnn-paper, dprnn-deep, tf, tf-demix, tf-demix-mc, leaderboard.
# Validation quality first, then losses, optimiser, bookkeeping.
export TRACKIO_PLOT_ORDER="val/si_sdr_improvement_db,val/si_sdr_db,val/*,train/*,optim/*,time/*"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 GRADIO_ANALYTICS_ENABLED=False DO_NOT_TRACK=1
PORT="${GRADIO_SERVER_PORT:-7860}"
export GRADIO_SERVER_PORT="$PORT"
echo "denoise : http://localhost:$PORT/?project=sedenoss-denoise&x_axis=time"
echo "separate: http://localhost:$PORT/?project=sedenoss-separate&x_axis=time"
echo "mixed   : http://localhost:$PORT/?project=sedenoss-mixed&x_axis=time"
echo "aftershock: http://localhost:$PORT/?project=sedenoss-aftershock&x_axis=time"
exec uvx -q trackio==0.47.0 show --no-footer \
  --color-palette "${SEDENOSS_PALETTE:-#6b7280,#d97706,#2563eb,#0d9488,#c026d3,#111827}" "$@"
