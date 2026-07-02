#!/bin/bash
# V6 Round 2 — launch training on gpu-l40-1

export PYTHONUNBUFFERED=1
export HF_HOME=/tmp/hf_cache_091

# Recreate work directory
mkdir -p /tmp/v6_work
rm -rf /tmp/v6_work/v6_model /tmp/v6_work/exported_data /tmp/v6_work/graph_export
ln -sf /home/u202420081000091/v6_training/v6_model /tmp/v6_work/v6_model
ln -sf /home/u202420081000091/v6_training/exported_data /tmp/v6_work/exported_data
ln -sf /home/u202420081000091/v6_training/graph_export /tmp/v6_work/graph_export

cd /tmp/v6_work
rm -f v6_best_model.pt train_output.log

echo "=== V6 Training Round 2 ==="
echo "Started: $(date)"
echo "Config: aria_weight=0.15, stages=80/120/100, warmup=15, no early stop"

/home/u202420081000091/miniconda3/envs/ner_four/bin/python -u /home/u202420081000091/v6_training/run_train.py 2>&1 | tee /tmp/v6_work/train_output.log

echo "Done: $(date)"
