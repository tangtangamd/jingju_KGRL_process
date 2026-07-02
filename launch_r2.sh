#!/bin/bash
export PYTHONUNBUFFERED=1
export HF_HOME=/tmp/hf_cache_091
mkdir -p /tmp/hf_cache_091
cd /tmp/v6_work
rm -f v6_best_model.pt train_output.log
echo "=== V6 Round 2: $(date) ==="
echo "aria=0.15 stages=80/120/100 warmup=15 no_early_stop"
/home/u202420081000091/miniconda3/envs/ner_four/bin/python -u /home/u202420081000091/v6_training/run_train.py 2>&1 | tee /tmp/v6_work/train_output.log
echo "=== DONE: $(date) ==="
