"""
Launch V6 Round 2 — minimal version, higher timeouts.
"""
import paramiko
import time

HOST = '172.18.101.241'
PORT = 20058
USER = 'u202420081000091'
PASS = 'h1he2li3'
GPU = 'gpu-l40-1'

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(HOST, port=PORT, username=USER, password=PASS,
            look_for_keys=False, allow_agent=False, timeout=30)
print("Connected.")

def sh(cmd, t=30):
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=t)
    out = stdout.read().decode()
    err = stderr.read().decode()
    if err:
        print("  ERR:", err[:200])
    return out.strip()

def gpu(cmd, t=30):
    return sh(f'ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 {GPU} "{cmd}"', t)

# 1. Ensure /tmp/v6_work exists on GPU
print("Setup GPU /tmp/v6_work...")
out = gpu(
    'mkdir -p /tmp/v6_work 2>/dev/null; '
    'rm -rf /tmp/v6_work/v6_model /tmp/v6_work/exported_data /tmp/v6_work/graph_export 2>/dev/null; '
    'ln -sf /home/u202420081000091/v6_training/v6_model /tmp/v6_work/v6_model; '
    'ln -sf /home/u202420081000091/v6_training/exported_data /tmp/v6_work/exported_data; '
    'ln -sf /home/u202420081000091/v6_training/graph_export /tmp/v6_work/graph_export; '
    'test -f /tmp/v6_work/v6_model/config.py && echo SETUP_OK || echo SETUP_FAIL',
    t=30
)
print(f"  {out}")

# 2. Write launch script to GPU /tmp
launch = """#!/bin/bash
export PYTHONUNBUFFERED=1
export HF_HOME=/tmp/hf_cache_091
mkdir -p /tmp/hf_cache_091
cd /tmp/v6_work
rm -f v6_best_model.pt train_output.log train_error.log
echo "=== V6 Round 2 Start: $(date) ==="
echo "aria_weight=0.15 stages=80/120/100 warmup=15 no_early_stop"
/home/u202420081000091/miniconda3/envs/ner_four/bin/python -u /home/u202420081000091/v6_training/run_train.py 2>&1 | tee /tmp/v6_work/train_output.log
echo "=== V6 Round 2 Done: $(date) ==="
"""
print("Write launch script...")
out = gpu(f'cat > /tmp/launch_v6.sh << "EOF"\n{launch}\nEOF\nchmod +x /tmp/launch_v6.sh && echo WRITTEN', t=30)
print(f"  {out}")

# 3. Kill old processes
print("Clean old processes...")
out = gpu('pkill -f run_train.py 2>/dev/null; sleep 1; echo CLEAN', t=30)
print(f"  {out}")

# 4. Kill old tmux, create new session
print("Launch tmux session...")
sh('tmux kill-session -t v6_train 2>/dev/null; echo old_killed')
sh(f'tmux new-session -d -s v6_train "ssh {GPU} bash /tmp/launch_v6.sh"', t=15)
time.sleep(2)
out = sh('tmux list-sessions 2>&1', t=15)
print(f"  tmux: {out}")

# 5. Wait and check training
print("Waiting for training to start (20s)...")
time.sleep(20)
out = gpu('tail -15 /tmp/v6_work/train_output.log 2>/dev/null || echo NO_LOG_YET', t=60)
print(f"\n=== Training log ===\n{out}")

out = gpu('nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader 2>/dev/null', t=60)
print(f"\nGPU: {out}")

ssh.close()
print("\nDone.")
