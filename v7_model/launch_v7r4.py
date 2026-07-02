"""Launch V7R4 training on remote GPU (tmux session)."""
import paramiko
import time
import os

HOST = '172.18.101.241'
PORT = 20058
USER = 'u202420081000091'
PASS = 'h1he2li3'
GPU = 'gpu-l40-1'
NFS_BASE = '/home/u202420081000091/v7_training'

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(HOST, port=PORT, username=USER, password=PASS,
            look_for_keys=False, allow_agent=False, timeout=30)
print('Connected to login node.')

def sh(cmd, t=30):
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=t)
    out = stdout.read().decode(errors='replace')
    err = stderr.read().decode(errors='replace')
    if err and 'Warning' not in err:
        print("  ERR:", err[:200])
    return out.strip()

def gpu_cmd(cmd, t=30):
    return sh(f'ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 {GPU} "{cmd}"', t)

# Step 1: Verify GPU setup
print("\n=== Step 1: Verify GPU ===")
out = gpu_cmd('nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null', t=30)
print(f"  GPU: {out}")

# Step 2: Kill old processes
print("\n=== Step 2: Kill old ===")
gpu_cmd('pkill -f run_train.py 2>/dev/null; sleep 1; echo CLEAN', t=15)
sh('tmux kill-session -t v7_train 2>/dev/null; echo old_killed', t=10)

# Step 3: Clear old log and write launch script
print("\n=== Step 3: Write launch script ===")
gpu_cmd('rm -f /tmp/v7_work/train_output.log /tmp/v7_work/v7_best_model.pt', t=10)

# Write launch script without problematic chars in echo
launch_script = """#!/bin/bash
export PYTHONUNBUFFERED=1
export HF_HOME=/tmp/hf_cache_v7
mkdir -p /tmp/hf_cache_v7
cd /tmp/v7_work
echo "=== V7R4 Training Start: $(date) ==="
echo "Config: mixed negs 75pct type + 25pct uniform, tau 0.15, LR warmup 5ep, filtered negs"
echo "         ComplEx-only, rdf_type, IS_INVERSE, role_type_emb, L_attn"
/home/u202420081000091/miniconda3/envs/ner_four/bin/python -u /tmp/v7_work/v7_model/run_train.py 2>&1 | tee /tmp/v7_work/train_output.log
echo "=== V7R4 Training Done: $(date) ==="
"""

# Upload script directly via SFTP
sftp = ssh.open_sftp()
sftp.putfo(
    __import__('io').BytesIO(launch_script.encode()),
    '/tmp/launch_v7r4_upload.sh'
)
sftp.close()

# Copy from login node to GPU
sh('scp /tmp/launch_v7r4_upload.sh gpu-l40-1:/tmp/launch_v7r4.sh', t=15)
gpu_cmd('chmod +x /tmp/launch_v7r4.sh && echo WRITTEN', t=10)

# Step 4: Launch in tmux
print("\n=== Step 4: Launch tmux ===")
sh(f'tmux new-session -d -s v7_train "ssh {GPU} bash /tmp/launch_v7r4.sh"', t=15)
time.sleep(3)
out = sh('tmux list-sessions 2>&1', t=15)
print(f"  tmux: {out}")

# Step 5: Wait and verify
print("\n=== Step 5: Verify (waiting 45s) ===")
time.sleep(45)
out = gpu_cmd('tail -35 /tmp/v7_work/train_output.log 2>/dev/null || echo NO_LOG', t=60)
print(f"\n=== Log ===\n{out}")

out = gpu_cmd('nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null', t=30)
print(f"\nGPU: {out}")

ssh.close()
print("\n=== Done ===")
