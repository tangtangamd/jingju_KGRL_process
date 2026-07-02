"""Deploy and launch V7 training on remote GPU."""
import paramiko
import time
import os
import sys

HOST = '172.18.101.241'
PORT = 20058
USER = 'u202420081000091'
PASS = 'h1he2li3'
GPU = 'gpu-l40-1'
NFS_BASE = '/home/u202420081000091/v7_training'
V6_NFS = '/home/u202420081000091/v6_training'
LOCAL_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(HOST, port=PORT, username=USER, password=PASS,
            look_for_keys=False, allow_agent=False, timeout=30)
print("Connected to login node.\n")

def sh(cmd, t=30):
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=t)
    out = stdout.read().decode()
    err = stderr.read().decode()
    if err:
        print("  ERR:", err[:300])
    return out.strip()

def gpu_cmd(cmd, t=30):
    return sh(f'ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 {GPU} "{cmd}"', t)


# ═══════════════════════════════════════════════════
# Step 1: Create NFS directories and upload V7 code
# ═══════════════════════════════════════════════════
print("=== Step 1: Setup NFS ===")
sh(f'mkdir -p {NFS_BASE}/v7_model/models {NFS_BASE}/v6_model/models', t=10)
print(f"  Created {NFS_BASE}")

# Upload V7 code files via SFTP
print("\n  Uploading V7 code...")
sftp = ssh.open_sftp()

v7_files = [
    '__init__.py', 'config.py', 'data_loader.py', 'decoder.py',
    'evaluate.py', 'losses.py', 'run_train.py', 'train.py',
]
for f in v7_files:
    local = os.path.join(LOCAL_BASE, 'v7_model', f)
    if os.path.isfile(local):
        remote = os.path.join(NFS_BASE, 'v7_model', f).replace('\\', '/')
        sftp.put(local, remote)
        print(f"    {f} OK")

# Upload V7 model files
v7_model_files = ['__init__.py', 'rgat.py', 'v7_model.py']
for f in v7_model_files:
    local = os.path.join(LOCAL_BASE, 'v7_model', 'models', f)
    if os.path.isfile(local):
        remote = os.path.join(NFS_BASE, 'v7_model', 'models', f).replace('\\', '/')
        sftp.put(local, remote)
        print(f"    models/{f} OK")

# Upload V6 code (dependency)
print("\n  Uploading V6 code (dependency)...")
v6_local = os.path.join(LOCAL_BASE, 'v6_model')
for root, dirs, files in os.walk(v6_local):
    for f in files:
        if f.endswith('.py'):
            local_path = os.path.join(root, f)
            rel_path = os.path.relpath(local_path, LOCAL_BASE).replace('\\', '/')
            remote_path = os.path.join(NFS_BASE, rel_path).replace('\\', '/')
            try:
                sftp.put(local_path, remote_path)
            except Exception as e:
                print(f"    SKIP {rel_path}: {e}")
print("  V6 code uploaded")

sftp.close()

# Verify NFS setup
out = sh(f'test -f {NFS_BASE}/v7_model/config.py && test -f {NFS_BASE}/v7_model/train.py && echo NFS_OK || echo NFS_FAIL', t=10)
print(f"  NFS verify: {out}")

# ═══════════════════════════════════════════════════
# Step 2: Setup GPU node /tmp/v7_work
# ═══════════════════════════════════════════════════
print("\n=== Step 2: Setup GPU /tmp/v7_work ===")
setup_cmd = (
    'mkdir -p /tmp/v7_work 2>/dev/null; '
    'rm -rf /tmp/v7_work/v7_model /tmp/v7_work/v6_model '
    '/tmp/v7_work/exported_data /tmp/v7_work/graph_export 2>/dev/null; '
    f'ln -sf {NFS_BASE}/v7_model /tmp/v7_work/v7_model; '
    f'ln -sf {NFS_BASE}/v6_model /tmp/v7_work/v6_model; '
    f'ln -sf {V6_NFS}/exported_data /tmp/v7_work/exported_data; '
    f'ln -sf {V6_NFS}/graph_export /tmp/v7_work/graph_export; '
    f'test -f /tmp/v7_work/v7_model/config.py && test -f /tmp/v7_work/graph_export/graph_data.pt && echo SETUP_OK || echo SETUP_FAIL'
)
out = gpu_cmd(setup_cmd, t=30)
print(f"  {out}")

# Verify GPU setup
out = gpu_cmd('python -c "import torch; print(\"torch:\", torch.__version__, \"CUDA:\", torch.cuda.is_available()); print(\"GPU:\", torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\")"', t=30)
print(f"  GPU env: {out}")

# ═══════════════════════════════════════════════════
# Step 3: Create launch script on GPU
# ═══════════════════════════════════════════════════
print("\n=== Step 3: Launch script ===")
launch = r"""#!/bin/bash
export PYTHONUNBUFFERED=1
export HF_HOME=/tmp/hf_cache_v7
mkdir -p /tmp/hf_cache_v7
cd /tmp/v7_work
rm -f v7_best_model.pt train_output.log train_error.log
echo "=== V7 Training Start: $(date) ==="
echo "Config: ComplEx-only decoder, rdf_type, IS_INVERSE, type-constrained neg-sampling, role_type_emb"
echo "         L_recog=removed, L_inv=removed, L_attn=enabled, RotatE=removed(V7R2)"
/home/u202420081000091/miniconda3/envs/ner_four/bin/python -u /tmp/v7_work/v7_model/run_train.py 2>&1 | tee /tmp/v7_work/train_output.log
echo "=== V7 Training Done: $(date) ==="
"""
out = gpu_cmd(f'cat > /tmp/launch_v7.sh << "EOF"\n{launch}\nEOF\nchmod +x /tmp/launch_v7.sh && echo WRITTEN', t=30)
print(f"  {out}")

# ═══════════════════════════════════════════════════
# Step 4: Kill old processes and launch
# ═══════════════════════════════════════════════════
print("\n=== Step 4: Launch training ===")
out = gpu_cmd('pkill -f run_train.py 2>/dev/null; sleep 1; echo CLEAN', t=15)
print(f"  Kill old: {out}")

sh('tmux kill-session -t v7_train 2>/dev/null; echo old_killed', t=10)
sh(f'tmux new-session -d -s v7_train "ssh {GPU} bash /tmp/launch_v7.sh"', t=15)
time.sleep(2)
out = sh('tmux list-sessions 2>&1', t=15)
print(f"  tmux sessions: {out}")

# ═══════════════════════════════════════════════════
# Step 5: Wait and verify training started
# ═══════════════════════════════════════════════════
print("\n=== Step 5: Verify training ===")
print("  Waiting for training to initialize (30s)...")
time.sleep(30)
out = gpu_cmd('tail -25 /tmp/v7_work/train_output.log 2>/dev/null || echo NO_LOG_YET', t=60)
print(f"\n=== Training log ===\n{out}")

out = gpu_cmd('nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader 2>/dev/null', t=60)
print(f"\nGPU status: {out}")

ssh.close()
print("\n=== Deploy complete ===")
print(f"Monitor: ssh -p {PORT} {USER}@{HOST}")
print(f"         tmux attach -t v7_train")
print(f"         ssh {GPU} tail -f /tmp/v7_work/train_output.log")
