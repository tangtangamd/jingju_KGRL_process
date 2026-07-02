"""Deploy and launch V7 training on remote GPU — standalone, no v6_model/ dependency needed."""
import paramiko
import time
import os

HOST = '172.18.101.241'
PORT = 20058
USER = 'u202420081000091'
PASS = 'h1he2li3'
GPU = 'gpu-l40-1'
NFS_BASE = '/home/u202420081000091/v6_training'
CONDA_PYTHON = '/home/u202420081000091/miniconda3/envs/ner_four/bin/python'

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(HOST, port=PORT, username=USER, password=PASS,
            look_for_keys=False, allow_agent=False, timeout=60)
print('Connected to login node.\n')


def sh(cmd, t=30):
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=t)
    out = stdout.read().decode('utf-8', errors='replace')
    err = stderr.read().decode('utf-8', errors='replace')
    if err:
        print('  ERR:', err[:200])
    return out.strip()


def gpu(cmd, t=30):
    return sh(f'ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 {GPU} "{cmd}"', t)


# ── Step 1: Check current GPU state ──
print('=== Current GPU State ===')
out = gpu('nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader 2>/dev/null', t=15)
print(f'GPU: {out}')
out = gpu('ps aux | grep python | grep -v grep || echo "no python procs"', t=15)
print(f'Procs: {out[:300]}')
print()

# ── Step 2: Upload V7 files to NFS ──
print('=== Uploading V7 files to NFS ===')
sftp = ssh.open_sftp()

local_v7 = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v7_model')
remote_v7 = f'{NFS_BASE}/v7_model'

# Ensure remote dirs exist
for d in [f'{NFS_BASE}/v7_model/models']:
    try:
        sftp.mkdir(d)
    except:
        pass

# Upload v7_model files
for root, dirs, files in os.walk(local_v7):
    for fname in files:
        local_path = os.path.join(root, fname)
        rel_path = os.path.relpath(local_path, local_v7).replace('\\', '/')
        remote_path = f'{remote_v7}/{rel_path}'
        try:
            sftp.put(local_path, remote_path)
            print(f'  OK: {rel_path}')
        except Exception as e:
            print(f'  FAIL: {rel_path} - {e}')

sftp.close()
print('Upload complete.\n')

# ── Step 3: Verify NFS files ──
print('=== Verifying NFS files ===')
out = sh(f'ls {NFS_BASE}/v7_model/*.py {NFS_BASE}/v7_model/models/*.py', t=10)
print(f'Files: {out}')
out = sh(f'{CONDA_PYTHON} -c "import sys; sys.path.insert(0, \'{NFS_BASE}\'); from v7_model.config import V7Config; c=V7Config(); print(\'V7Config OK, decoder2=\', c.decoder2, \'patience=\', c.patience)"', t=15)
print(f'Import test: {out}')
print()

# ── Step 4: Setup GPU /tmp/v7_work ──
print('=== Setting up GPU /tmp/v7_work ===')
# Copy code and create symlinks on GPU node
setup_cmd = (
    'mkdir -p /tmp/v7_work 2>/dev/null; '
    'rm -rf /tmp/v7_work/v7_model /tmp/v7_work/v6_model 2>/dev/null; '
    f'cp -r {NFS_BASE}/v7_model /tmp/v7_work/v7_model; '
    f'cp -r {NFS_BASE}/v6_model /tmp/v7_work/v6_model; '
    f'ln -sf {NFS_BASE}/exported_data /tmp/v7_work/exported_data; '
    f'ln -sf {NFS_BASE}/graph_export /tmp/v7_work/graph_export; '
    'rm -f /tmp/v7_work/v7_best_model.pt /tmp/v7_work/train_output.log /tmp/v7_work/train_error.log; '
    'echo SETUP_OK'
)
out = gpu(setup_cmd, t=60)
print(f'Setup: {out}')

# Verify GPU files
out = gpu('ls /tmp/v7_work/v7_model/*.py /tmp/v7_work/v7_model/models/*.py', t=10)
print(f'GPU files: {out}')
out = gpu('ls -la /tmp/v7_work/exported_data /tmp/v7_work/graph_export/graph_data.pt 2>&1 | head -5', t=10)
print(f'Symlinks: {out}')
print()

# ── Step 5: Write launcher script on GPU node ──
print('=== Writing launcher script on GPU ===')
launcher = f'''#!/bin/bash
export PYTHONUNBUFFERED=1
export HF_HOME=/tmp/hf_cache_091
mkdir -p /tmp/hf_cache_091

cd /tmp/v7_work

echo "=== V7 Training Start: $(date) ==="
echo "V7: decoder2=rotate, rdf_type=True, inv_share=True, patience=999"
echo "V7: warmup=10, recog_w=0.05, attn_lambda=0.10, stagger_stage3=True"
echo "V7: lr_milestone_offset=10"

rm -f v7_best_model.pt

{CONDA_PYTHON} -u /tmp/v7_work/v7_model/run_train.py 2>&1 | tee /tmp/v7_work/train_output.log

echo "=== V7 Training Done: $(date) ==="
'''

out = gpu(f'cat > /tmp/launch_v7.sh << "ENDOFSCRIPT"\n{launcher}\nENDOFSCRIPT\nchmod +x /tmp/launch_v7.sh && echo WRITTEN', t=30)
print(f'Launcher: {out}')

# Verify launcher
out = gpu('head -5 /tmp/launch_v7.sh', t=10)
print(f'Launcher preview: {out}')
print()

# ── Step 6: Quick dry-run (just import test on GPU) ──
print('=== Dry-run import test on GPU ===')
test_cmd = f'cd /tmp/v7_work && {CONDA_PYTHON} -c "'
test_cmd += 'import sys; sys.path.insert(0, \'/tmp/v7_work\'); '
test_cmd += 'from v7_model.config import V7Config; '
test_cmd += 'c = V7Config(); '
test_cmd += 'c.data_dir = \'/tmp/v7_work\'; '
test_cmd += 'c.device = \'cuda\'; '
test_cmd += 'print(f\'V7Config OK: decoder2={c.decoder2}, patience={c.patience}, warmup={c.warmup_epochs}\'); '
test_cmd += 'print(f\'  recog_w={c.recog_edge_weight}, attn_lambda={c.lambda_attn}, stagger={c.stagger_stage3}\'); '
test_cmd += 'print(f\'  lr_offset={c.lr_milestone_offset}\')"'
out = gpu(test_cmd, t=30)
print(f'Import test: {out}')
print()

# ── Step 7: Start tmux session ──
print('=== Starting V7 tmux session ===')
# Kill old v7 session if exists
sh('tmux kill-session -t v7 2>/dev/null; sleep 1; echo old_killed', t=15)

# Start new session: login node tmux that SSHs to GPU and runs launcher
# The key difference from R4: use bash -c to ensure proper shell expansion
start_cmd = f'tmux new-session -d -s v7 "ssh -o StrictHostKeyChecking=no {GPU} bash /tmp/launch_v7.sh"'
out = sh(start_cmd, t=15)
print(f'tmux start: {out}')

time.sleep(3)
out = sh('tmux list-sessions 2>&1', t=10)
print(f'Sessions: {out}')
print()

# ── Step 8: Wait and verify training actually starts ──
print('=== Waiting 45s for training to initialize ===')
time.sleep(45)

out = gpu('tail -20 /tmp/v7_work/train_output.log 2>/dev/null || echo NO_LOG_YET', t=30)
print(f'--- V7 Training Log ---\n{out}\n---')

out = gpu('nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader 2>/dev/null', t=15)
print(f'GPU: {out}')

out = gpu('ps aux | grep python | grep -v grep || echo "no python procs"', t=15)
print(f'Python procs: {out[:500]}')

# Check tmux once more
out = sh('tmux list-sessions 2>&1', t=10)
print(f'Final sessions: {out}')

ssh.close()
print('\n=== Deployment complete ===')
print('Monitor with:')
print(f'  ssh -p {PORT} {USER}@{HOST}')
print('  tmux attach -t v7')
print('  tail -f /tmp/v7_work/train_output.log  # on gpu-l40-1')
