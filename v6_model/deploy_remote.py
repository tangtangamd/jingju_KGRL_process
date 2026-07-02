"""
Remote GPU deployment for V6 training via SLURM.

Usage:
  python v6_model/deploy_remote.py
"""
import os
import sys
import time
import paramiko
from paramiko import SSHClient, AutoAddPolicy

REMOTE_HOST = '172.18.101.241'
REMOTE_PORT = 20058
REMOTE_USER = 'u202420081000091'
REMOTE_PASS = 'h1he2li3'
REMOTE_BASE = '/home/u202420081000091/v6_training'
LOCAL_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONDA_PYTHON = '/home/u202420081000091/miniconda3/envs/ner_four/bin/python'


def create_ssh() -> SSHClient:
    c = SSHClient()
    c.set_missing_host_key_policy(AutoAddPolicy())
    c.connect(REMOTE_HOST, port=REMOTE_PORT, username=REMOTE_USER,
              password=REMOTE_PASS, look_for_keys=False, allow_agent=False, timeout=60)
    return c


def run(ssh, cmd, desc=''):
    if desc:
        print(f"  [{desc}]", flush=True)
    stdin, stdout, stderr = ssh.exec_command(cmd)
    out = stdout.read().decode('utf-8', errors='replace')
    err = stderr.read().decode('utf-8', errors='replace')
    code = stdout.channel.recv_exit_status()
    if code != 0 and err:
        print(f"  ERR: {err[:200]}")
    return out, err, code


def sftp_put_dir(sftp, local_dir, remote_dir):
    """Recursively upload a directory."""
    for item in os.listdir(local_dir):
        local_path = os.path.join(local_dir, item)
        remote_path = os.path.join(remote_dir, item).replace('\\', '/')
        if os.path.isfile(local_path):
            size_mb = os.path.getsize(local_path) / 1024**2
            print(f"    {item} ({size_mb:.1f} MB)...", end=' ', flush=True)
            sftp.put(local_path, remote_path)
            print("OK")
        elif os.path.isdir(local_path):
            try:
                sftp.mkdir(remote_path)
            except:
                pass
            sftp_put_dir(sftp, local_path, remote_path)


def main():
    ssh = create_ssh()
    print("Connected to login node.\n")

    # ── 1. Create directories ──
    print("=== Creating directories ===")
    run(ssh, f'mkdir -p {REMOTE_BASE}/v6_model/models '
             f'{REMOTE_BASE}/exported_data/jingju_timbre '
             f'{REMOTE_BASE}/exported_data/jingju_image '
             f'{REMOTE_BASE}/exported_data/jingju_image_b32 '
             f'{REMOTE_BASE}/graph_export')

    # ── 2. Install dependencies ──
    print("\n=== Installing dependencies ===")
    run(ssh, f'{CONDA_PYTHON} -m pip install sentence-transformers --quiet 2>&1 | tail -3',
        'sentence-transformers')
    run(ssh, f'{CONDA_PYTHON} -m pip install pyarrow --quiet 2>&1 | tail -3',
        'pyarrow')

    # Verify
    out, _, _ = run(ssh, f'{CONDA_PYTHON} -c "import torch; print(\"torch:\", torch.__version__, \"CUDA:\", torch.cuda.is_available()); from sentence_transformers import SentenceTransformer; print(\"BGE-M3 OK\")"')
    print(f"  Verify: {out.strip()}")

    # ── 3. Transfer files via SFTP ──
    print("\n=== Transferring files ===")
    sftp = ssh.open_sftp()

    # Python code
    print("  [v6_model code]")
    local_code = os.path.join(LOCAL_BASE, 'v6_model')
    sftp_put_dir(sftp, local_code, os.path.join(REMOTE_BASE, 'v6_model').replace('\\', '/'))

    # Graph data
    print("  [graph data]")
    local_graph = os.path.join(LOCAL_BASE, 'graph_export', 'graph_data.pt')
    remote_graph = os.path.join(REMOTE_BASE, 'graph_export', 'graph_data.pt').replace('\\', '/')
    size_mb = os.path.getsize(local_graph) / 1024**2
    print(f"    graph_data.pt ({size_mb:.1f} MB)...", end=' ', flush=True)
    sftp.put(local_graph, remote_graph)
    print("OK")

    # Milvus vectors
    for coll in ['jingju_timbre', 'jingju_image', 'jingju_image_b32']:
        local_dir = os.path.join(LOCAL_BASE, 'exported_data', coll)
        remote_dir = os.path.join(REMOTE_BASE, 'exported_data', coll).replace('\\', '/')
        print(f"  [{coll}]")
        sftp_put_dir(sftp, local_dir, remote_dir)

    sftp.close()
    print("  Transfer complete!")

    # ── 4. Create SLURM batch script ──
    print("\n=== Creating SLURM script ===")

    slurm_script = f'''#!/bin/bash
#SBATCH --job-name=v6_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --output={REMOTE_BASE}/v6_train_%j.out
#SBATCH --error={REMOTE_BASE}/v6_train_%j.err

export PATH="/home/u202420081000091/miniconda3/envs/ner_four/bin:$PATH"

cd {REMOTE_BASE}

python -c "
import sys, os, torch
sys.path.insert(0, '.')
os.chdir('{REMOTE_BASE}')

from v6_model.config import V6Config
config = V6Config()
config.data_dir = '{REMOTE_BASE}'
config.device = 'cuda'
config.neo4j_uri = ''
config.max_epochs = 300
config.batch_size = 256

print(f'CUDA: {{torch.cuda.is_available()}}')
print(f'GPU: {{torch.cuda.get_device_name(0)}}')
print(f'Memory: {{torch.cuda.get_device_properties(0).total_mem/1e9:.1f}} GB')

from v6_model.train import run_training
run_training(config)
"
'''

    slurm_path = os.path.join(REMOTE_BASE, 'run_v6_train.sh').replace('\\', '/')
    sftp = ssh.open_sftp()
    with sftp.file(slurm_path, 'w') as f:
        f.write(slurm_script)
    sftp.close()

    run(ssh, f'chmod +x {slurm_path}')

    # ── 5. Submit job ──
    print("\n=== Submitting SLURM job ===")
    out, err, code = run(ssh, f'cd {REMOTE_BASE} && sbatch run_v6_train.sh')
    print(f"  {out.strip()}")

    if code == 0:
        job_id = out.strip().split()[-1]
        print(f"\n  Job submitted! Monitor with:")
        print(f"    ssh -p {REMOTE_PORT} {REMOTE_USER}@{REMOTE_HOST}")
        print(f"    squeue -j {job_id}")
        print(f"    tail -f {REMOTE_BASE}/v6_train_{job_id}.out")
    else:
        print(f"  Submit failed: {err}")

        # Fallback: run directly on gpu-l40-1 if user has interactive allocation
        print("\n  Trying interactive run on gpu-l40-1...")
        run_script = f'''cd {REMOTE_BASE}
{CONDA_PYTHON} -c "
import sys, os, torch
sys.path.insert(0, '.')
os.chdir('{REMOTE_BASE}')

from v6_model.config import V6Config
config = V6Config()
config.data_dir = '{REMOTE_BASE}'
config.device = 'cuda'
config.neo4j_uri = ''
config.max_epochs = 300
config.batch_size = 256

print(f'CUDA: {{torch.cuda.is_available()}}')
if torch.cuda.is_available():
    print(f'GPU: {{torch.cuda.get_device_name(0)}}')

from v6_model.train import run_training
run_training(config)
" 2>&1 | tee {REMOTE_BASE}/train_output.log
'''
        run(ssh, f"echo '{run_script}' > {REMOTE_BASE}/run_interactive.sh")
        print(f"  Run interactively on GPU node:")
        print(f"    ssh {REMOTE_USER}@{REMOTE_HOST} -p {REMOTE_PORT}")
        print(f"    cd {REMOTE_BASE} && bash run_interactive.sh")

    ssh.close()
    print("\nDone.")


if __name__ == '__main__':
    main()
