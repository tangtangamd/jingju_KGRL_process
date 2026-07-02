"""Sync V7R4 changes to remote server (no training launch)."""
import paramiko
import os

HOST = '172.18.101.241'
PORT = 20058
USER = 'u202420081000091'
PASS = 'h1he2li3'
GPU = 'gpu-l40-1'
NFS_BASE = '/home/u202420081000091/v7_training'
LOCAL_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(HOST, port=PORT, username=USER, password=PASS,
            look_for_keys=False, allow_agent=False, timeout=30)
print('Connected')

sftp = ssh.open_sftp()
files_to_sync = [
    'v6_model/losses.py',
    'v7_model/config.py',
    'v7_model/train.py',
]
for rel_path in files_to_sync:
    local = os.path.join(LOCAL_BASE, rel_path)
    remote = os.path.join(NFS_BASE, rel_path).replace('\\', '/')
    sftp.put(local, remote)
    print(f'  Synced: {rel_path}')
sftp.close()

# Verify on GPU
stdin, stdout, stderr = ssh.exec_command(
    f'ssh -o StrictHostKeyChecking=no {GPU} '
    f'"cd /tmp/v7_work && python -c \'from v7_model.config import V7Config; '
    f'c=V7Config(); print(f\"ratio={c.type_constrained_neg_ratio} '
    f'tau={c.tau_kg} warmup={c.lr_warmup_epochs}\")\'"',
    timeout=30
)
out = stdout.read().decode(errors='replace')
err = stderr.read().decode(errors='replace')
print(f'Verify: {out}')
if err:
    print(f'ERR: {err[:300]}')

ssh.close()
print('Done - synced, training NOT started.')
