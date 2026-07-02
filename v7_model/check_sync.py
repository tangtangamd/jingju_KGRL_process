"""Check sync integrity between local and remote V7 code."""
import paramiko
import hashlib
import os

HOST = '172.18.101.241'
PORT = 20058
USER = 'u202420081000091'
PASS = 'h1he2li3'
GPU = 'gpu-l40-1'
NFS = '/home/u202420081000091/v7_training'
LOCAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(HOST, port=PORT, username=USER, password=PASS,
            look_for_keys=False, allow_agent=False, timeout=30)

files = [
    'v6_model/losses.py',
    'v7_model/config.py',
    'v7_model/train.py',
    'v7_model/models/v7_model.py',
    'v7_model/cross_modal_eval.py',
    'v7_model/data_loader.py',
    'v7_model/losses.py',
    'v7_model/decoder.py',
    'v7_model/run_train.py',
]

all_ok = True
for rel in files:
    local_path = os.path.join(LOCAL, rel)
    remote_path = os.path.join(NFS, rel).replace('\\', '/')
    local_md5 = hashlib.md5(open(local_path, 'rb').read()).hexdigest()

    stdin, stdout, stderr = ssh.exec_command(
        f'ssh {GPU} "md5sum {remote_path}"', timeout=15)
    remote_out = stdout.read().decode().strip()
    remote_md5 = remote_out.split()[0] if remote_out else 'MISSING'

    status = 'OK' if local_md5 == remote_md5 else 'DIFF'
    if status != 'OK':
        all_ok = False
    print(f'  {status:<6} {rel}')

ssh.close()
print('All synced' if all_ok else 'SYNC NEEDED — re-run sync_v7r4.py')
