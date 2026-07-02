"""Sync all V7 diagnostic changes to remote server."""
import paramiko, os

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
print('Connected')

sftp = ssh.open_sftp()
files = ['v6_model/config.py', 'v7_model/config.py', 'v7_model/train.py']
for rel in files:
    local = os.path.join(LOCAL, rel)
    remote = os.path.join(NFS, rel).replace('\\', '/')
    sftp.put(local, remote)
    print('  {}'.format(rel))
sftp.close()

# Verify
checks = [
    ('v6 stage1', 'grep stage1_epochs /tmp/v7_work/v6_model/config.py'),
    ('v7 tau', 'grep tau_kg /tmp/v7_work/v7_model/config.py'),
    ('train clip', 'grep clip_grad_norm /tmp/v7_work/v7_model/train.py'),
    ('train val', 'grep "epoch.mod.2" /tmp/v7_work/v7_model/train.py'),
    ('train diag', 'grep "Grad diagnostics" /tmp/v7_work/v7_model/train.py'),
]
for label, cmd in checks:
    stdin, stdout, stderr = ssh.exec_command(
        'ssh {} "{}"'.format(GPU, cmd), timeout=15)
    out = stdout.read().decode().strip()
    print('  {}: {}'.format(label, out[:120] if out else 'EMPTY'))

ssh.close()
print('Done')
