"""Upload and run edge count query on remote GPU."""
import paramiko
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('172.18.101.241', port=20058, username='u202420081000091', password='h1he2li3',
            look_for_keys=False, allow_agent=False, timeout=15)

sftp = ssh.open_sftp()
local = 'd:/pythonProject/binding_representation/v6_model/query_edges.py'
remote = '/home/u202420081000091/v6_training/query_edges.py'
sftp.put(local, remote)
sftp.close()
print('Uploaded')

stdin, stdout, stderr = ssh.exec_command(
    'ssh -o StrictHostKeyChecking=no -o ConnectTimeout=5 gpu-l40-1 '
    + '"/home/u202420081000091/miniconda3/envs/ner_four/bin/python '
    + '/home/u202420081000091/v6_training/query_edges.py"',
    timeout=60)
out = stdout.read().decode()
err = stderr.read().decode()
print(out)
if err:
    print('ERR:', err[:500])

ssh.close()
