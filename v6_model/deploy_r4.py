"""Deploy and launch V6 R4 training on remote GPU."""
import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('172.18.101.241', port=20058, username='u202420081000091', password='h1he2li3',
            look_for_keys=False, allow_agent=False, timeout=30)
print('Connected.')

# Step 1: Verify NFS files
stdin, stdout, stderr = ssh.exec_command(
    'grep stage1_epochs /home/u202420081000091/v6_training/v6_model/config.py', timeout=10)
print('NFS config:', stdout.read().decode().strip())

stdin, stdout, stderr = ssh.exec_command(
    'grep ReduceLROnPlateau /home/u202420081000091/v6_training/v6_model/train.py', timeout=10)
print('NFS train:', stdout.read().decode().strip())

# Step 2: Copy fresh code to GPU local /tmp
cmd = 'ssh gpu-l40-1 "mkdir -p /tmp/v6_work && rm -rf /tmp/v6_work/v6_model && '
cmd += 'cp -r /home/u202420081000091/v6_training/v6_model /tmp/v6_work/v6_model && '
cmd += 'ln -sf /home/u202420081000091/v6_training/exported_data /tmp/v6_work/exported_data && '
cmd += 'ln -sf /home/u202420081000091/v6_training/graph_export /tmp/v6_work/graph_export && '
cmd += 'rm -f /tmp/v6_work/v6_best_model.pt /tmp/v6_work/train_output.log && '
cmd += 'pkill -f run_train.py 2>/dev/null; echo READY"'
stdin, stdout, stderr = ssh.exec_command(cmd, timeout=30)
print('Setup:', stdout.read().decode().strip())
err = stderr.read().decode().strip()
if err:
    print('Setup ERR:', err[:200])

# Step 3: Verify GPU copy
stdin, stdout, stderr = ssh.exec_command(
    'ssh gpu-l40-1 "grep stage1_epochs /tmp/v6_work/v6_model/config.py"', timeout=10)
print('GPU config:', stdout.read().decode().strip())

stdin, stdout, stderr = ssh.exec_command(
    'ssh gpu-l40-1 "grep ReduceLROnPlateau /tmp/v6_work/v6_model/train.py"', timeout=10)
print('GPU train:', stdout.read().decode().strip())

# Step 4: Write launcher script on login node
launcher = (
    '#!/bin/bash\n'
    'ssh gpu-l40-1 "cd /tmp/v6_work && '
    '/home/u202420081000091/miniconda3/envs/ner_four/bin/python -u '
    '/home/u202420081000091/v6_training/run_train.py 2>&1 | '
    'tee /tmp/v6_work/train_output.log"\n'
)
stdin, stdout, stderr = ssh.exec_command(
    'cat > /tmp/run_r4.sh << "ENDOFSCRIPT"\n' + launcher + 'ENDOFSCRIPT\n'
    'chmod +x /tmp/run_r4.sh && echo OK', timeout=10)
print('Launcher:', stdout.read().decode().strip())

# Step 5: Start tmux
ssh.exec_command('tmux kill-session -t v6_r4 2>/dev/null; sleep 1', timeout=10)
stdin, stdout, stderr = ssh.exec_command(
    'tmux new-session -d -s v6_r4 /tmp/run_r4.sh', timeout=10)
out = stdout.read().decode().strip()
err = stderr.read().decode().strip()
print('tmux start:', out if out else 'OK', err[:100] if err else '')

time.sleep(3)
stdin, stdout, stderr = ssh.exec_command('tmux list-sessions 2>&1', timeout=10)
print('Sessions:', stdout.read().decode().strip())

# Step 6: Wait for training to start and check
print('\nWaiting 30s for training init...')
time.sleep(30)
stdin, stdout, stderr = ssh.exec_command(
    'ssh gpu-l40-1 "tail -8 /tmp/v6_work/train_output.log 2>/dev/null"', timeout=15)
print('=== LOG ===')
print(stdout.read().decode())

stdin, stdout, stderr = ssh.exec_command(
    'ssh gpu-l40-1 "nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader"', timeout=15)
print('GPU:', stdout.read().decode().strip())

ssh.close()
print('Done.')
