"""Fix training: use /tmp for HF cache and relaunch."""
import paramiko
from paramiko import SSHClient, AutoAddPolicy

c = SSHClient()
c.set_missing_host_key_policy(AutoAddPolicy())
c.connect('172.18.101.241', port=20058, username='u202420081000091',
          password='h1he2li3', look_for_keys=False, allow_agent=False, timeout=20)

# Check BGE-M3 cache status
stdin, stdout, stderr = c.exec_command(
    'ls -la /home/u202420081000091/.cache/huggingface/hub/models--BAAI--bge-m3/ 2>/dev/null; '
    'echo "==="; '
    'du -sh /home/u202420081000091/.cache/huggingface/hub/models--BAAI--bge-m3/ 2>/dev/null'
)
print("BGE-M3 cache:")
print(stdout.read().decode())

# Check /tmp space on gpu-l40-1
stdin, stdout, stderr = c.exec_command(
    'ssh gpu-l40-1 "df -h /tmp"'
)
print("GPU node /tmp:")
print(stdout.read().decode())

# Kill any existing training
stdin, stdout, stderr = c.exec_command(
    'ssh gpu-l40-1 "pkill -f run_training 2>/dev/null; pkill -f v6_train 2>/dev/null; echo done"'
)
print("Killed old processes:", stdout.read().decode())

# Write updated run script that uses /tmp for HF cache
run_script = '''#!/bin/bash
export PYTHONUNBUFFERED=1
export HF_HOME=/tmp/hf_cache_091
export HUGGINGFACE_HUB_CACHE=/tmp/hf_cache_091
mkdir -p /tmp/hf_cache_091

# Copy existing models from home cache to /tmp to avoid re-download
if [ -d /home/u202420081000091/.cache/huggingface/hub/models--BAAI--bge-m3 ]; then
    mkdir -p /tmp/hf_cache_091/hub
    cp -r /home/u202420081000091/.cache/huggingface/hub/models--BAAI--bge-m3 /tmp/hf_cache_091/hub/ 2>/dev/null || true
    echo "Copied BGE-M3 cache to /tmp"
fi

cd /home/u202420081000091/v6_training

/home/u202420081000091/miniconda3/envs/ner_four/bin/python -u << 'PYEOF' 2>&1 | tee -a /home/u202420081000091/v6_training/train_output.log
import sys, os, torch
sys.path.insert(0, '.')
os.chdir('/home/u202420081000091/v6_training')

print('='*60)
print('V6 Training Starting')
print(f'HF_HOME={os.environ.get("HF_HOME", "default")}')
print('='*60)

from v6_model.config import V6Config
config = V6Config()
config.data_dir = '/home/u202420081000091/v6_training'
config.device = 'cuda'
config.neo4j_uri = ''
config.max_epochs = 300
config.batch_size = 256

print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')

from v6_model.train import run_training
print('Starting V6 training...')
run_training(config)
print('Training complete.')
PYEOF
'''

# Write the script
sftp = c.open_sftp()
with sftp.file('/home/u202420081000091/v6_training/run_on_gpu.sh', 'w') as f:
    f.write(run_script)
sftp.close()

stdin, stdout, stderr = c.exec_command('chmod +x /home/u202420081000091/v6_training/run_on_gpu.sh')
print("Script updated.")

# Clear old log and relaunch
stdin, stdout, stderr = c.exec_command(
    'ssh gpu-l40-1 "rm -f /home/u202420081000091/v6_training/train_output.log && '
    'cd /home/u202420081000091/v6_training && '
    'nohup bash run_on_gpu.sh > /dev/null 2>&1 & sleep 3 && '
    'echo LAUNCHED pid=\$(pgrep -f run_training | head -1)"'
)
print("Launch:", stdout.read().decode())

c.close()
