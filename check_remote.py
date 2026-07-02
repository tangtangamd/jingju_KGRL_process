"""Quick remote status check."""
import paramiko
from paramiko import SSHClient, AutoAddPolicy

c = SSHClient()
c.set_missing_host_key_policy(AutoAddPolicy())
c.connect('172.18.101.241', port=20058, username='u202420081000091',
          password='h1he2li3', look_for_keys=False, allow_agent=False, timeout=20)

# Disk check
stdin, stdout, stderr = c.exec_command('df -h /home/u202420081000091 /tmp /scratch /hdd 2>/dev/null; echo "==="; du -sh /home/u202420081000091/.cache 2>/dev/null')
print("DISK:")
print(stdout.read().decode())

# HF cache
stdin, stdout, stderr = c.exec_command('ls /home/u202420081000091/.cache/huggingface/hub/ 2>/dev/null | head -20; echo "==="; ls /tmp/*.safetensors /tmp/*.bin 2>/dev/null | head -5')
print("HF CACHE:")
print(stdout.read().decode())

# Check if models exist elsewhere
stdin, stdout, stderr = c.exec_command('find /home/u202420081000091/miniconda3/envs/ner_four/ -name "*.safetensors" -o -name "pytorch_model.bin" 2>/dev/null | head -10')
print("MODEL FILES IN CONDA:")
print(stdout.read().decode())

# Training log
stdin, stdout, stderr = c.exec_command('tail -40 /home/u202420081000091/v6_training/train_output.log 2>/dev/null')
print("TRAINING LOG:")
print(stdout.read().decode())

c.close()
