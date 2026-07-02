"""Standalone training script for remote GPU execution."""
import sys, os, torch
sys.path.insert(0, '.')
os.chdir(os.path.dirname(os.path.abspath(__file__)))

print('=' * 60)
print('V6 Training - Remote GPU')
print(f'HF_HOME={os.environ.get("HF_HOME", "default")}')
print('=' * 60)

from v6_model.config import V6Config
config = V6Config()
config.data_dir = os.path.dirname(os.path.abspath(__file__))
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
