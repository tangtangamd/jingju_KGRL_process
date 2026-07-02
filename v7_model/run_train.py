"""Standalone V7 training script for remote GPU execution."""
import sys, os, torch
# Auto-detect base path from this script's location — works for both
# NFS (/home/.../v6_training) and GPU-local (/tmp/v7_work) layouts.
_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _parent)
os.chdir('/tmp/v7_work')

print('=' * 60)
print('V7 Training - Remote GPU (/tmp/v7_work)')
print('=' * 60)

from v7_model.config import V7Config
config = V7Config()
config.data_dir = '/tmp/v7_work'
config.device = 'cuda'
config.neo4j_uri = ''
config.max_epochs = 300
config.batch_size = 256
config.text_cache_path = '/tmp/v7_feature_cache.pt'

print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')

print(f'V7 Config: ComplEx-only, rdf_type={config.use_rdf_type_edges}, '
      f'inv_share={config.use_inverse_param_sharing}')
print(f'  patience={config.patience}, warmup={config.warmup_epochs}, '
      f'attn_lambda={config.lambda_attn}')

from v7_model.train import run_training
print('Starting V7 training...')
run_training(config)
print('Training complete.')
