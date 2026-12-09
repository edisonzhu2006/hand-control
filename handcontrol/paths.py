from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
MODEL_DIR = DATA_DIR / 'models'
ARM_CONFIG = DATA_DIR / 'arm_configs' / '3dof_arm.json'
