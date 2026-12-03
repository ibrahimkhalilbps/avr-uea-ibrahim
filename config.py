"""Experiment settings. All paths are relative to this project, not Spyder's CWD."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data' / 'recordings'
SPLIT_DIR = ROOT / 'data' / 'prepared'
RESULTS_DIR = ROOT / 'results'
MODELS_DIR = ROOT / 'models'
FIGURES_DIR = ROOT / 'figures'
SAMPLE_RATE = 16000
MOUTH_SIZE = 32
TEMPORAL_BINS = 12
MAX_VIDEO_FRAMES = 1800
RANDOM_SEED = 42
LANDMARK_MODEL = ROOT / "assets" / "face_landmarker.task"
MOUTH_PADDING = 0.18
NOISE_LEVELS_DB = [20, 10, 0, -5]
NOISE_TYPES = ['white', 'pink', 'hum']
LAMBDA_OPTIONS = [i/10 for i in range(1,10)]
VISUAL_VARIANTS = ['dct10', 'dct21', 'dct36']
for d in (RESULTS_DIR, MODELS_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)
