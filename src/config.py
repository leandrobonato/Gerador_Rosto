"""Configuração central do projeto: caminhos e hiperparâmetros."""
from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw" / "img_align_celeba"
ATTR_PATH = DATA_DIR / "raw" / "list_attr_celeba.csv"
SAMPLES_DIR = DATA_DIR / "samples"

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EPOCH_SAMPLES_DIR = REPORTS_DIR / "samples_by_epoch"
METRICS_PATH = REPORTS_DIR / "metrics.csv"

for d in (RAW_DIR, SAMPLES_DIR, MODELS_DIR, FIGURES_DIR, EPOCH_SAMPLES_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- Dataset (HuggingFace hub, espelho oficial do CelebA) ---
HF_DATASET = "flwrlabs/celeba"
HF_TRAIN_SHARD = "img_align+identity+attr/train-00000-of-00019.parquet"
N_IMAGES_DOWNLOAD = 10_000  # subconjunto real baixado (ambiente CPU, ver docs)

# --- Arquitetura ---
# Espec. original do desafio: base de filtros = 64 (gerador 512/256/128/64,
# discriminador 64/128/256/512), pensada para treino em GPU (~4h, T4).
# Neste ambiente (CPU-only, ver docs/DOCUMENTACAO_TECNICA.md) a base é
# reduzida para 32 (metade da capacidade) para permitir um treino real de
# ponta a ponta em tempo viável, mantendo exatamente a mesma profundidade e
# formato de camadas do diagrama original.
IMAGE_SIZE = 64
IMAGE_CHANNELS = 3
LATENT_DIM = 100
GEN_FEATURE_MAPS = 32   # gerador: fm*8/fm*4/fm*2/canais = 256/128/64/3
DISC_FEATURE_MAPS = 32  # discriminador: fm/fm*2/fm*4/fm*8 = 32/64/128/256

# --- Treinamento ---
BATCH_SIZE = 64
NUM_EPOCHS = 20
LEARNING_RATE = 2e-4
BETA1 = 0.5
BETA2 = 0.999
LABEL_SMOOTHING_REAL = 0.9  # rótulo "real" suavizado (one-sided label smoothing)
LABEL_SMOOTHING_FAKE = 0.0
LR_DECAY_STEP = 8           # StepLR: decai a cada N épocas
LR_DECAY_GAMMA = 0.5

SEED = 42
NUM_WORKERS = 0  # Windows: DataLoader com workers>0 exige guard __main__; mantido em 0 por simplicidade

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
