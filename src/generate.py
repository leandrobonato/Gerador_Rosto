"""Gera rostos sintéticos a partir do gerador treinado.

Uso:
    python src/generate.py --n 64 --checkpoint models/generator_final.pt --out data/samples
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import torchvision.utils as vutils

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from model import Generator


def load_generator(checkpoint: Path, device) -> Generator:
    netG = Generator(cfg.LATENT_DIM, cfg.GEN_FEATURE_MAPS, cfg.IMAGE_CHANNELS).to(device)
    state = torch.load(checkpoint, map_location=device)
    netG.load_state_dict(state)
    netG.eval()
    return netG


@torch.no_grad()
def generate(n: int, checkpoint: Path, out_dir: Path, grid_path: Path | None = None, seed: int | None = None):
    device = cfg.DEVICE
    netG = load_generator(checkpoint, device)

    if seed is not None:
        torch.manual_seed(seed)
    noise = torch.randn(n, cfg.LATENT_DIM, device=device)

    t0 = time.time()
    imgs = netG(noise).cpu()
    elapsed = time.time() - t0

    out_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(out_dir.glob("*.png")))
    for i in range(n):
        vutils.save_image(imgs[i], out_dir / f"rosto_{existing + i:05d}.png", normalize=True, value_range=(-1, 1))

    if grid_path:
        nrow = max(1, int(n ** 0.5))
        vutils.save_image(imgs, grid_path, nrow=nrow, normalize=True, value_range=(-1, 1))

    print(f"[generate] {n} rostos gerados em {elapsed:.3f}s ({n/elapsed:.1f} rostos/s) -> {out_dir}")
    return imgs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--checkpoint", default=str(cfg.MODELS_DIR / "generator_final.pt"))
    parser.add_argument("--out", default=str(cfg.SAMPLES_DIR))
    parser.add_argument("--grid", default=None, help="caminho opcional para salvar um grid único")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    generate(args.n, Path(args.checkpoint), Path(args.out),
              Path(args.grid) if args.grid else None, args.seed)
