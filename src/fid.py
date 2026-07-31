"""Cálculo do FID (Fréchet Inception Distance) entre imagens reais e geradas.

FID = ||mu_r - mu_g||^2 + Tr(C_r + C_g - 2*sqrt(C_r @ C_g))

Usa a InceptionV3 pré-treinada (torchvision) como extrator de features
(camada pool final, 2048-d), seguindo a formulação original de Heusel et al.
(2017). Quanto menor o FID, mais próxima a distribuição gerada está da real.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import linalg
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import Inception_V3_Weights, inception_v3

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg


class _ImageFolderFlat(Dataset):
    """Carrega todas as imagens .jpg/.png de uma pasta, redimensionando para 299x299 (entrada da Inception)."""

    def __init__(self, paths):
        self.paths = paths
        self.transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)


def _build_inception(device):
    weights = Inception_V3_Weights.IMAGENET1K_V1
    model = inception_v3(weights=weights, aux_logits=True)
    model.fc = torch.nn.Identity()  # remove a última camada -> saída de 2048-d (pool)
    model.eval().to(device)
    return model


@torch.no_grad()
def _activations(paths, model, device, batch_size=32):
    ds = _ImageFolderFlat(paths)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    feats = []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch)
        feats.append(out.cpu().numpy())
    return np.concatenate(feats, axis=0)


def _fid_from_stats(mu1, sigma1, mu2, sigma2, eps=1e-6):
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return float(fid)


def compute_fid(real_paths, fake_paths, device=None, max_images=2000):
    device = device or cfg.DEVICE
    real_paths = list(real_paths)[:max_images]
    fake_paths = list(fake_paths)[:max_images]
    print(f"[fid] extraindo features Inception: {len(real_paths)} reais, {len(fake_paths)} geradas")

    model = _build_inception(device)
    act_real = _activations(real_paths, model, device)
    act_fake = _activations(fake_paths, model, device)

    mu_r, sigma_r = act_real.mean(axis=0), np.cov(act_real, rowvar=False)
    mu_g, sigma_g = act_fake.mean(axis=0), np.cov(act_fake, rowvar=False)

    return _fid_from_stats(mu_r, sigma_r, mu_g, sigma_g)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-dir", default=str(cfg.RAW_DIR))
    parser.add_argument("--fake-dir", default=str(cfg.SAMPLES_DIR))
    parser.add_argument("--max-images", type=int, default=1000)
    args = parser.parse_args()

    real_paths = sorted(Path(args.real_dir).glob("*.jpg"))
    fake_paths = sorted(Path(args.fake_dir).glob("*.png"))
    if not fake_paths:
        raise SystemExit(f"Nenhuma imagem gerada em {args.fake_dir}. Rode src/generate.py antes.")

    fid_value = compute_fid(real_paths, fake_paths, max_images=args.max_images)
    print(f"[fid] FID = {fid_value:.2f}")

    with open(cfg.REPORTS_DIR / "fid_score.txt", "w", encoding="utf-8") as f:
        f.write(f"FID = {fid_value:.2f} (n_real={min(len(real_paths), args.max_images)}, "
                f"n_fake={min(len(fake_paths), args.max_images)})\n")
