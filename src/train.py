"""Treinamento adversarial do DCGAN (Generator vs Discriminator).

Uso:
    python src/train.py [--epochs 30] [--batch-size 128] [--limit-images N]
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.utils as vutils
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from dataset import CelebADataset
from model import Discriminator, Generator, weights_init


def train(epochs: int, batch_size: int, limit_images: int | None = None, resume: bool = False):
    torch.manual_seed(cfg.SEED)
    device = cfg.DEVICE
    print(f"[train] device={device}")

    dataset = CelebADataset(cfg.RAW_DIR, cfg.IMAGE_SIZE)
    if limit_images:
        dataset = Subset(dataset, range(min(limit_images, len(dataset))))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                         num_workers=cfg.NUM_WORKERS, drop_last=True)
    print(f"[train] {len(dataset)} imagens, {len(loader)} batches/época")

    netG = Generator(cfg.LATENT_DIM, cfg.GEN_FEATURE_MAPS, cfg.IMAGE_CHANNELS).to(device)
    netD = Discriminator(cfg.DISC_FEATURE_MAPS, cfg.IMAGE_CHANNELS).to(device)
    netG.apply(weights_init)
    netD.apply(weights_init)

    criterion = nn.BCELoss()
    optG = torch.optim.Adam(netG.parameters(), lr=cfg.LEARNING_RATE, betas=(cfg.BETA1, cfg.BETA2))
    optD = torch.optim.Adam(netD.parameters(), lr=cfg.LEARNING_RATE, betas=(cfg.BETA1, cfg.BETA2))
    schedG = torch.optim.lr_scheduler.StepLR(optG, step_size=cfg.LR_DECAY_STEP, gamma=cfg.LR_DECAY_GAMMA)
    schedD = torch.optim.lr_scheduler.StepLR(optD, step_size=cfg.LR_DECAY_STEP, gamma=cfg.LR_DECAY_GAMMA)

    fixed_noise = torch.randn(64, cfg.LATENT_DIM, device=device)

    start_epoch = 1
    ckpt_path = cfg.MODELS_DIR / "checkpoint_last.pt"
    if resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        netG.load_state_dict(ckpt["netG"])
        netD.load_state_dict(ckpt["netD"])
        optG.load_state_dict(ckpt["optG"])
        optD.load_state_dict(ckpt["optD"])
        start_epoch = ckpt["epoch"] + 1
        print(f"[train] retomando do checkpoint, época {start_epoch}")

    metrics_rows = []
    write_header = not cfg.METRICS_PATH.exists()
    metrics_file = open(cfg.METRICS_PATH, "a", newline="", encoding="utf-8")
    metrics_writer = csv.writer(metrics_file)
    if write_header:
        metrics_writer.writerow(["epoch", "loss_D", "loss_G", "D_x", "D_G_z1", "D_G_z2", "lr", "epoch_time_s"])

    t_train_start = time.time()
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        loss_d_epoch = loss_g_epoch = dx_epoch = dgz1_epoch = dgz2_epoch = 0.0

        for real in loader:
            real = real.to(device)
            b = real.size(0)
            real_labels = torch.full((b, 1), cfg.LABEL_SMOOTHING_REAL, device=device)
            fake_labels = torch.full((b, 1), cfg.LABEL_SMOOTHING_FAKE, device=device)

            # --- Discriminador: max log(D(x)) + log(1 - D(G(z))) ---
            netD.zero_grad()
            out_real = netD(real)
            loss_d_real = criterion(out_real, real_labels)
            d_x = out_real.mean().item()

            noise = torch.randn(b, cfg.LATENT_DIM, device=device)
            fake = netG(noise)
            out_fake = netD(fake.detach())
            loss_d_fake = criterion(out_fake, fake_labels)
            d_g_z1 = out_fake.mean().item()

            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            optD.step()

            # --- Gerador: max log(D(G(z))) ---
            netG.zero_grad()
            out_fake2 = netD(fake)
            loss_g = criterion(out_fake2, torch.ones_like(out_fake2))  # sem label smoothing no termo do G
            loss_g.backward()
            optG.step()
            d_g_z2 = out_fake2.mean().item()

            loss_d_epoch += loss_d.item()
            loss_g_epoch += loss_g.item()
            dx_epoch += d_x
            dgz1_epoch += d_g_z1
            dgz2_epoch += d_g_z2

        n_batches = len(loader)
        schedG.step()
        schedD.step()
        epoch_time = time.time() - t0

        row = [epoch, loss_d_epoch / n_batches, loss_g_epoch / n_batches,
               dx_epoch / n_batches, dgz1_epoch / n_batches, dgz2_epoch / n_batches,
               optG.param_groups[0]["lr"], epoch_time]
        metrics_writer.writerow(row)
        metrics_file.flush()

        print(f"[epoch {epoch:03d}/{epochs}] loss_D={row[1]:.4f} loss_G={row[2]:.4f} "
              f"D(x)={row[3]:.3f} D(G(z))={row[4]:.3f}/{row[5]:.3f} lr={row[6]:.1e} "
              f"({epoch_time:.1f}s, total {(time.time()-t_train_start)/60:.1f}min)")

        with torch.no_grad():
            netG.eval()
            samples = netG(fixed_noise).cpu()
            netG.train()
        vutils.save_image(samples, cfg.EPOCH_SAMPLES_DIR / f"epoch_{epoch:03d}.png",
                           nrow=8, normalize=True, value_range=(-1, 1))

        torch.save({
            "epoch": epoch, "netG": netG.state_dict(), "netD": netD.state_dict(),
            "optG": optG.state_dict(), "optD": optD.state_dict(),
        }, ckpt_path)

        if epoch % 5 == 0 or epoch == epochs:
            torch.save(netG.state_dict(), cfg.MODELS_DIR / f"generator_epoch_{epoch:03d}.pt")

    torch.save(netG.state_dict(), cfg.MODELS_DIR / "generator_final.pt")
    torch.save(netD.state_dict(), cfg.MODELS_DIR / "discriminator_final.pt")
    metrics_file.close()
    total_min = (time.time() - t_train_start) / 60
    print(f"[train] concluído em {total_min:.1f} min. Modelos salvos em {cfg.MODELS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=cfg.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE)
    parser.add_argument("--limit-images", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(args.epochs, args.batch_size, args.limit_images, args.resume)
