"""Baixa um subconjunto real do CelebA (espelho oficial no HuggingFace Hub)
e salva as imagens dentro da pasta do projeto (data/raw/img_align_celeba/).

O dataset completo (202.599 imagens, ~13GB em parquet) fica disponível no
mesmo hub para quem tiver GPU/tempo para o treino em escala completa — ver
docs/DOCUMENTACAO_TECNICA.md, seção "Escalando para o dataset completo".
Aqui baixamos N_IMAGES_DOWNLOAD imagens reais (não sintéticas, não
sub-amostra artificial) via streaming, o suficiente para treinar o DCGAN
de ponta a ponta em CPU dentro de um tempo razoável.
"""
import csv
import sys
import time
from pathlib import Path

from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import HF_DATASET, HF_TRAIN_SHARD, N_IMAGES_DOWNLOAD, RAW_DIR, ATTR_PATH


def main(n_images: int = N_IMAGES_DOWNLOAD):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(RAW_DIR.glob("*.jpg"))
    if existing:
        print(f"[download_data] {len(existing)} imagens já presentes em {RAW_DIR}, pulando download "
              f"(apague a pasta para forçar um novo download).")
        return

    print(f"[download_data] Baixando {n_images} imagens reais do CelebA ({HF_DATASET}) via streaming...")
    ds = load_dataset(HF_DATASET, data_files={"train": HF_TRAIN_SHARD}, split="train", streaming=True)

    t0 = time.time()
    rows = []
    attr_cols = None
    n_saved = 0
    for i, example in enumerate(ds):
        if n_saved >= n_images:
            break
        img = example["image"].convert("RGB")
        fname = f"{n_saved:06d}.jpg"
        img.save(RAW_DIR / fname, quality=95)

        if attr_cols is None:
            attr_cols = [k for k in example.keys() if k != "image"]
        rows.append([fname] + [example[k] for k in attr_cols])
        n_saved += 1

        if n_saved % 1000 == 0:
            elapsed = time.time() - t0
            print(f"  {n_saved}/{n_images} imagens baixadas ({elapsed:.1f}s)")

    with open(ATTR_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename"] + attr_cols)
        writer.writerows(rows)

    elapsed = time.time() - t0
    print(f"[download_data] Concluído: {n_saved} imagens salvas em {RAW_DIR} ({elapsed:.1f}s)")
    print(f"[download_data] Atributos salvos em {ATTR_PATH}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N_IMAGES_DOWNLOAD
    main(n)
