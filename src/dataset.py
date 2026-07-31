"""Dataset PyTorch para as imagens do CelebA já baixadas em data/raw/."""
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class CelebADataset(Dataset):
    def __init__(self, root: Path, image_size: int = 64):
        self.paths = sorted(Path(root).glob("*.jpg"))
        if not self.paths:
            raise FileNotFoundError(
                f"Nenhuma imagem encontrada em {root}. Rode `python src/download_data.py` antes de treinar."
            )
        self.transform = transforms.Compose([
            transforms.CenterCrop(178),   # remove faixas de fundo, foco no rosto
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),  # normaliza para [-1, 1], compatível com Tanh
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)
