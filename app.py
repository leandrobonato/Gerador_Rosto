"""Dashboard Streamlit — Gerador de Rostos Sintéticos (DCGAN).

Rodar com: python -m streamlit run app.py
"""
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
import torchvision.utils as vutils

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config as cfg
from model import Generator

st.set_page_config(page_title="Gerador de Rostos Sintéticos", page_icon="🧑‍🎨", layout="wide")


@st.cache_resource
def load_generator(checkpoint_path: str):
    device = cfg.DEVICE
    netG = Generator(cfg.LATENT_DIM, cfg.GEN_FEATURE_MAPS, cfg.IMAGE_CHANNELS).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    netG.load_state_dict(state)
    netG.eval()
    return netG


def tensor_grid_to_pil(imgs: torch.Tensor, nrow: int):
    grid = vutils.make_grid(imgs, nrow=nrow, normalize=True, value_range=(-1, 1))
    ndarr = grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).byte().numpy()
    from PIL import Image
    return Image.fromarray(ndarr)


st.title("🧑‍🎨 Gerador de Rostos Sintéticos (DCGAN)")
st.caption("Geração de rostos humanos realistas e inéditos para personagens de NPCs — "
           "sem custo de modelagem 3D manual e sem uso de rostos reais.")

tab_gerar, tab_treino, tab_sobre = st.tabs(["🎲 Gerar rostos", "📈 Evolução do treino", "ℹ️ Sobre o modelo"])

available_checkpoints = sorted(cfg.MODELS_DIR.glob("generator_*.pt"), key=lambda p: p.stat().st_mtime)

with tab_gerar:
    if not available_checkpoints:
        st.warning("Nenhum checkpoint encontrado em `models/`. Rode `python src/train.py` primeiro.")
    else:
        col_ctrl, col_out = st.columns([1, 3])
        with col_ctrl:
            ckpt_names = [p.name for p in available_checkpoints]
            ckpt_choice = st.selectbox("Checkpoint do gerador", ckpt_names, index=len(ckpt_names) - 1)
            n_faces = st.slider("Quantidade de rostos", 4, 64, 16, step=4)
            seed = st.number_input("Seed (0 = aleatório a cada clique)", min_value=0, value=0, step=1)
            gerar = st.button("Gerar rostos", type="primary", use_container_width=True)

        with col_out:
            if gerar or "last_imgs" not in st.session_state:
                netG = load_generator(str(cfg.MODELS_DIR / ckpt_choice))
                if seed:
                    torch.manual_seed(int(seed))
                t0 = time.time()
                with torch.no_grad():
                    noise = torch.randn(n_faces, cfg.LATENT_DIM, device=cfg.DEVICE)
                    imgs = netG(noise).cpu()
                elapsed = time.time() - t0
                st.session_state["last_imgs"] = imgs
                st.session_state["last_elapsed"] = elapsed
                st.session_state["last_n"] = n_faces

            imgs = st.session_state["last_imgs"]
            elapsed = st.session_state["last_elapsed"]
            n = st.session_state["last_n"]
            nrow = max(1, int(n ** 0.5))
            st.image(tensor_grid_to_pil(imgs, nrow), use_container_width=True)
            st.success(f"{n} rostos gerados em {elapsed*1000:.0f} ms "
                       f"({n/max(elapsed, 1e-6):.0f} rostos/segundo nesta CPU)")

with tab_treino:
    if cfg.METRICS_PATH.exists():
        df = pd.read_csv(cfg.METRICS_PATH)
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Perda do Gerador x Discriminador")
            st.line_chart(df.set_index("epoch")[["loss_D", "loss_G"]])
        with col2:
            st.subheader("Confiança do Discriminador")
            st.line_chart(df.set_index("epoch")[["D_x", "D_G_z1", "D_G_z2"]])
        st.dataframe(df, use_container_width=True)
    else:
        st.info("Ainda não há métricas de treino (reports/metrics.csv).")

    st.subheader("Amostras por época (ruído fixo)")
    epoch_imgs = sorted(cfg.EPOCH_SAMPLES_DIR.glob("epoch_*.png"))
    if epoch_imgs:
        chosen = st.select_slider("Época", options=[p.stem.split("_")[1] for p in epoch_imgs],
                                   value=epoch_imgs[-1].stem.split("_")[1])
        st.image(str(cfg.EPOCH_SAMPLES_DIR / f"epoch_{chosen}.png"), use_container_width=False)
    else:
        st.info("Ainda não há amostras de época geradas.")

    fid_path = cfg.REPORTS_DIR / "fid_score.txt"
    if fid_path.exists():
        st.subheader("FID (Fréchet Inception Distance)")
        st.code(fid_path.read_text(encoding="utf-8"))

with tab_sobre:
    st.markdown("""
### Arquitetura — DCGAN

**Gerador:** ruído `z ∈ R^100` → Dense(4×4×1024) → 4 blocos `ConvTranspose2D + BatchNorm + ReLU`
(4×4 → 8×8 → 16×16 → 32×32 → 64×64) → `Tanh`.

**Discriminador:** imagem 64×64×3 → 4 blocos `Conv2D + BatchNorm + LeakyReLU`
(64×64 → 32×32 → 16×16 → 8×8 → 4×4) → Dense(1, Sigmoid).

**Treinamento:** adversarial (Generator vs. Discriminator), otimizador Adam
(lr=2e-4, β1=0.5), *label smoothing* de um lado (rótulo real=0.9), *learning
rate schedule* (`StepLR`).

**Avaliação:** FID (Fréchet Inception Distance) via InceptionV3 + inspeção visual.

Veja `docs/DOCUMENTACAO_TECNICA.md` para detalhes de escala, dataset e limitações do ambiente de treino.
""")
