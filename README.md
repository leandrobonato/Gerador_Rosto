# 🧑‍🎨 Gerador de Rostos Sintéticos (DCGAN)

Geração de rostos humanos **fotorrealistas e 100% inéditos** — sem uso de rostos
reais, sem custo de modelagem 3D — para produção de personagens (NPCs) em jogos
e demais aplicações que precisem de grandes volumes de faces únicas.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)
![Status](https://img.shields.io/badge/status-treinado-success)

---

## 💼 O problema de negócio

Estúdios de jogos gastam tempo e orçamento de arte 3D para criar rostos únicos
para NPCs (personagens não-jogáveis). Modelar cada rosto manualmente custa
caro, escala mal e ainda corre o risco de repetição visual entre personagens.

**Solução:** uma rede adversarial generativa (GAN) treinada sobre um grande
banco de rostos reais aprende a distribuição visual de "rosto humano" e passa
a gerar, sob demanda, rostos novos que nunca existiram — em milissegundos e a
custo marginal de energia/computação.

| | Modelagem 3D manual | Gerador de Rostos (DCGAN) |
|---|---|---|
| Custo por rosto | ~R$ 500 (designer) | ~R$ 0 (custo marginal de GPU) |
| Velocidade | horas/dias por rosto | **milhares de rostos por segundo** (em GPU) |
| Variedade | limitada pela equipe de arte | **infinita, nunca repete** |
| Direitos de imagem | precisa de modelo/ator | rostos sintéticos, ninguém real |

---

## 🎯 O que o modelo faz

Recebe um vetor de ruído aleatório (100 números) e devolve uma imagem 64×64
colorida de um rosto humano plausível. Cada vetor de ruído diferente produz
um rosto diferente — a mesma arquitetura, sem re-treinar nada, gera variação
infinita.

## 🖼️ Resultados

<!-- RESULTADOS_PLACEHOLDER -->

## 🏗️ Arquitetura — DCGAN (Deep Convolutional GAN)

```
GERADOR                                DISCRIMINADOR
Ruído z (100,)                         Imagem 64×64×3
   ↓ Dense(4×4×1024) + BN + ReLU          ↓ Conv 4×4 s2 (64f)  + LeakyReLU
   ↓ ConvT 4×4→8×8   (512f) + BN + ReLU   ↓ Conv 4×4 s2 (128f) + BN + LeakyReLU
   ↓ ConvT 8×8→16×16 (256f) + BN + ReLU   ↓ Conv 4×4 s2 (256f) + BN + LeakyReLU
   ↓ ConvT 16×16→32×32(128f) + BN + ReLU  ↓ Conv 4×4 s2 (512f) + BN + LeakyReLU
   ↓ ConvT 32×32→64×64 (3f)  + Tanh       ↓ Flatten → Dense(1) + Sigmoid
Imagem 64×64×3 (rosto sintético)       Real (1) ou Falso (0)
```

As duas redes competem: o Gerador tenta enganar o Discriminador produzindo
rostos cada vez mais realistas, o Discriminador tenta ficar cada vez melhor em
distinguir rosto real de sintético. No equilíbrio, o Gerador aprende a
distribuição visual de "rosto humano real".

**Técnicas de estabilização aplicadas:**
- Batch Normalization em todas as camadas intermediárias (gerador e discriminador)
- Inicialização de pesos `Normal(0, 0.02)` (paper original do DCGAN)
- *One-sided label smoothing* (rótulo "real" = 0.9 em vez de 1.0)
- *Learning rate schedule* (`StepLR`, decaimento gradual)
- Otimizador Adam (`lr=2e-4`, `β1=0.5`, `β2=0.999`)

## 📊 Dados

- **Fonte:** [CelebA Dataset](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
  (CelebFaces Attributes), espelho oficial em parquet no Hugging Face Hub
  (`flwrlabs/celeba`) — 202.599 imagens de rostos de celebridades, 40 atributos
  binários por imagem.
- **Formato original:** 178×218 pixels, coloridas.
- Dados baixados e versionados dentro da própria pasta do projeto, em
  `data/raw/img_align_celeba/` (ver [docs/DOCUMENTACAO_TECNICA.md](docs/DOCUMENTACAO_TECNICA.md)
  para detalhes de escala usada neste ambiente).

## 🚀 Como usar

```bash
# 1. Instalar dependências
pip install torch torchvision datasets pillow scipy streamlit pandas

# 2. Baixar os dados (subconjunto real do CelebA, salvo em data/raw/)
python src/download_data.py

# 3. Treinar o DCGAN
python src/train.py --epochs 20 --batch-size 64

# 4. Gerar rostos com o modelo treinado
python src/generate.py --n 64 --checkpoint models/generator_final.pt

# 5. Dashboard interativo
python -m streamlit run app.py
```

## 📁 Estrutura do projeto

```
Gerador_Rosto/
├── app.py                          # Dashboard Streamlit (gerar rostos, ver curvas de treino)
├── src/
│   ├── config.py                   # Hiperparâmetros e caminhos centrais
│   ├── download_data.py            # Baixa subconjunto real do CelebA → data/raw/
│   ├── dataset.py                  # Dataset PyTorch (crop, resize, normalização)
│   ├── model.py                    # Generator e Discriminator (DCGAN)
│   ├── train.py                    # Loop de treino adversarial
│   ├── generate.py                 # Geração de rostos a partir de checkpoint
│   └── fid.py                      # Cálculo do FID (Fréchet Inception Distance)
├── data/raw/img_align_celeba/      # Imagens reais baixadas do CelebA
├── models/                         # Checkpoints do gerador/discriminador
├── reports/
│   ├── metrics.csv                 # Loss por época (G e D)
│   ├── samples_by_epoch/           # Evolução visual do gerador, época a época
│   └── fid_score.txt               # FID calculado sobre o modelo final
├── docs/DOCUMENTACAO_TECNICA.md    # Documentação técnica detalhada
└── .claude/launch.json             # Configuração do dashboard Streamlit
```

## ⚠️ Escala deste treino

Este repositório está pronto para o dataset completo (202.599 imagens) e para
a arquitetura na escala original da especificação (base de 64 filtros,
512/256/128/64 no gerador) em GPU. Neste ambiente de desenvolvimento
(CPU-only, sem GPU disponível), o treino de demonstração roda em escala
reduzida — dataset e capacidade do modelo menores, número de épocas ajustado
— para produzir um resultado real e verificável em minutos em vez de horas.
Detalhes completos de como escalar para o cenário de produção (GPU, dataset
inteiro, ~4h de treino) estão em [docs/DOCUMENTACAO_TECNICA.md](docs/DOCUMENTACAO_TECNICA.md).

## 🛠️ Stack técnica

`Python` · `PyTorch` · `torchvision` · `Hugging Face Datasets` (fonte do CelebA)
· `Streamlit` (dashboard) · `SciPy` (FID)

---

*Projeto desenvolvido como parte de um portfólio de Deep Learning aplicado.*
