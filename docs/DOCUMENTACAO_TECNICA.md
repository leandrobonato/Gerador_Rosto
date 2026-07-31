# Documentação Técnica — Gerador de Rostos Sintéticos (DCGAN)

## 1. Objetivo

Treinar uma DCGAN (Deep Convolutional Generative Adversarial Network) capaz
de gerar imagens 64×64 coloridas de rostos humanos plausíveis, a partir de um
vetor de ruído latente `z ~ N(0, 1)`, `z ∈ R^100`, sem depender de nenhum
rosto real na inferência.

## 2. Dados

### 2.1 Fonte

O dataset original do desafio é o **CelebA** (CelebFaces Attributes Dataset),
202.599 imagens de rostos de celebridades, 178×218 pixels, com 40 atributos
binários anotados por imagem (`Eyeglasses`, `Smiling`, `Blond_Hair` etc.) e
identidade da celebridade.

A fonte oficial (Google Drive, mantida pelo MMLab/CUHK) tem limites de cota
de download que dificultam automação. Este projeto usa o **espelho oficial
em Parquet no Hugging Face Hub**, `flwrlabs/celeba`
(https://huggingface.co/datasets/flwrlabs/celeba) — mesmas imagens e
atributos do CelebA original, reempacotados para acesso via streaming sem
autenticação.

### 2.2 Download realizado neste projeto

`src/download_data.py` consome o primeiro shard de treino
(`train-00000-of-00019.parquet`) via `datasets.load_dataset(..., streaming=True)`,
decodifica cada imagem e salva como JPEG dentro da própria pasta do projeto:

```
data/raw/img_align_celeba/000000.jpg ... 
data/raw/list_attr_celeba.csv          # 40 atributos binários por imagem
```

Foram baixadas **8.567 imagens reais** (o shard consumido tinha esse número de
linhas disponíveis via streaming) — um subconjunto real, não sintético e não
amostrado artificialmente, apenas uma fração do dataset completo. O dataset
completo (202.599 imagens, todos os 19 shards de treino + validação + teste)
está disponível na mesma fonte para quem for escalar o treino para GPU (seção 6).

### 2.3 Pré-processamento

`src/dataset.py`:
1. `CenterCrop(178)` — remove as faixas de fundo/ombros presentes no
   enquadramento original do CelebA, focando no rosto.
2. `Resize(64)` — reduz para a resolução de trabalho da DCGAN.
3. `ToTensor()` + `Normalize([0.5]*3, [0.5]*3)` — normaliza pixels para
   `[-1, 1]`, compatível com a saída `Tanh` do gerador.

## 3. Arquitetura

Implementada em PyTorch (`src/model.py`), seguindo fielmente o diagrama da
especificação:

**Gerador** (`Generator`):
`Linear(100 → fm*16*4*4) + BatchNorm1d + ReLU` → reshape `(fm*16, 4, 4)` →
4× `ConvTranspose2d(k=4, s=2, p=1) + BatchNorm2d + ReLU` (4×4→8×8→16×16→32×32→64×64,
canais fm*8→fm*4→fm*2→3) → `Tanh` na última camada.

**Discriminador** (`Discriminator`):
4× `Conv2d(k=4, s=2, p=1) + [BatchNorm2d] + LeakyReLU(0.2)` (64×64→32×32→16×16→8×8→4×4,
canais 3→fm→fm*2→fm*4→fm*8; sem BatchNorm na primeira camada, padrão DCGAN) →
`Flatten → Linear(fm*8*4*4 → 1) → Sigmoid`.

Inicialização de pesos `Normal(0, 0.02)` em camadas convolucionais e
`Normal(1, 0.02)` em BatchNorm (`weights_init`, conforme o paper original do
DCGAN, Radford et al. 2015).

### 3.1 Redução de escala (`fm`, feature maps base)

A especificação original usa uma base de **64 filtros** (gerador:
512/256/128/64; discriminador: 64/128/256/512), dimensionada para treino em
GPU (T4, ~4h). Neste ambiente de desenvolvimento **não há GPU disponível**
(`torch.cuda.is_available() == False`) — o treino roda inteiramente em CPU.

Um benchmark local (`config.GEN_FEATURE_MAPS = 64`, batch 128) mediu
**~52 ms/imagem** (fwd+bwd de G e D), o que projetava **~8,7 min/época** e
mais de **4 horas** para 30 épocas — inviável para uma demonstração
interativa. Reduzindo a base de filtros para **32** (metade da capacidade:
gerador 256/128/64/3, discriminador 32/64/128/256), o custo cai para
**~14 ms/imagem**, resultando em ~2 min/época — permitindo um treino real de
20 épocas em menos de uma hora, mantendo exatamente a mesma profundidade e
formato de camadas do diagrama original, apenas com menos filtros por camada.

Essa é a única mudança estrutural em relação à especificação. Todos os
outros hiperparâmetros (Adam, `lr=2e-4`, `β1=0.5`, label smoothing, resolução
64×64) seguem a especificação original.

## 4. Treinamento (`src/train.py`)

- **Loss:** `BCELoss` (Binary Cross-Entropy), treino adversarial clássico
  (minimax de Goodfellow et al. 2014, formulação não-saturante para o
  gerador).
- **Otimizador:** Adam separado para G e D, `lr=2e-4`, `β1=0.5`, `β2=0.999`.
- **Label smoothing:** rótulo "real" = 0.9 (em vez de 1.0) ao treinar o
  discriminador — evita que ele fique overconfident e estabiliza o
  gradiente recebido pelo gerador. O termo do gerador usa rótulo 1.0 puro.
- **Learning rate schedule:** `StepLR` (γ=0.5 a cada 8 épocas) em ambos os
  otimizadores.
- **Ruído fixo:** um vetor de 64 ruídos fixos (`fixed_noise`) é usado para
  gerar a amostra visual de cada época — permite comparar a evolução do
  *mesmo* conjunto de rostos ao longo do treino (`reports/samples_by_epoch/`).
- **Checkpointing:** `models/checkpoint_last.pt` (treino retomável via
  `--resume`), `models/generator_epoch_XXX.pt` a cada 5 épocas,
  `models/generator_final.pt` / `discriminator_final.pt` ao final.
- **Métricas:** `reports/metrics.csv` — `loss_D`, `loss_G`, `D(x)` (confiança
  média do discriminador sobre imagens reais), `D(G(z))` antes/depois do
  passo do gerador, learning rate e tempo por época.

## 5. Avaliação

### 5.1 Inspeção visual

`reports/samples_by_epoch/epoch_NNN.png` — grid 8×8 do mesmo ruído fixo,
época a época. É o critério mais direto para acompanhar se o gerador está de
fato aprendendo estrutura facial (olhos, nariz, boca, contorno) em vez de
ruído ou colapso de modo (*mode collapse*, quando o gerador passa a produzir
sempre a mesma imagem).

### 5.2 FID (Fréchet Inception Distance)

`src/fid.py` implementa o FID clássico (Heusel et al. 2017): extrai
*features* de 2048-d da penúltima camada de uma **InceptionV3** pré-treinada
(ImageNet) para um lote de imagens reais e um lote de imagens geradas, e
calcula

```
FID = ||μ_r − μ_g||² + Tr(Σ_r + Σ_g − 2·(Σ_r · Σ_g)^(1/2))
```

Quanto **menor**, mais próxima a distribuição gerada está da distribuição
real. FID é sensível ao número de amostras usado — os valores reportados
aqui usam N amostras reais vs. N geradas (ver `reports/fid_score.txt`) e não
são diretamente comparáveis a benchmarks de papers que usam 10k-50k amostras
completas do CelebA.

## 6. Resultados obtidos neste ambiente

<!-- RESULTADOS_TECNICOS_PLACEHOLDER -->

## 7. Escalando para o cenário de produção (especificação original)

Para reproduzir os números da especificação original (FID < 50, rostos
reconhecíveis a partir da época 20, ~4h em GPU T4):

1. **GPU obrigatória.** Trocar `DEVICE` para CUDA (já é automático em
   `config.py` se `torch.cuda.is_available()`); o gargalo em CPU é puramente
   de FLOPs de convolução.
2. **Restaurar `GEN_FEATURE_MAPS = DISC_FEATURE_MAPS = 64`** em `config.py`
   (capacidade completa do diagrama original).
3. **Baixar o dataset completo** — rodar `src/download_data.py` sobre todos
   os 19 shards de treino do `flwrlabs/celeba` (ajustar `HF_TRAIN_SHARD`
   para iterar pelos shards, ou usar `data_files="train-*.parquet"` no
   `load_dataset`), totalizando as 202.599 imagens.
4. **Aumentar `BATCH_SIZE`** para 128–256 (aproveitando memória de GPU) e
   `NUM_EPOCHS` para 30+.
5. **FID em escala de paper:** calcular sobre 10k+ imagens reais vs. 10k+
   geradas para comparabilidade com a literatura.

Nenhuma mudança de arquitetura é necessária — `src/model.py` já implementa a
rede na forma especificada; os parâmetros acima são os únicos ajustados para
caber no ambiente de desenvolvimento local.

## 8. Limitações conhecidas

- **Subconjunto de dados:** 8.567 imagens (não as 202.599 completas) —
  suficiente para o gerador aprender estrutura facial genérica, mas com
  menos diversidade de pose/iluminação/atributo do que o dataset completo.
- **Capacidade reduzida do modelo:** metade dos filtros por camada em
  relação à especificação original, o que limita a nitidez/detalhe fino dos
  rostos gerados (cabelo, textura de pele) comparado a um treino em escala
  completa.
- **FID em amostra pequena:** valores de FID calculados sobre poucos
  milhares de imagens têm variância maior que os benchmarks de papers
  (tipicamente 10k-50k amostras) — usar como indicador relativo de
  progresso do treino, não como número absoluto comparável à literatura.
- **CPU-only:** todo o treino e toda a geração deste projeto rodam em CPU;
  os tempos de geração "rostos/segundo" reportados no dashboard refletem o
  hardware local, não uma GPU de produção.
