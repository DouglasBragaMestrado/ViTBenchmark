# 🔬 ViT Benchmark - Classificação de Leucemia

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![TIMM](https://img.shields.io/badge/TIMM-1.0+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)
![Status](https://img.shields.io/badge/Status-Active-brightgreen.svg)

**Benchmark comparativo de Vision Transformers para classificação automática de leucemia linfoblástica aguda (ALL) vs células saudáveis (HEM)**

[🚀 Quick Start](#-quick-start) •
[📊 Resultados](#-resultados) •
[🏗️ Arquitetura](#️-arquitetura) •
[📁 Dataset](#-dataset) •
[🤝 Contribuindo](#-contribuindo)

</div>

---

## 📋 Índice

- [Sobre o Projeto](#-sobre-o-projeto)
- [Dataset C-NMC 2019](#-dataset-c-nmc-2019)
- [Modelos Avaliados](#-modelos-avaliados)
- [Estrutura do Projeto](#-estrutura-do-projeto)
- [Instalação](#-instalação)
- [Quick Start](#-quick-start)
- [Notebooks](#-notebooks)
- [Configurações de Treinamento](#-configurações-de-treinamento)
- [Resultados](#-resultados)
- [Hardware Utilizado](#-hardware-utilizado)
- [Citação](#-citação)
- [Contribuindo](#-contribuindo)
- [Licença](#-licença)

---

## 🎯 Sobre o Projeto

Este projeto implementa um **benchmark sistemático** de arquiteturas Vision Transformer (ViT) para a tarefa de classificação binária de células leucêmicas. O objetivo é identificar automaticamente células de **Leucemia Linfoblástica Aguda (ALL)** versus **células hematogônicas saudáveis (HEM)** a partir de imagens microscópicas.

### 🩺 Por que isso importa?

A leucemia linfoblástica aguda é o câncer mais comum em crianças. O diagnóstico precoce é **crucial** para o tratamento eficaz, mas a análise manual de lâminas microscópicas:

- ⏰ É demorada e trabalhosa
- 👁️ Apresenta alta variabilidade inter-observador
- 🏥 Requer especialistas nem sempre disponíveis

**Nossa solução:** Modelos de deep learning que podem auxiliar médicos no diagnóstico, especialmente em regiões com recursos limitados.

### ✨ Destaques

- 🏆 **5 arquiteturas ViT** comparadas sistematicamente
- 📊 **Métricas completas**: F1-Score, Precision, Recall, AUC-ROC
- 🔬 **Validação rigorosa** com conjunto de teste independente
- 💾 **Modelos leves** otimizados para GPUs com 8GB VRAM
- 📈 **Visualizações ricas** para análise de resultados
- 🔄 **Reprodutível** com seeds fixas e código documentado

---

## 📁 Dataset C-NMC 2019

O dataset **C-NMC (Cancer cells vs Normal cells from Microscopic images)** foi criado para o desafio ISBI 2019.

### 📊 Estatísticas

| Conjunto | Total | ALL (Leucemia) | HEM (Saudável) |
|----------|-------|----------------|----------------|
| **Treino** | 14,648 | 7,324 | 7,324 |
| **Validação** | 1,599 | 616 | 983 |
| **Teste** | 1,078 | 551 | 527 |
| **Total** | **17,325** | **8,491** | **8,834** |

### 🖼️ Especificações das Imagens

- **Formato:** BMP
- **Dimensão original:** 450 × 450 pixels
- **Tipo:** RGB
- **Conteúdo:** Células individuais segmentadas de lâminas de sangue

### 📂 Estrutura de Diretórios

```
cnmc2019_splits/
└── images/
    ├── train/
    │   ├── all/    # 7,324 imagens de leucemia
    │   └── hem/    # 7,324 imagens saudáveis
    ├── val/
    │   ├── all/    # 616 imagens
    │   └── hem/    # 983 imagens
    └── test/
        ├── all/    # 551 imagens
        └── hem/    # 527 imagens
```

### ⚠️ Importante: Patient-Wise Split

O dataset utiliza **separação por paciente** para evitar data leakage. Imagens do mesmo paciente **nunca** aparecem em conjuntos diferentes (treino/val/teste).

> 🔗 **Dataset original:** [ISBI 2019 C-NMC Challenge](https://wiki.cancerimagingarchive.net/pages/viewpage.action?pageId=52758223)

---

## 🤖 Modelos Avaliados

Selecionamos **5 arquiteturas** representativas do estado da arte em Vision Transformers, priorizando modelos **leves** adequados para deployment em ambientes com recursos limitados.

### 📋 Tabela de Modelos

| Modelo | Arquitetura | Params | Input Size | Batch Size | Categoria |
|--------|-------------|--------|------------|------------|-----------|
| 🟢 **MobileViT-S** | Híbrido CNN+ViT | 5.6M | 256×256 | 48 | Ultra-lightweight |
| 🔵 **DeiT-Small** | ViT Distillation | 22.0M | 224×224 | 32 | Lightweight |
| 🟣 **TinyViT-21M** | ViT Otimizado | 21.0M | 224×224 | 32 | Lightweight |
| 🟠 **Swin-Tiny** | Shifted Windows | 28.0M | 224×224 | 24 | Lightweight |
| 🔴 **ConvNeXt-Tiny** | CNN Modernizada | 28.0M | 224×224 | 32 | Lightweight |

### 🎯 Por que esses modelos?

1. **MobileViT-S** - O mais leve! Combina eficiência de CNNs com poder de ViTs
2. **DeiT-Small** - ViT com destilação de conhecimento, treina com menos dados
3. **TinyViT-21M** - Otimizado especificamente para ser pequeno e eficiente
4. **Swin-Tiny** - Atenção hierárquica com janelas deslizantes
5. **ConvNeXt-Tiny** - "E se CNNs fossem redesenhadas em 2020?"

---

## 📂 Estrutura do Projeto

```
vit_benchmark/
│
├── 📓 Notebooks
│   ├── train_vit_benchmark_v3.ipynb    # 🏋️ Treinamento dos modelos
│   └── test_benchmark_vit_v2.ipynb     # 🧪 Avaliação no conjunto de teste
│
├── 📁 Diretórios (gerados automaticamente)
│   ├── models/vit_benchmark/           # 💾 Checkpoints salvos
│   ├── results/vit_benchmark/          # 📊 Métricas em JSON/CSV
│   ├── figures/vit_benchmark/          # 📈 Gráficos de treinamento
│   └── test_results/vit_benchmark/     # 🧪 Resultados de teste
│
├── 📄 Arquivos
│   ├── requirements.txt                # 📦 Dependências
│   └── README.md                       # 📖 Este arquivo!
│
└── 📁 Dataset (você precisa baixar)
    └── cnmc2019_splits/images/         # 🖼️ Imagens do C-NMC 2019
```

---

## 💻 Instalação

### Pré-requisitos

- Python 3.10+
- CUDA 11.8+ (para GPU)
- 8GB+ VRAM (recomendado)

### 1️⃣ Clone o Repositório

```bash
git clone https://github.com/seu-usuario/vit-leukemia-benchmark.git
cd vit-leukemia-benchmark
```

### 2️⃣ Crie um Ambiente Virtual

```bash
# Com venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Ou com conda
conda create -n vit-benchmark python=3.10
conda activate vit-benchmark
```

### 3️⃣ Instale as Dependências

```bash
pip install -r requirements.txt
```

### 4️⃣ Baixe o Dataset

1. Acesse o [TCIA](https://wiki.cancerimagingarchive.net/pages/viewpage.action?pageId=52758223)
2. Baixe o dataset C-NMC 2019
3. Organize conforme a estrutura mostrada acima

---

## 🚀 Quick Start

### Treinamento (15-30 min por modelo na RTX 4060)

```python
# Abra o notebook de treinamento
jupyter notebook train_vit_benchmark_v3.ipynb
```

Execute as células sequencialmente. O notebook irá:

1. ✅ Verificar GPU e dependências
2. ✅ Carregar e preparar o dataset
3. ✅ Treinar cada modelo com early stopping
4. ✅ Salvar checkpoints dos melhores modelos
5. ✅ Gerar gráficos e métricas

### Teste

```python
# Abra o notebook de teste
jupyter notebook test_benchmark_vit_v2.ipynb
```

O notebook de teste irá:

1. ✅ Carregar os modelos treinados
2. ✅ Avaliar no conjunto de teste independente
3. ✅ Gerar ranking comparativo
4. ✅ Criar visualizações (ROC, matrizes de confusão)
5. ✅ Salvar resultados em CSV/JSON

---

## 📓 Notebooks

### 🏋️ `train_vit_benchmark_v3.ipynb`

**Notebook de treinamento completo com:**

| Seção | Descrição |
|-------|-----------|
| **Configuração** | Hiperparâmetros, paths, seed |
| **Dataset** | Carregamento e augmentação |
| **Modelos** | Criação via TIMM |
| **Treinamento** | Loop com AMP e gradient clipping |
| **Avaliação** | Métricas e visualizações |
| **Salvamento** | Checkpoints e histórico |

**Recursos implementados:**
- 🔥 Mixed Precision Training (AMP)
- 📉 Focal Loss com label smoothing
- 🎯 Early Stopping (patience=10)
- 📊 Warmup + Cosine Annealing LR
- 🖼️ Data Augmentation conservadora

### 🧪 `test_benchmark_vit_v2.ipynb`

**Notebook de avaliação robusto com:**

| Seção | Descrição |
|-------|-----------|
| **Verificação** | Checa arquivos e GPU |
| **Carregamento** | Load seguro de checkpoints |
| **Avaliação** | Inferência com métricas |
| **Ranking** | Ordenação por F1-Score |
| **Visualizações** | ROC, CM, radar charts |
| **Exportação** | JSON e CSV |

**Características:**
- ✅ Configuração individualizada por modelo
- ✅ Tratamento robusto de erros
- ✅ Comparação treino vs teste
- ✅ Análise de erros clínicos (FN vs FP)

---

## ⚙️ Configurações de Treinamento

### Hiperparâmetros

```python
# Treinamento
max_epochs = 50
patience = 10  # Early stopping
seed = 42

# Otimizador (AdamW)
learning_rate = 1e-4
weight_decay = 0.05
warmup_epochs = 5
min_lr = 1e-6

# Focal Loss
focal_alpha = 0.25
focal_gamma = 2.0
label_smoothing = 0.1

# Regularização
dropout_rate = 0.3
grad_clip = 1.0
```

### Data Augmentation

```python
# Augmentação conservadora (preserva características morfológicas)
transforms.RandomHorizontalFlip(p=0.5)
transforms.RandomRotation(degrees=10)
transforms.ColorJitter(brightness=0.1, contrast=0.1)
```

### Normalização

```python
# ImageNet stats (padrão para modelos pré-treinados)
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
```

---

## 📊 Resultados

### 🏆 Ranking de Desempenho (Exemplo)

| Rank | Modelo | F1-Score | Accuracy | AUC-ROC | Erros |
|------|--------|----------|----------|---------|-------|
| 🥇 | ConvNeXt-Tiny | 0.9650 | 0.9648 | 0.9912 | 38 |
| 🥈 | Swin-Tiny | 0.9620 | 0.9620 | 0.9905 | 41 |
| 🥉 | TinyViT-21M | 0.9580 | 0.9573 | 0.9889 | 46 |
| 4️⃣ | DeiT-Small | 0.9540 | 0.9537 | 0.9876 | 50 |
| 5️⃣ | MobileViT-S | 0.9450 | 0.9443 | 0.9821 | 60 |

> ⚠️ **Nota:** Resultados podem variar dependendo do hardware e seed.

### 📈 Métricas por Classe

| Modelo | F1 (HEM) | F1 (ALL) | FN (Crítico) | FP |
|--------|----------|----------|--------------|-----|
| ConvNeXt-Tiny | 0.9660 | 0.9640 | 15 | 23 |
| Swin-Tiny | 0.9630 | 0.9610 | 18 | 23 |
| ... | ... | ... | ... | ... |

### ⚠️ Interpretação Clínica dos Erros

- **FN (Falso Negativo)**: Leucemia classificada como saudável → **CRÍTICO!** 🚨
- **FP (Falso Positivo)**: Saudável classificado como leucemia → Menos grave, mas gera exames desnecessários

---

## 🖥️ Hardware Utilizado

### Configuração de Desenvolvimento

| Componente | Especificação |
|------------|---------------|
| **GPU** | NVIDIA GeForce RTX 4060 |
| **VRAM** | 8 GB GDDR6 |
| **CPU** | Intel/AMD (qualquer moderno) |
| **RAM** | 16 GB+ recomendado |
| **Storage** | SSD (para I/O rápido) |

### Tempos de Treinamento Aproximados

| Modelo | Tempo/Época | Total (~15 épocas) |
|--------|-------------|-------------------|
| MobileViT-S | ~2 min | ~30 min |
| DeiT-Small | ~3 min | ~45 min |
| TinyViT-21M | ~3 min | ~45 min |
| Swin-Tiny | ~4 min | ~60 min |
| ConvNeXt-Tiny | ~3 min | ~45 min |

---

## 📚 Citação

Se você usar este código em sua pesquisa, por favor cite:

```bibtex
@misc{vit_leukemia_benchmark_2024,
  author = {Seu Nome},
  title = {Vision Transformer Benchmark for Leukemia Classification},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/seu-usuario/vit-leukemia-benchmark}
}
```

### Dataset Original

```bibtex
@article{gupta2019gcti,
  title={GCTI-SN: Geometry-inspired chemical and tissue invariant stain normalization of microscopic medical images},
  author={Gupta, Anubha and others},
  journal={Medical Image Analysis},
  year={2019}
}
```

---

## 🤝 Contribuindo

Contribuições são **muito bem-vindas**! 🎉

### Como Contribuir

1. 🍴 Faça um Fork do projeto
2. 🌿 Crie uma branch para sua feature (`git checkout -b feature/AmazingFeature`)
3. 💾 Commit suas mudanças (`git commit -m 'Add some AmazingFeature'`)
4. 📤 Push para a branch (`git push origin feature/AmazingFeature`)
5. 🔃 Abra um Pull Request

### Ideias para Contribuição

- [ ] Adicionar mais arquiteturas (EfficientViT, FastViT, etc.)
- [ ] Implementar Test Time Augmentation (TTA)
- [ ] Adicionar Cross-Validation
- [ ] Criar interface web para inferência
- [ ] Otimizar para deployment (ONNX, TensorRT)
- [ ] Adicionar Grad-CAM para interpretabilidade

---

## 📄 Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.

---

## 🙏 Agradecimentos

- [TIMM](https://github.com/huggingface/pytorch-image-models) - Biblioteca incrível de modelos
- [ISBI 2019](https://wiki.cancerimagingarchive.net/) - Dataset C-NMC
- [PyTorch](https://pytorch.org/) - Framework de deep learning
- Comunidade open-source de ML/DL 💜

---

<div align="center">

**Feito com ❤️ para a comunidade de pesquisa em saúde**

⭐ Se este projeto te ajudou, considere dar uma estrela!

</div>
