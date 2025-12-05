"""
Configurações para Benchmark de Vision Transformers Leves
Dataset: C-NMC 2019 (Leucemia - ALL vs HEM)
Artigo: JBCS 2025

Autores: Douglas Costa Braga, Daniel Oliveira Dantas
"""

import os
import torch
from typing import Tuple, List
from dataclasses import dataclass, field

# ============================================================================
# DIRETÓRIOS
# ============================================================================
TRAIN_DIR = 'C-NMC_2019_Split/images/train'
VAL_DIR = 'C-NMC_2019_Split/imagens/val'
TEST_DIR = 'C-NMC_2019_Split/images/test'
SAVE_DIR = 'models/vit_benchmark'
RESULTS_DIR = 'results/vit_benchmark'

# Criar diretórios
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ============================================================================
# HIPERPARÂMETROS DE TREINAMENTO (Conforme artigo JBCS)
# ============================================================================
SEED = 42
IMAGE_SIZE = 224  # Padrão para Vision Transformers
NUM_CLASSES = 2
MAX_EPOCHS = 2
PATIENCE = 10  # Early stopping baseado em F1-Score

# Otimizador AdamW
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.05
BETAS = (0.9, 0.999)

# Scheduler: Cosine Annealing com warmup
WARMUP_EPOCHS = 5
MIN_LR = 1e-6

# Focal Loss para desbalanceamento
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0
LABEL_SMOOTHING = 0.1

# Regularização
DROPOUT_RATE = 0.3
GRAD_CLIP_NORM = 1.0

# Data Augmentation (conservadora para imagens médicas)
AUG_HFLIP_PROB = 0.5
AUG_ROTATION = 10  # graus
AUG_BRIGHTNESS = 0.1
AUG_CONTRAST = 0.1

# Monte Carlo Cross-Validation
MC_ITERATIONS = 30

# ============================================================================
# HARDWARE
# ============================================================================
NUM_WORKERS = 4
PIN_MEMORY = True
USE_AMP = True  # Automatic Mixed Precision

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# MODELOS VISION TRANSFORMER
# Batch sizes otimizados para RTX 4060 8GB VRAM
# ============================================================================
VIT_MODELS = {
    # Ultra-lightweight (<15M parameters)
    'deit_tiny': {
        'timm_name': 'deit_tiny_patch16_224',
        'params_m': 5.7,
        'flops_g': 1.3,
        'batch_size': 64,
        'category': 'ultra-lightweight',
        'description': 'Data-efficient Image Transformer - Tiny'
    },
    'tinyvit_11m': {
        'timm_name': 'tiny_vit_11m_224.dist_in22k_ft_in1k',
        'params_m': 11.0,
        'flops_g': 2.0,
        'batch_size': 48,
        'category': 'ultra-lightweight',
        'description': 'TinyViT with knowledge distillation'
    },
    'efficientformerv2_s1': {
        'timm_name': 'efficientformerv2_s1.snap_dist_in1k',
        'params_m': 6.1,
        'flops_g': 0.7,
        'batch_size': 64,
        'category': 'ultra-lightweight',
        'description': 'EfficientFormerV2 - mobile-optimized'
    },
    'mobilevit_s': {
        'timm_name': 'mobilevit_s',
        'params_m': 5.6,
        'flops_g': 2.0,
        'batch_size': 48,
        'category': 'ultra-lightweight',
        'description': 'MobileViT - hybrid CNN+Transformer'
    },
    
    # Lightweight (15-30M parameters)
    'deit_small': {
        'timm_name': 'deit_small_patch16_224',
        'params_m': 22.0,
        'flops_g': 4.6,
        'batch_size': 32,
        'category': 'lightweight',
        'description': 'Data-efficient Image Transformer - Small'
    },
    'tinyvit_21m': {
        'timm_name': 'tiny_vit_21m_224.dist_in22k_ft_in1k',
        'params_m': 21.0,
        'flops_g': 4.3,
        'batch_size': 32,
        'category': 'lightweight',
        'description': 'TinyViT 21M - best accuracy/params ratio'
    },
    'swin_tiny': {
        'timm_name': 'swin_tiny_patch4_window7_224',
        'params_m': 28.0,
        'flops_g': 4.5,
        'batch_size': 24,
        'category': 'lightweight',
        'description': 'Swin Transformer - hierarchical shifted windows'
    },
    'convnext_tiny': {
        'timm_name': 'convnext_tiny.fb_in22k_ft_in1k',
        'params_m': 28.0,
        'flops_g': 4.5,
        'batch_size': 32,
        'category': 'lightweight',
        'description': 'ConvNeXt - CNN baseline for comparison'
    }
}

# ============================================================================
# CLASSES
# ============================================================================
CLASS_NAMES = ['HEM', 'ALL']  # 0: Healthy, 1: Malignant

# ============================================================================
# NORMALIZAÇÃO IMAGENET (padrão para modelos pré-treinados)
# ============================================================================
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================================
# FUNÇÕES AUXILIARES
# ============================================================================
def get_model_config(model_name: str) -> dict:
    """Retorna configuração de um modelo específico"""
    if model_name not in VIT_MODELS:
        raise ValueError(f"Modelo '{model_name}' não encontrado. Opções: {list(VIT_MODELS.keys())}")
    return VIT_MODELS[model_name]


def get_models_by_category(category: str) -> List[str]:
    """Retorna lista de modelos por categoria"""
    return [name for name, config in VIT_MODELS.items() if config['category'] == category]


def print_config():
    """Imprime configuração atual"""
    print("=" * 60)
    print("CONFIGURAÇÃO DO BENCHMARK - Vision Transformers")
    print("=" * 60)
    print(f"\nDispositivo: {DEVICE}")
    print(f"Seed: {SEED}")
    print(f"\nTreinamento:")
    print(f"  - Image size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"  - Max epochs: {MAX_EPOCHS}")
    print(f"  - Early stopping patience: {PATIENCE}")
    print(f"  - Learning rate: {LEARNING_RATE}")
    print(f"  - Weight decay: {WEIGHT_DECAY}")
    print(f"  - Warmup epochs: {WARMUP_EPOCHS}")
    print(f"\nFocal Loss:")
    print(f"  - Alpha: {FOCAL_ALPHA}")
    print(f"  - Gamma: {FOCAL_GAMMA}")
    print(f"  - Label smoothing: {LABEL_SMOOTHING}")
    print(f"\nRegularização:")
    print(f"  - Dropout: {DROPOUT_RATE}")
    print(f"  - Gradient clipping: {GRAD_CLIP_NORM}")
    print(f"\nMonte Carlo CV: {MC_ITERATIONS} iterações")
    print(f"\nModelos ({len(VIT_MODELS)}):")
    print(f"  Ultra-lightweight: {get_models_by_category('ultra-lightweight')}")
    print(f"  Lightweight: {get_models_by_category('lightweight')}")
    print("=" * 60)


if __name__ == "__main__":
    print_config()
