import sys
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# --- Ścieżki ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Generator import BezierWordGenerator
from Discriminator import BezierWordDiscriminator
from DataLoading.GeneratorDataset import GeneratorDataset, collate_fn_gen
from DataLoading.DiscriminatorDataset import DiscriminatorDataset, collate_fn_real
from train_loop import train_gan
import config  # <--- nasz plik konfiguracyjny


# ============================================================
# --- Przygotowanie danych ---
# ============================================================
gen_dataset = GeneratorDataset(
    config.ROOT_GEN,
    max_points=config.MAX_POINTS,
    max_seq_len=config.MAX_LETTER_SEQ_LEN
)
gen_loader = DataLoader(
    gen_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn_gen
)

disc_dataset = DiscriminatorDataset(
    config.ROOT_REAL,
    max_points=config.MAX_POINTS
)
disc_loader = DataLoader(
    disc_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn_real
)


# ============================================================
# --- Modele ---
# ============================================================
generator = BezierWordGenerator(
    vocab_size=len(disc_dataset.word2idx),
    noise_dim=config.NOISE_DIM,
    dropout=0.3
).to(config.DEVICE)

discriminator = BezierWordDiscriminator(
    max_curves=config.NUM_CURVES,
    num_words=len(disc_dataset.word2idx),
    embed_dim=config.EMBED_DIM,
    dropout=0.3
).to(config.DEVICE)


# ============================================================
# --- Optymalizacja ---
# ============================================================
criterion = nn.BCEWithLogitsLoss()
optimizer_G = torch.optim.Adam(
    generator.parameters(),
    lr=config.LR_G,
    betas=config.BETAS
)
optimizer_D = torch.optim.Adam(
    discriminator.parameters(),
    lr=config.LR_D,
    betas=config.BETAS
)


# ============================================================
# --- Trening ---
# ============================================================
train_gan(
    generator=generator,
    discriminator=discriminator,
    gen_loader=gen_loader,
    disc_loader=disc_loader,
    optimizer_G=optimizer_G,
    optimizer_D=optimizer_D,
    criterion=criterion,
    device=config.DEVICE,
    epochs=config.EPOCHS,
    noise_dim=config.NOISE_DIM,
    real_label=config.REAL_LABEL,
    fake_label=config.FAKE_LABEL,
    points_per_curve=config.POINTS_PER_CURVE,
    output_dir=config.OUTPUT_DIR
)
