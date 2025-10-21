import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt

# ==============================================
# KONFIGURACJA ŚCIEŻEK
# ==============================================
# Dodaj ścieżkę główną projektu, żeby działały importy modułów
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(PROJECT_ROOT)

# Import datasetów i loaderów
from DataLoading.DatasetWord import BezierWordDataset, collate_fn_real
from DataLoading.BezierWordGeneratorDataset import BezierWordGeneratorDataset, collate_fn_gen  # jeśli masz dataset liter

from torch.utils.data import DataLoader

# ==============================================
# TEST DATASETÓW: Generator + Dyskryminator
# ==============================================
print("\n=== TEST DATASETÓW: Generator + Dyskryminator ===")

# --- Ścieżki do danych ---
ROOT_WORDS = "/home/tobi/PracaDyplomowa/data/word_bezier_dataset"
ROOT_LETTERS = "/home/tobi/PracaDyplomowa/data/word_bezier_generator"

# --- Inicjalizacja datasetów ---
gen_dataset = BezierWordGeneratorDataset(ROOT_LETTERS, max_points=1000)
disc_dataset = BezierWordDataset(ROOT_WORDS, max_points=1000)

# --- Loadery ---
gen_loader = DataLoader(gen_dataset, batch_size=4, shuffle=True, collate_fn=collate_fn_gen)
disc_loader = DataLoader(disc_dataset, batch_size=4, shuffle=True, collate_fn=collate_fn_real)

os.makedirs("outputs/test_dataloaders", exist_ok=True)

# --- Pobranie batchy ---
gen_batch = next(iter(gen_loader))
disc_batch = next(iter(disc_loader))
B = min(gen_batch['points'].size(0), disc_batch['points'].size(0))

# ==============================================
# Informacje o danych
# ==============================================
print(f"\n[Generator dataset]")
print(f"  points: {gen_batch['points'].shape}")
print(f"  author_idx: {gen_batch['author_idx'].shape}")
print(f"  word_idx: {gen_batch['word_idx'].shape}")
print(f"  letter_indices: {gen_batch['letter_indices'].shape}")

print(f"\n[Discriminator dataset]")
print(f"  points: {disc_batch['points'].shape}")
print(f"  author_idx: {disc_batch['author_idx'].shape}")
print(f"  word_idx: {disc_batch['word_idx'].shape}")
print(f"  letter_indices: {disc_batch['letter_indices'].shape}")

print("\nPrzykładowe pliki:")
print("  Generator:", gen_dataset.files[:2])
print("  Dyskryminator:", disc_dataset.files[:2])

# --- Przykładowe dane numeryczne ---
print("\nPrzykładowe dane numeryczne (pierwsze 5 punktów):")
print("  Generator:", gen_batch['points'][0,0,:5])
print("  Dyskryminator:", disc_batch['points'][0,:5])

# ==============================================
# Wizualizacja danych (oryginalne wymiary)
# ==============================================

# 1️⃣ Generator – pojedyncze słowo złożone z liter
sample_cond = gen_batch['points'][0].detach().cpu().numpy()  # [num_letters, max_points, 2]
plt.figure(figsize=(6,6))
for i, letter_points in enumerate(sample_cond):
    if np.all(letter_points == 0):
        continue
    plt.plot(letter_points[:,0], letter_points[:,1], '-o', markersize=2, label=f"Litera {i+1}")
plt.title("Generator – oryginalne punkty liter (1 słowo)")
plt.axis('equal')
plt.grid(True)
plt.legend(fontsize=6)
plt.tight_layout()
plt.savefig("outputs/test_dataloaders/generator_sample_word.png", dpi=150)
plt.close()

# 2️⃣ Dyskryminator – pojedyncze słowo (ciąg punktów)
sample_real = disc_batch['points'][0].detach().cpu().numpy()  # [max_points, 2]
plt.figure(figsize=(6,6))
plt.plot(sample_real[:,0], sample_real[:,1], '-o', markersize=2)
plt.title("Dyskryminator – oryginalne punkty słowa")
plt.axis('equal')
plt.grid(True)
plt.tight_layout()
plt.savefig("outputs/test_dataloaders/discriminator_sample_word.png", dpi=150)
plt.close()

# 3️⃣ Dodatkowo: kilka przykładów
for i in range(min(5, B)):
    # Generator
    sample_cond = gen_batch['points'][i].detach().cpu().numpy()
    plt.figure(figsize=(6,6))
    for letter_points in sample_cond:
        if np.all(letter_points == 0):
            continue
        plt.plot(letter_points[:,0], letter_points[:,1], '-o', markersize=2)
    plt.axis('equal')
    plt.grid(True)
    plt.title(f"Generator – próbka {i}")
    plt.tight_layout()
    plt.savefig(f"outputs/test_dataloaders/generator_sample_{i}.png", dpi=150)
    plt.close()

    # Dyskryminator
    sample_real = disc_batch['points'][i].detach().cpu().numpy()
    plt.figure(figsize=(6,6))
    plt.plot(sample_real[:,0], sample_real[:,1], '-o', markersize=2)
    plt.axis('equal')
    plt.grid(True)
    plt.title(f"Dyskryminator – próbka {i}")
    plt.tight_layout()
    plt.savefig(f"outputs/test_dataloaders/discriminator_sample_{i}.png", dpi=150)
    plt.close()

print("✅ Test DataLoaderów zakończony. Podglądy zapisane w 'outputs/test_dataloaders/'")
