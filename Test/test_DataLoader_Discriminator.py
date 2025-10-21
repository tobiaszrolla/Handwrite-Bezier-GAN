import os
import sys
import torch
import matplotlib.pyplot as plt

# 🔧 Dodaj ścieżkę do projektu (żeby działały importy)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

# ✅ Import datasetu
from neural_network.DataLoading.DiscriminatorDataset import DiscriminatorDataset, collate_fn_real

# 🔧 Ścieżka do danych
ROOT_DIR = "/home/tobi/PracaDyplomowa/data/word_bezier_dataset"

# 🔧 Folder na outputy
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "../../outputs/test_data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 🔹 Tworzymy dataset i loader
dataset = DiscriminatorDataset(ROOT_DIR, max_points=500)
loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn_real)

# 🔹 Pobieramy pierwszy batch
batch = next(iter(loader))
points = batch['points']  # [B, max_curves, 4, 2]

# 🔹 Wybieramy pierwsze słowo z batcha
sample_points = points[0].numpy()  # [max_curves, 4, 2]

# 🔹 Rysujemy krzywe Béziera
plt.figure(figsize=(6, 6))
for curve in sample_points:
    if curve.sum() == 0:  # pomijamy padding
        continue
    plt.plot(curve[:, 0], curve[:, 1], '-o', markersize=2)

plt.title("Przykładowe słowo (DiscriminatorDataset)")
plt.axis('equal')
plt.gca().invert_yaxis()  # często pismo jest do góry nogami
plt.grid(True)

# 🔹 Zapis do pliku
save_path = os.path.join(OUTPUT_DIR, "disc_sample_word.png")
plt.savefig(save_path, dpi=150)
plt.close()

print(f"✅ Obraz zapisany w '{save_path}'")
