import os
import sys
import torch
import matplotlib.pyplot as plt

# 🔧 Dodaj ścieżkę do głównego katalogu projektu (czyli /src/)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

# ✅ Import po dodaniu __init__.py w DataLoading/
from neural_network.DataLoading.GeneratorDataset import GeneratorDataset, collate_fn_gen

# 🔧 Ścieżka do danych
ROOT_DIR = "/home/tobi/PracaDyplomowa/data/word_bezier_generator"

# 🔧 Folder na outputy (tworzymy względem projektu)
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "../../outputs/test_data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 🔹 Tworzymy dataset i loader
dataset = GeneratorDataset(ROOT_DIR, max_seq_len=25)
loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn_gen)

# 🔹 Pobranie pierwszego batcha
batch = next(iter(loader))
points = batch['points']  # [B, max_curves, 4, 2]

# 🔹 Wybieramy pierwsze słowo z batcha
sample_points = points[0].numpy()  # [max_curves, 4, 2]

# 🔹 Rysowanie krzywych
plt.figure(figsize=(6, 6))
for curve in sample_points:
    if curve.sum() == 0:  # pomijamy padding
        continue
    plt.plot(curve[:, 0], curve[:, 1], '-o', markersize=2)

plt.title("Przykładowe słowo z datasetu (krzywe Béziera)")
plt.axis('equal')
plt.gca().invert_yaxis()  # odwróć oś Y, jeśli pismo jest "do góry nogami"
plt.grid(True)

# 🔹 Zapis do pliku
save_path = os.path.join(OUTPUT_DIR, "sample_word.png")
plt.savefig(save_path, dpi=150)
plt.close()

print(f"✅ Obraz zapisany w '{save_path}'")
