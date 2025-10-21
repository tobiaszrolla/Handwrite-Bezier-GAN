import os
import numpy as np
import matplotlib.pyplot as plt
import math  # <--- potrzebne dla kombinacji Newtona

# ============================================================
# --- Generowanie punktów po krzywej Béziera ---
# ============================================================
def bezier_curve(points, n=20):
    """
    Generuje punkty po krzywej Béziera dla zadanych punktów kontrolnych.
    points: [P, 2] - punkty kontrolne
    n: liczba punktów po krzywej
    """
    P = len(points) - 1
    t = np.linspace(0, 1, n)
    curve = np.zeros((n, 2))
    for i in range(P + 1):
        binomial = math.comb(P, i)
        curve += binomial * ((1 - t) ** (P - i))[:, None] * (t ** i)[:, None] * points[i]
    return curve


# ============================================================
# --- Rysowanie wygenerowanego słowa ---
# ============================================================
def save_generated_word(points_fake, epoch, output_dir, points_per_curve_plot=20, scale=1.0):
    """
    Rysuje wygenerowane słowo jako zestaw krzywych Béziera.
    scale: globalna wartość normalizacji (odwracana przy zapisie)
    """
    os.makedirs(output_dir, exist_ok=True)

    # Odwracamy globalną normalizację
    sample_points = points_fake[0].detach().cpu().numpy() * scale

    plt.figure(figsize=(6, 6))
    for curve_points in sample_points:
        curve = bezier_curve(curve_points, n=points_per_curve_plot)
        plt.plot(curve[:, 0], curve[:, 1], '-k', linewidth=1.2)
        plt.scatter(curve_points[:, 0], curve_points[:, 1], color='red', s=10)

    plt.title(f"Wygenerowane słowo - Epoka {epoch + 1}")
    plt.axis('equal')
    plt.grid(True)
    plt.tight_layout()

    save_path = os.path.join(output_dir, f"generated_word_epoch{epoch + 1}.png")
    plt.savefig(save_path, dpi=150)
    plt.close()

    np.savez_compressed(
        os.path.join(output_dir, f"generated_points_epoch{epoch + 1}.npz"),
        points=sample_points
    )


# ============================================================
# --- Wykres strat ---
# ============================================================
def plot_and_save_losses(losses_D, losses_G, output_dir):
    """
    Tworzy wykres strat generatora i dyskryminatora.
    """
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(10, 4))
    plt.plot(losses_D, label="Loss D (Discriminator)", alpha=0.8)
    plt.plot(losses_G, label="Loss G (Generator)", alpha=0.8)
    plt.title("Straty podczas treningu GAN")
    plt.xlabel("Iteracja")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    save_path = os.path.join(output_dir, "losses_GAN.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
