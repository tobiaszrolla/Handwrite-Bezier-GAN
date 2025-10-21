import torch
import numpy as np
import os
from torch import nn
from utils_visuals import save_generated_word, plot_and_save_losses


# === KROK 1: Trening dyskryminatora ===
def train_discriminator_step(
    discriminator,
    generator,
    real_points,
    word_indices,
    cond_points,
    noise_dim,
    criterion,
    optimizer_D,
    real_label,
    fake_label,
    device
):
    batch_size = real_points.size(0)
    discriminator.zero_grad()

    # --- Etykiety ---
    label_real = torch.full((batch_size, 1), real_label, device=device)
    label_fake = torch.full((batch_size, 1), fake_label, device=device)

    # --- Prawdziwe dane ---
    output_real = discriminator(real_points, word_indices)

    # --- Fałszywe dane ---
    noise = torch.randn(batch_size, noise_dim, device=device)
    fake_points = generator(cond_points, word_indices=word_indices, noise=noise)
    output_fake = discriminator(fake_points.detach(), word_indices)

    # --- Strata i aktualizacja D ---
    loss_D = criterion(output_real, label_real) + criterion(output_fake, label_fake)
    loss_D.backward()
    torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
    optimizer_D.step()

    return loss_D.item(), fake_points


# === KROK 2: Trening generatora ===
def train_generator_step(
    generator,
    discriminator,
    cond_points,
    word_indices,
    noise_dim,
    criterion,
    optimizer_G,
    real_label,
    device
):
    generator.zero_grad()

    # Nowy zestaw punktów fałszywych
    noise = torch.randn(cond_points.size(0), noise_dim, device=device)
    fake_points = generator(cond_points, word_indices=word_indices, noise=noise)

    # Dyskryminator ocenia fałszywe dane
    output_fake = discriminator(fake_points, word_indices)

    # Generator chce, żeby D uznał je za prawdziwe
    label_real = torch.full_like(output_fake, real_label)
    loss_G = criterion(output_fake, label_real)
    loss_G.backward()

    torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
    optimizer_G.step()

    return loss_G.item(), fake_points


# === KROK 3: Pełna pętla treningowa GAN ===
def train_gan(
    generator,
    discriminator,
    gen_loader,
    disc_loader,
    optimizer_G,
    optimizer_D,
    criterion,
    device,
    epochs=100,
    noise_dim=64,
    real_label=0.9,
    fake_label=0.1,
    points_per_curve=4,
    output_dir="outputs"
):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/test_data", exist_ok=True)

    global_scale = getattr(gen_loader.dataset, "global_scale", 1.0)
    print(f"[train_gan] Używana globalna skala: {global_scale:.4f}")

    # === Budowanie indeksu danych dla dyskryminatora ===
    print("[INFO] Buduję indeks dyskryminatora...")
    disc_index_map = {}
    for disc_batch in disc_loader:
        word_idx = disc_batch["word_idx"]
        author_idx = disc_batch["author_idx"]
        for i in range(word_idx.size(0)):
            key = (word_idx[i].item(), author_idx[i].item())
            disc_index_map[key] = {
                "points": disc_batch["points"][i],
                "word_idx": word_idx[i],
                "author_idx": author_idx[i],
            }
    print(f"[INFO] Zbudowano indeks dla {len(disc_index_map)} elementów.")

    losses_G, losses_D = [], []

    # === Główna pętla treningowa ===
    for epoch in range(epochs):
        epoch_losses_G, epoch_losses_D = [], []
        print(f"\n=== EPOCH {epoch+1}/{epochs} ===")

        for gen_batch in gen_loader:
            word_indices_gen = gen_batch["word_idx"]
            author_indices_gen = gen_batch["author_idx"]
            cond_points = gen_batch["points"].to(device).unsqueeze(1)

            # --- Dopasowanie batcha realnych danych ---
            matched_real_points = []
            matched_word_indices = []
            matched_cond_points = []

            for i in range(word_indices_gen.size(0)):
                key = (word_indices_gen[i].item(), author_indices_gen[i].item())
                if key in disc_index_map:
                    real_data = disc_index_map[key]
                    matched_real_points.append(real_data["points"].unsqueeze(0))
                    matched_word_indices.append(real_data["word_idx"].unsqueeze(0))
                    matched_cond_points.append(cond_points[i].unsqueeze(0))

            if len(matched_real_points) == 0:
                continue

            # Sklejenie batcha
            real_points = torch.cat(matched_real_points, dim=0).to(device)
            word_indices_real = torch.cat(matched_word_indices, dim=0).to(device)
            cond_points_batch = torch.cat(matched_cond_points, dim=0).to(device)

            # --- Trening D ---
            loss_D_val, _ = train_discriminator_step(
                discriminator=discriminator,
                generator=generator,
                real_points=real_points,
                word_indices=word_indices_real,
                cond_points=cond_points_batch,
                noise_dim=noise_dim,
                criterion=criterion,
                optimizer_D=optimizer_D,
                real_label=real_label,
                fake_label=fake_label,
                device=device,
            )
            epoch_losses_D.append(loss_D_val)

            # --- Trening G ---
            loss_G_val, points_fake = train_generator_step(
                generator=generator,
                discriminator=discriminator,
                cond_points=cond_points_batch,
                word_indices=word_indices_real,
                noise_dim=noise_dim,
                criterion=criterion,
                optimizer_G=optimizer_G,
                real_label=real_label,
                device=device,
            )
            epoch_losses_G.append(loss_G_val)

        # --- Średnie straty dla epoki ---
        avg_loss_D = np.mean(epoch_losses_D) if epoch_losses_D else 0.0
        avg_loss_G = np.mean(epoch_losses_G) if epoch_losses_G else 0.0
        losses_D.append(avg_loss_D)
        losses_G.append(avg_loss_G)

        print(f"Epoch [{epoch+1}/{epochs}]  Loss D: {avg_loss_D:.4f},  Loss G: {avg_loss_G:.4f}")

        # --- Wizualizacja próbki ---
        if "points_fake" in locals():
            save_generated_word(points_fake, epoch, output_dir, 800, global_scale)

    plot_and_save_losses(losses_D, losses_G, output_dir)
    print("\n✅ Trening zakończony — wyniki zapisane w:", output_dir)




