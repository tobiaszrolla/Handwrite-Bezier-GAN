import torch
import torch.nn as nn
import torch.nn.functional as F

class BezierWordDiscriminator(nn.Module):
    def __init__(self, max_curves=200, num_words=1600, embed_dim=32, dropout=0.3):
        super().__init__()
        self.max_curves = max_curves

        # --- Embedding słowa ---
        self.word_embed = nn.Embedding(num_words, embed_dim)
        nn.init.normal_(self.word_embed.weight, 0.0, 0.02)

        # --- Konwolucje z Spectral Normalization ---
        self.conv1 = nn.utils.spectral_norm(nn.Conv2d(2, 64, kernel_size=3, padding=1))
        self.conv2 = nn.utils.spectral_norm(nn.Conv2d(64, 128, kernel_size=3, padding=1))
        self.conv3 = nn.utils.spectral_norm(nn.Conv2d(128, 256, kernel_size=3, padding=1))

        # --- GroupNorm dla stabilności (zamiast BatchNorm) ---
        self.gn1 = nn.GroupNorm(4, 64)
        self.gn2 = nn.GroupNorm(8, 128)
        self.gn3 = nn.GroupNorm(16, 256)

        # --- Dropout i aktywacje ---
        self.dropout = nn.Dropout(dropout)
        self.act = nn.LeakyReLU(0.2, inplace=True)

        # --- Fully connected ---
        self.fc1 = nn.utils.spectral_norm(nn.Linear(256 + embed_dim, 256))
        self.fc2 = nn.utils.spectral_norm(nn.Linear(256, 128))
        self.fc3 = nn.utils.spectral_norm(nn.Linear(128, 1))

    def forward(self, points, word_idx):
        # [B, max_curves, 4, 2] → [B, 2, max_curves, 4]
        x = points.permute(0, 3, 1, 2)

        # --- Konwolucje ---
        x = self.act(self.gn1(self.conv1(x)))
        x = self.dropout(x)
        x = self.act(self.gn2(self.conv2(x)))
        x = self.dropout(x)
        x = self.act(self.gn3(self.conv3(x)))

        # --- Global Average Pooling ---
        x = x.mean(dim=[2, 3])  # [B, 256]

        # --- Embedding słowa ---
        w = self.word_embed(word_idx)  # [B, embed_dim]

        # --- Połączenie wizualnych cech i słowa ---
        x = torch.cat([x, w], dim=1)

        # --- Fully Connected ---
        x = self.act(self.fc1(x))
        x = self.dropout(x)
        x = self.act(self.fc2(x))
        out = self.fc3(x)  # Bez Sigmoid → kompatybilne z BCEWithLogitsLoss lub WGAN

        return out

