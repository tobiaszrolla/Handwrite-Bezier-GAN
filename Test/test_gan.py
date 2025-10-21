import sys
import os
import torch

# --- Dodajemy folder nadrzędny do sys.path, żeby import działał ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# --- Import Generator i Discriminator ---
from Generator import BezierWordGenerator
from Discriminator import BezierWordDiscriminator

# --------------------------
# Parametry testowe
# --------------------------
B = 4                  # batch size
max_points = 500       # liczba punktów w słowie
letter_seq_len = 5     # długość słowa
num_letters = 26       # liczba liter alfabetu
noise_dim = 32         # wymiar wektora szumu
embed_dim = 16         # wymiar embeddingu liter
num_words = 100        # liczba słów w zbiorze
num_authors = 10       # liczba autorów

# --------------------------
# Tworzymy instancje Generatora i Dyskryminatora
# --------------------------
generator = BezierWordGenerator(max_points=max_points,
                                embed_dim=embed_dim,
                                num_letters=num_letters,
                                letter_seq_len=letter_seq_len,
                                noise_dim=noise_dim)

discriminator = BezierWordDiscriminator(max_points=max_points,
                                        embed_dim=embed_dim,
                                        num_words=num_words,
                                        num_authors=num_authors,
                                        use_condition=True)

# --------------------------
# Losowe dane wejściowe
# --------------------------
letter_idx_seq = torch.randint(0, num_letters, (B, letter_seq_len))
noise = torch.randn(B, noise_dim)
word_idx = torch.randint(0, num_words, (B,))
author_idx = torch.randint(0, num_authors, (B,))

# --------------------------
# Forward pass Generator
# --------------------------
with torch.no_grad():
    points = generator(letter_idx_seq, noise)

print("Generated points shape:", points.shape)
print("First 10 points of first sample:\n", points[0][:10])

# --------------------------
# Forward pass Dyskryminator
# --------------------------
with torch.no_grad():
    scores = discriminator(points, word_idx, author_idx)

print("Discriminator output shape:", scores.shape)
print("Discriminator scores:\n", scores)
