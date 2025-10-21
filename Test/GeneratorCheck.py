import torch
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Generator import BezierWordGenerator


# Parametry testowe
B = 4                  # batch size
max_points = 500       # liczba punktów w słowie
letter_seq_len = 5     # długość słowa (liczba liter)
num_letters = 26       # liczba liter alfabetu
noise_dim = 32         # wymiar wektora szumu
embed_dim = 16         # wymiar embeddingu liter

# Import generatora (jeżeli kod powyżej jest w tym samym pliku)
generator = BezierWordGenerator(max_points=max_points,
                                embed_dim=embed_dim,
                                num_letters=num_letters,
                                letter_seq_len=letter_seq_len,
                                noise_dim=noise_dim)

# Generujemy przykładowe dane wejściowe
letter_idx_seq = torch.randint(0, num_letters, (B, letter_seq_len))
noise = torch.randn(B, noise_dim)

# Forward pass
with torch.no_grad():
    points = generator(letter_idx_seq, noise)

print("Shape of generated points:", points.shape)
print("Example points[0]:\n", points[0][:10])  # pokazujemy pierwsze 10 punktów dla sanity check
