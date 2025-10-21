import torch
import torch.nn as nn
import torch.nn.functional as F


class BezierWordGenerator(nn.Module):
    '''Generator słów oparty o krzywe Béziera z warunkowaniem na indeks słowa'''

    def __init__(
        self,
        vocab_size,            # liczba różnych słów
        word_embed_dim=64,     # wymiar embeddingu słowa
        noise_dim=32,
        cond_feat_dim=256,
        hidden_dim=512,
        max_curves=200,
        points_per_curve=4,
        dropout=0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.word_embed_dim = word_embed_dim
        self.noise_dim = noise_dim
        self.cond_feat_dim = cond_feat_dim
        self.hidden_dim = hidden_dim
        self.max_curves = max_curves
        self.points_per_curve = points_per_curve

        input_dim = max_curves * points_per_curve * 2

        # Embedding słowa
        self.word_embedding = nn.Embedding(vocab_size, word_embed_dim)

        # Warstwa ekstrakcji cech z punktów liter
        self.fc_cond = nn.Linear(input_dim, cond_feat_dim)

        # Warstwy głębokie
        self.fc1 = nn.Linear(cond_feat_dim + noise_dim + word_embed_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        
        # Wyjście
        self.fc3 = nn.Linear(hidden_dim, max_curves * points_per_curve * 2)
        
        self.dropout = nn.Dropout(dropout)

        # Inicjalizacja wag
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, cond_points, word_indices, mask=None, noise=None):
        batch_size, word_length, num_curves, points_per_curve, coord_dim = cond_points.shape

        # Flatten punktów liter
        cond_flat = cond_points.view(batch_size * word_length, num_curves * points_per_curve * coord_dim)
        cond_feat = F.leaky_relu(self.fc_cond(cond_flat), 0.2)
        cond_feat = cond_feat.view(batch_size, word_length, -1)

        # Uśrednianie po literach
        if mask is not None:
            mask = mask.mean(dim=(2, 3), keepdim=True)
            cond_feat = (cond_feat * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)
        else:
            cond_feat = cond_feat.mean(dim=1)

        # Szum wejściowy
        if noise is None:
            noise = torch.randn(batch_size, self.noise_dim, device=cond_points.device)

        # Embedding słowa
        word_embed = self.word_embedding(word_indices)  # <--- poprawione

        # Połączenie cech
        x = torch.cat([cond_feat, noise, word_embed], dim=1)

        # Główne warstwy
        x = F.leaky_relu(self.ln1(self.fc1(x)), 0.2)
        x = self.dropout(x)
        x = F.leaky_relu(self.ln2(self.fc2(x)), 0.2)
        x = self.dropout(x)

        # Wyjście
        x = torch.tanh(self.fc3(x))
        return x.view(batch_size, self.max_curves, self.points_per_curve, 2)


