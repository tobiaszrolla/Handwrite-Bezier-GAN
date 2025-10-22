import torch
import numpy as np
import os
from .BaseDataset import BaseDataset

MAX_SEQ_LEN = 30
MAX_POINTS = 800  # używamy tej samej konwencji co w DiscriminatorDataset

class GeneratorDataset(BaseDataset):
    def __init__(self, root_dir, max_seq_len=MAX_SEQ_LEN, max_points=MAX_POINTS):
        super().__init__(root_dir, max_letter_seq_len=max_seq_len)
        self.max_points = max_points

        # --- GLOBALNA SKALA ---
        self.global_scale = self._compute_global_scale()
        print(f"[GeneratorDataset] Globalna skala: {self.global_scale:.4f}")

    def _compute_global_scale(self):
        """Przechodzi po wszystkich plikach i szuka globalnego |max| współrzędnej."""
        max_val = 0.0
        for fpath in self.files:
            data = np.load(fpath, allow_pickle=True)
            curves = data['curves']
            max_val = max(max_val, np.abs(curves).max())
        return max_val

    def __getitem__(self, idx):
        fpath = self.files[idx]
        curves = self._load_curves(fpath)

        # --- NORMALIZACJA ---
        curves = curves / (self.global_scale + 1e-8)

        word_name, author_id = self.extract_word_author(fpath)
        word_idx = torch.tensor(self.word2idx[word_name], dtype=torch.long)
        author_idx = torch.tensor(self.author2idx[author_id], dtype=torch.long)
        letter_indices = self.get_letter_indices(word_name)

        return {
            'points': curves,
            'word_idx': word_idx,
            'author_idx': author_idx,
            'letter_indices': letter_indices
        }

    def _load_curves(self, fpath):
        data = np.load(fpath, allow_pickle=True)
        curves = data['curves']
        if curves.shape[0] > self.max_points:
            curves = curves[:self.max_points]
        else:
            pad = np.zeros((self.max_points - curves.shape[0], 4, 2), dtype=np.float32)
            curves = np.vstack([curves, pad])
        return torch.tensor(curves, dtype=torch.float32)

    def __len__(self):
        return len(self.files)


def collate_fn_gen(batch, max_points=200):
    points_batch, author_batch, word_batch, letter_batch = [], [], [], []

    for b in batch:
        pts = b['points']  # [num_curves, 4, 2]
        num_points = pts.shape[0]

        # padding / obcinanie do dokładnie max_points
        if num_points < max_points:
            pad_size = max_points - num_points
            pad = torch.zeros((pad_size, pts.shape[1], 2), dtype=pts.dtype)
            pts = torch.cat([pts, pad], dim=0)
        elif num_points > max_points:
            pts = pts[:max_points]

        points_batch.append(pts)
        author_batch.append(b['author_idx'])
        word_batch.append(b['word_idx'])
        letter_batch.append(b['letter_indices'])

    points_batch = torch.stack(points_batch)  # [B, max_points, 4, 2]
    return {
        'points': points_batch,
        'author_idx': torch.stack(author_batch),
        'word_idx': torch.stack(word_batch),
        'letter_indices': torch.stack(letter_batch)
    }


# ---------------------------
# Test sanity check
# ---------------------------
if __name__ == "__main__":
    ROOT_DIR = "/home/tobi/PracaDyplomowa/data/word_bezier_generator"
    dataset = GeneratorDataset(ROOT_DIR, max_seq_len=25, max_points=500)

    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn_gen)

    for batch in loader:
        print("Points:", batch['points'].shape)             # [B, max_points, 4, 2]
        print("Author idx:", batch['author_idx'])           # [B]
        print("Word idx:", batch['word_idx'])               # [B]
        print("Letter indices:", batch['letter_indices'].shape)  # [B, max_seq_len]
        break
