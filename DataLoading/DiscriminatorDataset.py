import torch
import numpy as np
import os
from .BaseDataset import BaseDataset

MAX_SEQ_LEN = 30
MAX_POINTS = 800

class DiscriminatorDataset(BaseDataset):
    def __init__(self, root_dir, max_points=MAX_POINTS, max_seq_len=MAX_SEQ_LEN):
        super().__init__(root_dir, max_letter_seq_len=max_seq_len)
        self.max_points = max_points

        # --- GLOBALNA SKALA ---
        self.global_scale = self._compute_global_scale()
        print(f"[DiscriminatorDataset] Globalna skala: {self.global_scale:.4f}")

    def _compute_global_scale(self):
        max_val = 0.0
        for fpath in self.files:
            data = np.load(fpath, allow_pickle=True)
            curves = data['curves']
            max_val = max(max_val, np.abs(curves).max())
        return max_val

    def __getitem__(self, idx):
        fpath = self.files[idx]
        data = np.load(fpath, allow_pickle=True)
        curves = data['curves']

        n_curves = curves.shape[0]
        if n_curves >= self.max_points:
            curves = curves[:self.max_points]
        else:
            pad = np.zeros((self.max_points - n_curves, 4, 2), dtype=np.float32)
            curves = np.vstack([curves, pad])

        # --- NORMALIZACJA ---
        curves = torch.tensor(curves, dtype=torch.float32)
        curves = curves / (self.global_scale + 1e-8)

        word, author = self.extract_word_author(fpath)
        word_idx = torch.tensor(self.word2idx[word], dtype=torch.long)
        author_idx = torch.tensor(self.author2idx[author], dtype=torch.long)
        letter_indices = self.get_letter_indices(word)

        return {
            'points': curves,
            'word_idx': word_idx,
            'author_idx': author_idx,
            'letter_indices': letter_indices
        }
    def __len__(self):
        return len(self.files)


def collate_fn_real(batch):
    points_batch = torch.stack([b['points'] for b in batch])  # [B, max_curves, 4, 2]
    author_batch = torch.stack([b['author_idx'] for b in batch])
    word_batch = torch.stack([b['word_idx'] for b in batch])
    letter_batch = torch.stack([b['letter_indices'] for b in batch])
    return {
        'points': points_batch,
        'author_idx': author_batch,
        'word_idx': word_batch,
        'letter_indices': letter_batch
    }



# ---------------------------
# Sanity check
# ---------------------------
if __name__ == "__main__":
    ROOT_DIR = "/home/tobi/PracaDyplomowa/data/word_bezier_dataset"
    dataset = DiscriminatorDataset(ROOT_DIR, max_points=500)

    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn_real)

    for batch in loader:
        print("Points:", batch['points'].shape)                 # [B, max_points, 2]
        print("Word idx:", batch['word_idx'].shape)            # [B]
        print("Author idx:", batch['author_idx'].shape)        # [B]
        print("Letter indices:", batch['letter_indices'].shape)  # [B, MAX_SEQ_LEN]
        break