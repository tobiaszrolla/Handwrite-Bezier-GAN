import os
import glob
import torch
from torch.utils.data import Dataset
import numpy as np

MAX_SEQ_LEN = 30
MAX_CURVE_POINTS = 800

class BaseDataset(Dataset):
    def __init__(self, root_dir, max_letter_seq_len=MAX_SEQ_LEN):
        self.files = glob.glob(os.path.join(root_dir, '**/*.npz'), recursive=True)
        self.max_letter_seq_len = max_letter_seq_len

        self.words, self.authors = self._collect_words_authors()
        self.word2idx = {w: i for i, w in enumerate(sorted(self.words))}
        self.author2idx = {a: i for i, a in enumerate(sorted(self.authors))}
        self.alphabet = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
        self.letter2idx = {l: i for i, l in enumerate(self.alphabet)}

    def _collect_words_authors(self):
        words, authors = set(), set()
        for f in self.files:
            word, author = self.extract_word_author(f)
            words.add(word)
            authors.add(author)
        return words, authors

    def extract_word_author(self, fpath):
        author = os.path.basename(os.path.dirname(fpath))
        base = os.path.splitext(os.path.basename(fpath))[0]
        last_dash = base.rfind("-")
        word = base[last_dash+1:]
        return word.upper(), author

    def get_letter_indices(self, word, author_letters=None):
        indices = [self.letter2idx.get(l, 0) for l in word.upper()]
        if len(indices) < self.max_letter_seq_len:
            indices += [0] * (self.max_letter_seq_len - len(indices))
        else:
            indices = indices[:self.max_letter_seq_len]
        return torch.tensor(indices, dtype=torch.long)
