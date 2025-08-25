import os
import json
from torch.utils.data import Dataset
from typing import List
from transformers import AutoTokenizer

class AuthorChangeDataset(Dataset):
    def __init__(self, data_dir: str, tokenizer_name: str = 'bert-base-uncased', max_length: int = 128):
        self.data_dir = data_dir
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        self.samples = self._load_samples()

    def _load_samples(self):
        samples = []
        txt_files = [f for f in os.listdir(self.data_dir) if f.startswith('problem-') and f.endswith('.txt')]
        # Only use the first 300 problems (problem-1.txt to problem-300.txt)
        limited_files = []
        for f in txt_files:
            try:
                idx = int(f.split('-')[1].split('.')[0])
                if 1 <= idx <= 4200:
                    limited_files.append((idx, f))
            except Exception:
                continue
        # Sort by problem number
        limited_files.sort()
        for idx, txt_file in limited_files:
            txt_path = os.path.join(self.data_dir, txt_file)
            json_path = os.path.join(self.data_dir, f'truth-problem-{idx}.json')
            if not os.path.exists(json_path):
                continue
            with open(txt_path, encoding='utf-8') as f:
                sentences = [line.strip() for line in f if line.strip()]
            with open(json_path, encoding='utf-8') as f:
                truth = json.load(f)
            changes = truth['changes']
            assert len(sentences) == len(changes) + 1 , f"Mismatch in {txt_file} {len(sentences)} {len(changes) + 1}"
            for sent, label in zip(sentences, changes):
                samples.append((sent, label))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sent, label = self.samples[idx]
        encoding = self.tokenizer(
            sent,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = int(label)
        return item