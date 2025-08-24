
import os
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
from dataset import AuthorChangeDataset
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

# Config
DATA_DIR = 'easy/train'
MODEL_NAME = 'bert-base-uncased'
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
MAX_LENGTH = 128
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Dataset and DataLoader
train_dataset = AuthorChangeDataset(DATA_DIR, tokenizer_name=MODEL_NAME, max_length=MAX_LENGTH)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# Model
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
model.to(DEVICE)

# Optimizer and Scheduler
optimizer = AdamW(model.parameters(), lr=LR)
total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

# Training loop
def train():
    model.train()
    for epoch in range(EPOCHS):
        losses = []
        all_preds, all_labels = [], []
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            logits = outputs.logits
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(loss.item())
            preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
            labels = batch['labels'].detach().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels)
        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds)
        print(f"Epoch {epoch+1}: Loss={sum(losses)/len(losses):.4f}, Acc={acc:.4f}, F1={f1:.4f}")

    # After final epoch, output predictions for each problem in temp_results/result_X.json
    print('Generating predictions for each problem...')
    model.eval()
    from collections import defaultdict
    import json
    os.makedirs('temp_results', exist_ok=True)
    # Build mapping: problem_idx -> list of (sentence, pred)
    # Re-load the data to get per-problem grouping
    from dataset import AuthorChangeDataset
    dataset = AuthorChangeDataset(DATA_DIR, tokenizer_name=MODEL_NAME, max_length=MAX_LENGTH)
    # Get mapping from problem idx to sentence indices
    problem_map = defaultdict(list)
    txt_files = [f for f in os.listdir(DATA_DIR) if f.startswith('problem-') and f.endswith('.txt')]
    for f in txt_files:
        try:
            idx = int(f.split('-')[1].split('.')[0])
            if 1 <= idx <= 100:
                problem_map[idx] = []
        except Exception:
            continue
    # Now, for each sample in dataset.samples, assign to problem
    sample_idx = 0
    for f in txt_files:
        try:
            idx = int(f.split('-')[1].split('.')[0])
            if 1 <= idx <= 100:
                txt_path = os.path.join(DATA_DIR, f)
                with open(txt_path, encoding='utf-8') as fin:
                    sentences = [line.strip() for line in fin if line.strip()]
                # Each problem has len(sentences)-1 predictions (one per change label)
                for _ in range(len(sentences)-1):
                    problem_map[idx].append(sample_idx)
                    sample_idx += 1
        except Exception:
            continue
    # Now, get predictions for all samples
    all_preds = []
    with torch.no_grad():
        for i in range(len(dataset)):
            item = dataset[i]
            input_dict = {k: v.unsqueeze(0).to(DEVICE) for k, v in item.items() if k != 'labels'}
            logits = model(**input_dict).logits
            pred = torch.argmax(logits, dim=1).item()
            all_preds.append(pred)
    # Write results per problem
    for idx in sorted(problem_map.keys()):
        indices = problem_map[idx]
        preds = [int(all_preds[i]) for i in indices]
        out_path = os.path.join('temp_results', f'result_{idx}.json')
        with open(out_path, 'w', encoding='utf-8') as fout:
            json.dump({'changes': preds}, fout)
    print('Results written to temp_results/result_X.json')

if __name__ == '__main__':
    train()
    # Save model
    model.save_pretrained('author_change_model')
    print('Model saved to author_change_model/')
