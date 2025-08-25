import os
import torch

import json
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, AutoConfig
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
MAX_LENGTH = 64
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Dataset and DataLoader
train_dataset = AuthorChangeDataset(DATA_DIR, tokenizer_name=MODEL_NAME, max_length=MAX_LENGTH)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)


# Model with increased dropout
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
model.to(DEVICE)

# Optimizer and Scheduler with weight decay
optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

# Training loop

def predict_style_changes_for_file(model, tokenizer, file_path, max_length=256, device='cpu', batch_size=32):
    with open(file_path, encoding='utf-8') as f:
        sentences = [line.strip() for line in f if line.strip()]
    n = len(sentences) - 1
    changes = []
    model.eval()
    pairs = [sentences[i] for i in range(n)]
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch_sents = pairs[start:start+batch_size]
            inputs = tokenizer(
                batch_sents,
                truncation=True,
                padding='max_length',
                max_length=max_length,
                return_tensors='pt'
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            logits = model(**inputs).logits
            preds = torch.argmax(logits, dim=1).tolist()
            changes.extend(preds)
    return changes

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
        print(f"Epoch {epoch+1}: Loss={sum(losses)/len(losses):.4f}, Acc={acc:.4f}")

    # After final epoch, output predictions for each problem in temp_results/result_X.json
    print('Generating predictions for each problem...')
    os.makedirs('temp_results', exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    txt_files = [f for f in os.listdir(DATA_DIR) if f.startswith('problem-') and f.endswith('.txt')]
    for f in txt_files:
        try:
            idx = int(f.split('-')[1].split('.')[0])
            if 1 <= idx <= 4200:
                txt_path = os.path.join(DATA_DIR, f)
                preds = predict_style_changes_for_file(model, tokenizer, txt_path, max_length=MAX_LENGTH, device=DEVICE)
                out_path = os.path.join('temp_results', f'result_{idx}.json')
                with open(out_path, 'w', encoding='utf-8') as fout:
                    json.dump({'changes': preds}, fout)
        except Exception:
            continue
    print('Results written to temp_results/result_X.json')

def validate_exact_match():
    print("Validating predictions for exact match with ground truth...")
    data_dir = DATA_DIR
    results_dir = 'temp_results'
    passed, failed = [], []
    for idx in range(1, 4201):
        truth_path = os.path.join(data_dir, f'truth-problem-{idx}.json')
        pred_path = os.path.join(results_dir, f'result_{idx}.json')
        if not os.path.exists(truth_path) or not os.path.exists(pred_path):
            print(f"Missing files for problem {idx}")
            continue
        with open(truth_path, encoding='utf-8') as f:
            truth = json.load(f)['changes']
        with open(pred_path, encoding='utf-8') as f:
            pred = json.load(f)['changes']
        if truth == pred:
            passed.append(idx)
        else:
            failed.append(idx)
    print(f"Passed: {len(passed)} / 4200")

def Validate(model, tokenizer, validation_dir, max_length=128, device='cpu', batch_size=32):
    """
    Runs the model on all problem-*.txt files in the validation folder, writes predictions to temp_results/validation_result_X.json,
    and compares them to the ground truth.
    """
    print(f'Validating on {validation_dir}...')
    os.makedirs('temp_results', exist_ok=True)
    txt_files = [f for f in os.listdir(validation_dir) if f.startswith('problem-') and f.endswith('.txt')]
    passed, failed = [], []
    for f in txt_files:
        try:
            idx = int(f.split('-')[1].split('.')[0])
            txt_path = os.path.join(validation_dir, f)
            preds = predict_style_changes_for_file(model, tokenizer, txt_path, max_length=max_length, device=device, batch_size=batch_size)
            out_path = os.path.join('temp_results', f'validation_result_{idx}.json')
            with open(out_path, 'w', encoding='utf-8') as fout:
                json.dump({'changes': preds}, fout)
            # Compare to ground truth
            truth_path = os.path.join(validation_dir, f'truth-problem-{idx}.json')
            if os.path.exists(truth_path):
                with open(truth_path, encoding='utf-8') as fin:
                    truth = json.load(fin)['changes']
                if preds == truth:
                    passed.append(idx)
                else:
                    failed.append(idx)
        except Exception as e:
            print(f'Error processing {f}: {e}')
    print('Validation predictions written to temp_results/validation_result_X.json')
    print(f'Validation exact match: {len(passed)} / {len(txt_files)}')

if __name__ == '__main__':
    train()
    # Save model
    model.save_pretrained('author_change_model')
    print('Model saved to author_change_model/')
    # Validate on training set
    validate_exact_match()

    print("TRAINING VALIDATION")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    Validate(model, tokenizer, DATA_DIR, max_length=MAX_LENGTH, device=DEVICE)
    # Validate on validation set
    VAL_DATA_DIR = DATA_DIR.replace('train', 'validation') if 'train' in DATA_DIR else 'validation'
    if os.path.exists(VAL_DATA_DIR):
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        Validate(model, tokenizer, VAL_DATA_DIR, max_length=MAX_LENGTH, device=DEVICE)
