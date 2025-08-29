import torch
import warnings
import logging
logging.disable(logging.WARNING)
warnings.filterwarnings("ignore")
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import BertTokenizer, BertModel
from sklearn.metrics import accuracy_score
import json
import glob
import os
 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

warnings.filterwarnings("ignore", message=".*overflowing tokens are not returned.*")
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
bert_model = BertModel.from_pretrained('bert-base-uncased')

LIMIT_FILES = 4200

def read_sentence_pairs_from_txt(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        sentences = [line.strip() for line in f if line.strip()]
    return [(sentences[i], sentences[i+1]) for i in range(len(sentences)-1)]

def get_changes_list_from_json(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get("changes", [])

def load_all_sentence_pairs(problem_files=None, directory="./hard/train/"):
    if problem_files is None:
        pattern = os.path.join(directory, "problem-*.txt")
        problem_files = sorted(glob.glob(pattern))[:LIMIT_FILES]
    else:
        problem_files = problem_files[:LIMIT_FILES]
    all_pairs = []
    for fname in problem_files:
        pairs = read_sentence_pairs_from_txt(fname)
        all_pairs.extend(pairs)
    return all_pairs

def load_all_changes_lists(problem_files=None, directory="./hard/train/"):
    if problem_files is None:
        pattern = os.path.join(directory, "truth-problem-*.json")
        problem_files = sorted(glob.glob(pattern))[:LIMIT_FILES]
    else:
        problem_files = problem_files[:LIMIT_FILES]
    all_changes = []
    for fname in problem_files:
        changes = get_changes_list_from_json(fname)
        all_changes.extend(changes)
    return all_changes

sentence_pairs = load_all_sentence_pairs()
labels = load_all_changes_lists()
print("DONE LOADING")
class SentencePairDataset(Dataset):
    def __init__(self, sentence_pairs, labels, tokenizer, max_len=128):
        self.pairs = sentence_pairs
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
 
    def __len__(self):
        return len(self.pairs)
 
    def __getitem__(self, idx):
        s1, s2 = self.pairs[idx]
        encoding = self.tokenizer(
            s1, s2,
            padding='max_length',
            truncation=True,
            max_length=self.max_len,
            return_tensors='pt',
            return_overflowing_tokens=False
        )
        encoding = {k: v.squeeze(0) for k, v in encoding.items()}
        label = torch.tensor(self.labels[idx], dtype=torch.float)
        return encoding, label
 
# Classifier model using CLS token
class BERTSentencePairClassifier(nn.Module):
    def __init__(self, bert_model):
        super().__init__()
        self.bert = bert_model
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
 
    def forward(self, input_ids, attention_mask, token_type_ids):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        cls_output = outputs.pooler_output  # [CLS] token output
        return self.classifier(self.dropout(cls_output)).squeeze(-1)
 
# Create dataset and dataloaders
dataset = SentencePairDataset(sentence_pairs, labels, tokenizer)
train_size = int(0.75 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
 
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=2)
 
# Initialize model
model = BERTSentencePairClassifier(bert_model).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
criterion = nn.BCELoss()
 
# Training function
def train_epoch(model, dataloader):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []
 
    for batch in dataloader:
        inputs, labels = batch
        inputs = {k: v.to(device) for k, v in inputs.items()}
        labels = labels.to(device)
 
        optimizer.zero_grad()
        outputs = model(**inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
 
        total_loss += loss.item()
        all_preds.extend((outputs > 0.5).int().cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
 
    acc = accuracy_score(all_labels, all_preds)
    return total_loss / len(dataloader), acc
 
# Evaluation function
def eval_model(model, dataloader):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
 
    with torch.no_grad():
        for batch in dataloader:
            inputs, labels = batch
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)
 
            outputs = model(**inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
 
            all_preds.extend((outputs > 0.5).int().cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
 
    acc = accuracy_score(all_labels, all_preds)
    return total_loss / len(dataloader), acc
 
# Train the model
epochs = 5
for epoch in range(epochs):
    print(f"Start Epoch {epoch+1}")
    train_loss, train_acc = train_epoch(model, train_loader)
    val_loss, val_acc = eval_model(model, val_loader)
    print(f"Epoch {epoch+1}/{epochs}")
    print(f"  Train Loss: {train_loss:.4f}, Accuracy: {train_acc:.2f}")
    print(f"  Val   Loss: {val_loss:.4f}, Accuracy: {val_acc:.2f}")

val_sentence_pairs = load_all_sentence_pairs(directory="./hard/validation/")
val_labels = load_all_changes_lists(directory="./hard/validation/")

val_dataset_full = SentencePairDataset(val_sentence_pairs, val_labels, tokenizer)
val_loader_full = DataLoader(val_dataset_full, batch_size=2)

model.eval()
results = []
with torch.no_grad():
    for batch in val_loader_full:
        inputs, _ = batch
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model(**inputs)
        results.extend(outputs.cpu().numpy().tolist())
predicted_labels = [int(r > 0.5) for r in results]
differences = [int(pred != true) for pred, true in zip(predicted_labels, val_labels)]
num_differences = sum(differences)
print(f"Number of different elements: {num_differences}")
print(len(results))
print(len(val_labels))

if True:
    save_path = "bert_classifier.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'tokenizer': tokenizer.name_or_path
    }, save_path)
    print(f"Model saved to {save_path}")