from sentence_transformers import SentenceTransformer, util
import json
import glob
import os
from itertools import product

LIMIT_FILES = 100

def read_sentence_pairs_from_txt(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        sentences = [line.strip() for line in f if line.strip()]
    return [(sentences[i], sentences[i+1]) for i in range(len(sentences)-1)]

def get_changes_list_from_json(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get("changes", [])

def load_all_sentence_pairs(problem_files=None, directory="./easy/train/"):
    if problem_files is None:
        # Find all files matching problem-*.txt in the given directory
        pattern = os.path.join(directory, "problem-*.txt")
        problem_files = sorted(glob.glob(pattern))[:LIMIT_FILES]
    else:
        problem_files = problem_files[:LIMIT_FILES]
    all_pairs = []
    for fname in problem_files:
        pairs = read_sentence_pairs_from_txt(fname)
        all_pairs.extend(pairs)
    return all_pairs

def load_all_changes_lists(problem_files=None, directory="./easy/train/"):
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

models = ["all-mpnet-base-v2", "all-MiniLM-L6-v2", "multi-qa-mpnet-base-cos-v1"]

tolerances = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

results_by_model_tol = {}

for model_name, tol in product(models, tolerances):
    print(f"Evaluating model: {model_name} with tolerance: {tol}")
    model = SentenceTransformer(model_name)
    result = []
    for x in sentence_pairs:
        embedding1 = model.encode(x[0], convert_to_tensor=True)
        embedding2 = model.encode(x[1], convert_to_tensor=True)
        cosine_sim = util.pytorch_cos_sim(embedding1, embedding2).item()
        if cosine_sim < tol:
            result.append(1)
        else:
            result.append(0)
    differences = [int(pred != true) for pred, true in zip(result, labels)]
    num_differences = sum(differences) / len(labels)
    print(f"Model: {model_name}, Tolerance: {tol}, Number of different elements: {num_differences}")
    results_by_model_tol[(model_name, tol)] = num_differences


print("Summary of results:")
print("Model Name\tTolerance\tNum Differences")
for (model_name, tol), num_diffs in results_by_model_tol.items():
    print(f"{model_name}\t{tol}\t{num_diffs:.3f}")