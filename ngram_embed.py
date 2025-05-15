import matplotlib.pyplot as plt
from gensim.models import Word2Vec
from gensim.models import KeyedVectors
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import nltk
import datasets
import transformers
import re
import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
import tqdm
from tqdm import tqdm
import random
from sklearn.metrics import roc_curve, precision_recall_curve, auc
import argparse
import datetime
import os
import json
import functools
from multiprocessing.pool import ThreadPool
import time
from run import perturb_texts
from nltk import ngrams
from nltk.tokenize import word_tokenize
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from transformers import AutoTokenizer, AutoModel


def get_vector(ngram, embedding_model):
    text = " ".join(ngram)
    if callable(embedding_model):
        vector = embedding_model(text)
    elif isinstance(embedding_model, tuple):
        raise ValueError("Use get_vectors_batch for transformer models.")
    else:
        words = text.split()
        vectors = [embedding_model[word] for word in words if word in embedding_model]
        if vectors:
            vector = np.mean(vectors, axis=0)
        else:
            dim = getattr(embedding_model, 'vector_size', 300)
            vector = np.zeros(dim)
    
    if np.any(np.isinf(vector)):
        print(f"Warning: 'inf' values found in the vector. Replacing with zeros.")
        vector = np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)
    return vector


def get_vectors_batch(ngrams, embedding_model, device="cpu"):
    if callable(embedding_model):
        vectors = [embedding_model(" ".join(ng)) for ng in ngrams]
        vectors = np.array(vectors)
    else:
        tokenizer, model = embedding_model
        model.eval()

        texts = [" ".join(ng) for ng in ngrams]
        inputs = tokenizer(texts, return_tensors='pt', padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                vectors = outputs.pooler_output
            else:
                vectors = outputs.last_hidden_state.mean(dim=1)

    if isinstance(vectors, torch.Tensor):
        vectors = vectors.detach().cpu().numpy()
        
    vectors[np.isinf(vectors)] = 0.0
    return vectors


def classify_with_svm(original_vectors, sampled_vectors, test_size=0.2, random_state=42):
    X = np.array(original_vectors + sampled_vectors)
    y = np.array([0] * len(original_vectors) + [1] * len(sampled_vectors))

    # Return the test indices as well
    train_idx, test_idx, y_train, y_test = train_test_split(
        np.arange(len(y)), y, test_size=test_size, random_state=random_state, stratify=y
    )

    X_train, X_test = X[train_idx], X[test_idx]

    clf = SVC(kernel='linear', probability=True, random_state=random_state)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_probs = clf.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Original", "Sampled"], output_dict=True)

    return {
        "predictions": y_pred,
        "probabilities": y_probs,
        "accuracy": accuracy,
        "classification_report": report,
        "model": clf,
        "y_test": y_test,
        "test_indices": test_idx
    }

def classify_with_nn(original_vectors, sampled_vectors, test_size=0.2, random_state=42, epochs=20, batch_size=32, hidden_size=64, device="cpu"):
    X = np.array(original_vectors + sampled_vectors, dtype=np.float32)
    y = np.array([0] * len(original_vectors) + [1] * len(sampled_vectors), dtype=np.int64)

    train_idx, test_idx, y_train, y_test = train_test_split(
        np.arange(len(y)), y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train, X_test = X[train_idx], X[test_idx]

    # converting to pytorch tensors
    X_train_tensor = torch.tensor(X_train).to(device)
    y_train_tensor = torch.tensor(y_train).to(device)
    X_test_tensor = torch.tensor(X_test).to(device)
    y_test_tensor = torch.tensor(y_test).to(device)

    input_dim = X.shape[1]

    class SimpleNN(nn.Module):
        def __init__(self, input_dim, hidden_size):
            super().__init__()
            self.model = nn.Sequential(
                nn.Linear(input_dim, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, 1),
                nn.Sigmoid()
            )

        def forward(self, x):
            return self.model(x)

    model = SimpleNN(input_dim, hidden_size).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    model.train()
    for epoch in range(epochs):
        permutation = torch.randperm(X_train_tensor.size(0))
        for i in range(0, X_train_tensor.size(0), batch_size):
            indices = permutation[i:i + batch_size]
            batch_x, batch_y = X_train_tensor[indices], y_train_tensor[indices].float()

            optimizer.zero_grad()
            outputs = model(batch_x).squeeze()
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        probs = model(X_test_tensor).squeeze()
        y_pred = (probs >= 0.5).long().cpu().numpy()
        y_probs = probs.cpu().numpy()
        y_true = y_test_tensor.cpu().numpy()

    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=["Original", "Sampled"], output_dict=True)

    return {
        "predictions": y_pred,
        "probabilities": y_probs,
        "accuracy": accuracy,
        "classification_report": report,
        "model": model,
        "y_test": y_true,
        "test_indices": test_idx
    }

def roberta_get_vector(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).squeeze().numpy()


def aggregate_ngrams_to_vector(ngram_list, embedding_model):
    if isinstance(embedding_model, tuple) and hasattr(embedding_model[1], 'config'):
        vectors = get_vectors_batch(ngram_list, embedding_model)
    else:
        vectors = [get_vector(ng, embedding_model) for ng in ngram_list if valid_ngram_embedding(ng, embedding_model)]

    if isinstance(vectors, list):
        is_empty = len(vectors) == 0
    else:
        is_empty = vectors.size == 0

    if is_empty:
        if isinstance(embedding_model, tuple) and hasattr(embedding_model[1], 'config'):
            dim = embedding_model[1].config.hidden_size
        elif hasattr(embedding_model, 'vector_size'):
            dim = embedding_model.vector_size
        else:
            raise ValueError("Cannot determine embedding dimension from model")
        return np.zeros(dim)

    return np.mean(vectors, axis=0)

def valid_ngram_embedding(ngram, embedding_model):
    if isinstance(embedding_model, tuple):
        return True
    try:
        return all(token in embedding_model.key_to_index for token in ngram)
    except AttributeError:
        return True


if __name__ == '__main__':
    DEVICE = "cuda"

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default="xsum")
    parser.add_argument('--data_file', type=str, default="data_text.json")
    parser.add_argument('--classifier', type=str, default="svm")
    parser.add_argument('--ngram_file', type=str)
    parser.add_argument('--base_model_name', type=str, default="gpt2-medium")
    parser.add_argument('--scoring_model_name', type=str, default="")
    parser.add_argument('--mask_filling_model_name', type=str, default="t5-large")
    parser.add_argument('--batch_size', type=int, default=10)
    parser.add_argument('--chunk_size', type=int, default=10)
    parser.add_argument('--int8', action='store_true')
    parser.add_argument('--half', action='store_true')
    parser.add_argument('--do_top_k', action='store_true')
    parser.add_argument('--do_top_p', action='store_true')
    parser.add_argument('--span_length', type=int, default=2)
    parser.add_argument('--n_samples', type=int, default=200)
    parser.add_argument('--output_name', type=str, default="scale")
    parser.add_argument('--baselines_only', action='store_true')
    parser.add_argument('--skip_baselines', action='store_true')
    parser.add_argument('--cache_dir', type=str, default="temp")
    parser.add_argument('--encoder', type=str, default="word2vec")
    args = parser.parse_args()
    
    try:
        nltk.data.find('/home/jupyter-jbv226/DetectLLM/nltk_data/tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', download_dir='/home/jupyter-jbv226/DetectLLM/nltk_data')

    try:
        nltk.data.find('/home/jupyter-jbv226/DetectLLM/nltk_data/tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab', download_dir='/home/jupyter-jbv226/DetectLLM/nltk_data')

    nltk.data.path.append('/home/jupyter-jbv226/DetectLLM/nltk_data')
    
    with open(args.data_file, "r") as f:
        data = json.load(f)

        
    START_DATE = datetime.datetime.now().strftime('%Y-%m-%d')
    START_TIME = datetime.datetime.now().strftime('%H-%M-%S-%f')
    
    encoder = args.encoder
    
    if encoder == "word2vec":
        embedding_model = KeyedVectors.load_word2vec_format('GoogleNews-vectors-negative300.bin', binary=True)
    elif encoder == "roberta":
        tokenizer = AutoTokenizer.from_pretrained("roberta-base")
        model = AutoModel.from_pretrained("roberta-base")
        embedding_model = lambda text: roberta_get_vector(text, tokenizer, model)
    elif encoder == "distilbert":
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        model = AutoModel.from_pretrained("distilbert-base-uncased")
        embedding_model = (tokenizer, model)
        
    precision_string = "int8" if args.int8 else ("fp16" if args.half else "fp32")
    sampling_string = "top_k" if args.do_top_k else ("top_p" if args.do_top_p else "temp")
    output_subfolder = f"{args.output_name}/" if args.output_name else ""
    base_model_name = args.base_model_name.replace('/', '_')
    
    SAVE_FOLDER = f"tmp_results/{output_subfolder}{base_model_name}-{sampling_string}/{START_DATE}-{START_TIME}-{precision_string}-{args.dataset}-{args.n_samples}"
    os.makedirs(SAVE_FOLDER, exist_ok=True)
    print(f"Saving results to absolute path: {os.path.abspath(SAVE_FOLDER)}")    
    
    with open(args.ngram_file, "r") as f:
        ngram_results = json.load(f)

    # write args to file
    with open(os.path.join(SAVE_FOLDER, "args.json"), "w") as f:
        json.dump(args.__dict__, f, indent=4)

    n_samples = args.n_samples
    batch_size = args.batch_size
    
    all_original_ngrams_per_passage = []
    all_sampled_ngrams_per_passage = []
    
    for batch in ngram_results:
        for entry in batch:
            orig_ngrams_passage = []
            samp_ngrams_passage = []
            for n in [1,2,3,4]:
                orig_ngrams_passage.extend([tuple(s.split()) for s in entry["original"] if len(s.split()) == n])
                samp_ngrams_passage.extend([tuple(s.split()) for s in entry["sampled"] if len(s.split()) == n])

            all_original_ngrams_per_passage.append(orig_ngrams_passage)
            all_sampled_ngrams_per_passage.append(samp_ngrams_passage)
            
    original_vectors = [
        aggregate_ngrams_to_vector(ngrams, embedding_model)
        for ngrams in tqdm(all_original_ngrams_per_passage, desc="Encoding original n-gram passages")
    ]

    sampled_vectors = [
        aggregate_ngrams_to_vector(ngrams, embedding_model)
        for ngrams in tqdm(all_sampled_ngrams_per_passage, desc="Encoding sampled n-gram passages")
    ]
            
    classifier = args.classifier
    if classifier == "svm":
        classifier_results = classify_with_svm(original_vectors, sampled_vectors)
        print("Finished classifying with SVM")
    elif classifier == "small_nn":
        classifier_results = classify_with_nn(original_vectors, sampled_vectors)
        print("Finished classifying with NN")

    y_test = classifier_results["y_test"]
    probs = classifier_results["probabilities"]
    preds = classifier_results["predictions"]
    test_indices = classifier_results["test_indices"]

    # handle multi-dim probabilities for ROC curve if needed
    if probs.ndim > 1:
        probs = probs[:, 1]

    # add a max+1 probability for ROC curve calculation
    probs_with_extra = np.append(probs, probs.max() + 1)
    
    fpr, tpr, thresholds = roc_curve(y_test.tolist() + [0], probs_with_extra)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.title('Receiver Operating Characteristic')
    plt.plot(fpr, tpr, 'b', label='AUC = %0.2f' % roc_auc)
    plt.plot([0, 1], [0, 1], 'r--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right')

    plt.savefig(os.path.join(SAVE_FOLDER, "roc_curve.png"))
    plt.close()

    print(f"Accuracy: {classifier_results['accuracy']:.2f}")
    print(classifier_results["classification_report"])

    result_to_save = {
        "predictions": preds.tolist(),
        "probabilities": probs.tolist(),
        "accuracy": classifier_results["accuracy"],
        "classification_report": classifier_results["classification_report"],
        "y_test": y_test.tolist()
    }
    results_file = os.path.join(SAVE_FOLDER, "classification_results.json")

    all_ngrams = all_original_ngrams_per_passage + all_sampled_ngrams_per_passage

    for i, idx in enumerate(test_indices):
        if preds[i] != y_test[i]:
            ngrams = all_ngrams[idx]
            first_ngram = ngrams[:3]
            print(f"First n-gram: {first_ngram}")
            print(f"Predicted: {preds[i]} | Actual: {y_test[i]}")
            print("-" * 80)

    if os.path.exists(results_file):
        with open(results_file, "r") as f:
            all_results = json.load(f)
    else:
        all_results = []
        
    all_results.append(result_to_save)
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=4)
        
    # move results folder from tmp_results/ to results/
    new_folder = SAVE_FOLDER.replace("tmp_results", "results")
    
    os.makedirs(os.path.dirname(new_folder), exist_ok=True)
    os.rename(SAVE_FOLDER, new_folder)