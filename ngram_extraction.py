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
import tqdm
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
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel

def extract_ngrams(text, n):
    tokens = text.split()
    return [' '.join(gram) for gram in ngrams(tokens, n)]
    for sentence in text:
        tokens = sentence.split()
        ngrams_generated = ngrams(tokens, n)
        ngram_list.extend([' '.join(gram) for gram in ngrams_generated])
    return ngram_list

def run_ngram_experiment(name, n, data, original_text, sampled_text, n_samples=500, batch_size=32):
    torch.manual_seed(0)
    np.random.seed(0)

    results = []
    for idx in range(len(original_text)):
        original_ngrams = extract_ngrams(original_text[idx], n)
        sampled_ngrams = extract_ngrams(sampled_text[idx], n)

        results.append({
            "original": original_ngrams,
            "sampled": sampled_ngrams,
        })
        
    return results


if __name__ == '__main__':
    DEVICE = "cuda"

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default="squad")
    parser.add_argument('--data_file', type=str, default="data_text.json")
    parser.add_argument('--batch_size', type=int, default=10)
    parser.add_argument('--n_samples', type=int, default=200)
    parser.add_argument('--output_name', type=str, default="scale")
    parser.add_argument('--int8', action='store_true')
    parser.add_argument('--half', action='store_true')
    parser.add_argument('--do_top_k', action='store_true')
    parser.add_argument('--do_top_p', action='store_true')
    parser.add_argument('--base_model_name', type=str, default="gpt2-medium")
    args = parser.parse_args()
    
    with open(args.data_file, "r") as f:
        data = json.load(f)
        
    n_samples = args.n_samples
    batch_size = args.batch_size
    
    all_original_text = []
    all_sampled_text = []

    for batch in tqdm.tqdm(range(n_samples // batch_size)):
        original_text = data["original"][batch * batch_size:(batch + 1) * batch_size]
        sampled_text = data["sampled"][batch * batch_size:(batch + 1) * batch_size]

        all_original_text.extend(original_text)
        all_sampled_text.extend(sampled_text)
    
    START_DATE = datetime.datetime.now().strftime('%Y-%m-%d')
    START_TIME = datetime.datetime.now().strftime('%H-%M-%S-%f')
                
    precision_string = "int8" if args.int8 else ("fp16" if args.half else "fp32")
    sampling_string = "top_k" if args.do_top_k else ("top_p" if args.do_top_p else "temp")
    output_subfolder = f"{args.output_name}/" if args.output_name else ""
    base_model_name = args.base_model_name.replace('/', '_')
    
    SAVE_FOLDER = f"tmp_results/{output_subfolder}{base_model_name}-{sampling_string}/{START_DATE}-{START_TIME}-{precision_string}-{args.dataset}-{args.n_samples}"
    if not os.path.exists(SAVE_FOLDER):
        os.makedirs(SAVE_FOLDER)
    print(f"Saving results to absolute path: {os.path.abspath(SAVE_FOLDER)}")    
    
    
    # write args to file
    with open(os.path.join(SAVE_FOLDER, "args.json"), "w") as f:
        json.dump(args.__dict__, f, indent=4)
    
    output = []
    ngram_results = []
    for n in [1, 2, 3, 4]:
        output = run_ngram_experiment(f"ngram_{n}", n, data, all_original_text, all_sampled_text, n_samples=n_samples, batch_size=batch_size)
        ngram_results.append(output)

    with open(os.path.join(SAVE_FOLDER, "ngram_results.json"), "w", encoding="utf-8") as f:
        json.dump(ngram_results, f, indent=4)
    
    # move results folder from tmp_results/ to results/, making sure necessary directories exist
    new_folder = SAVE_FOLDER.replace("tmp_results", "results")
    if not os.path.exists(os.path.dirname(new_folder)):
        os.makedirs(os.path.dirname(new_folder))
    os.rename(SAVE_FOLDER, new_folder)