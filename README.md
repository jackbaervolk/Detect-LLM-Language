# Ngram-Based Analyses of AI-Generated vs. Human Text

## Instructions

First, install the Python dependencies:

    python3 -m venv env
    source env/bin/activate
    pip install -r requirements.txt

Second, run run.py with any of the scripts (or just individual commands) in `paper_scripts/` to create the dataset.

    Example:
    python run.py
        --output_name scale 
        --base_model_name gpt2
        --n_samples 312
        --dataset squad 
        --dataset_key context

Third, run ngram_extraction.py, passing these same commands just ensures it saves to the same SAVE_FOLDER
  
    Example:
    python ngram_extraction.py
      --output_name scale
      --base_model_name gpt2
      --n_samples 312
      --dataset squad
    
Forth, run ngram_embed, with the same commands while also specifying

**Note: Word2Vec was loaded with 'GoogleNews-vectors-negative300.bin' which is not provided in this directory**

    Example:
    python ngram_embed.py
      --output_name scale
      --base_model_name gpt2
      --n_samples 312
      --dataset squad
      --encoder word2vec
      --classifier svm
      --ngram_file path/to/file (produced from ngram_extraction.py)
    
**Note: Intermediate results are saved in `tmp_results/`. If your experiment completes successfully, the results will be moved into the `results/` directory.**