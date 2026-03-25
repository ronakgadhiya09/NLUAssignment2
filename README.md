# NLP Assignment 2

This repository contains the two training scripts for the NLP assignment:

- `problem1.py`: Word2Vec models trained on the IIT Jodhpur corpus.
- `problem2.py`: Character-level name generation models (vanilla RNN, Bi-LSTM, attention).

The scripts share the same dependency set and assume that `corpus.txt` (for problem 1)
and `names.txt` (for problem 2) are present in the repository root.

## Setup

1. **Create an isolated environment** (e.g., using `python -m venv .venv`).
2. **Activate** the environment (`source .venv/bin/activate` on Linux/macOS).
3. **Install dependencies**:
   ```sh
   pip install -r requirements.txt
   ```
   The `requirements.txt` file already lists all packages referenced by `problem1.py`,
   `problem2.py`, and the preprocessing helpers (`pdfplumber`, `nltk`, `numpy`, `torch`,
   `matplotlib`, `scikit-learn`, `gensim`, `wordcloud`, etc.). The scripts call `nltk.download`
   at runtime, so no additional manual downloads are necessary.

## Preparing the Corpus (optional but recommended for problem 1)

1. Ensure the source PDF `1_Academic_Regulations_Final_03_09_2019.pdf` is in the root.
2. Run the preprocessing pipeline to extract, clean, and split the regulations into sentences:
   ```sh
   python preprocess_regulations.py
   ```
   This writes `raw_text.txt`, performs several cleaning passes, tokenizes sentences,
   and saves the filtered sentences as `corpus.txt`.
3. (Optional) Run `python improve_corpus.py` to further trim sentence length to 5–25 words
   and re-save the filtered output as `corpus_final.txt` (use `corpus.txt` if you prefer).

## Running Problem 1 (Word2Vec pipeline)

1. Make sure the prepared `corpus.txt` is in the repository root before starting.
2. Run the training script:
   ```sh
   python problem1.py
   ```
   The script builds the dataset, trains multiple CBOW and Skip-gram variants, saves checkpoints
   to `outputs/`, logs loss curves, visualizes embeddings (`outputs/viz_*.png`), and compares with
   Gensim’s Word2Vec. The run also outputs vocabulary pickle files and evaluation JSON.
3. If you need to resume without retraining, change the `retrain` flag inside `problem1.py`’s
   `__main__` block to `False` (or call `run_pipeline(..., retrain=False)` manually).

## Running Problem 2 (Character-level name generator)

1. Keep `names.txt` next to `problem2.py` (the file provides the training names).
2. Execute the script:
   ```sh
   python problem2.py
   ```
   This trains all three architectures from scratch, logs progress, and stores outputs in `outputs_p2/`.
