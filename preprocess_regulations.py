# =========================
# STEP 0: Install (run once)
# =========================
# pip install pdfplumber nltk

import pdfplumber
import re
import nltk
from nltk.tokenize import sent_tokenize

nltk.download('punkt')

# =========================
# STEP 1: Extract raw text
# =========================
pdf_path = "1_Academic_Regulations_Final_03_09_2019.pdf"

raw_text = ""
with pdfplumber.open(pdf_path) as pdf:
    for page in pdf.pages:
        text = page.extract_text()
        if text:
            raw_text += text + "\n"

with open("raw_text.txt", "w", encoding="utf-8") as f:
    f.write(raw_text)

# =========================
# STEP 2: Basic cleaning
# =========================
text = raw_text.lower()

# remove section numbers like 1. , 4.1.2
text = re.sub(r'\b\d+(\.\d+)*\b', ' ', text)

# remove special symbols
text = re.sub(r'[●•]', ' ', text)

# remove unwanted characters but keep periods
text = re.sub(r'[^a-z.\s]', ' ', text)

# remove single letters (like m e l x)
text = re.sub(r'\b[a-z]\b', ' ', text)

# normalize spaces
text = re.sub(r'\s+', ' ', text)

# =========================
# STEP 3: Remove noisy lines
# =========================
def is_noise(line):
    if len(line.split()) < 5:
        return True
    noise_keywords = [
        "table", "course code", "s n", "l t p",
        "credit requirements", "departmental code"
    ]
    return any(k in line for k in noise_keywords)

lines = text.split(".")
clean_lines = []

for line in lines:
    line = line.strip()
    if not is_noise(line):
        clean_lines.append(line)

text = ". ".join(clean_lines)

# =========================
# STEP 4: Fix repeated garbage tokens
# =========================
text = re.sub(r'\b(\w+)\s+\1\s+\1\b', r'\1', text)

# =========================
# STEP 5: Sentence tokenization
# =========================
sentences = sent_tokenize(text)

# =========================
# STEP 6: Final filtering
# =========================
final_sentences = []

for s in sentences:
    words = s.split()
    
    # keep meaningful sentences only
    if 5 <= len(words) <= 25:
        final_sentences.append(s.strip())

# =========================
# STEP 7: Save corpus
# =========================
with open("corpus.txt", "w", encoding="utf-8") as f:
    for s in final_sentences:
        f.write(s + "\n")

# =========================
# STEP 8: Basic stats
# =========================
num_sentences = len(final_sentences)
num_tokens = sum(len(s.split()) for s in final_sentences)
vocab = set(word for s in final_sentences for word in s.split())

print("Corpus Stats:")
print("Sentences:", num_sentences)
print("Tokens:", num_tokens)
print("Vocabulary size:", len(vocab))