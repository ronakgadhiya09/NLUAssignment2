from collections import Counter

with open("corpus.txt", "r", encoding="utf-8") as f:
    sentences = [line.strip() for line in f if line.strip()]

# number of documents (sentences)
num_docs = len(sentences)

# tokens
tokens = [word for s in sentences for word in s.split()]
num_tokens = len(tokens)

# vocabulary
vocab = set(tokens)
vocab_size = len(vocab)

print("Documents:", num_docs)
print("Tokens:", num_tokens)
print("Vocabulary Size:", vocab_size)