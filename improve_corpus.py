from nltk.tokenize import sent_tokenize

new_sentences = []

for line in open("corpus.txt", encoding="utf-8"):
    for s in sent_tokenize(line):
        if 5 <= len(s.split()) <= 25:
            new_sentences.append(s.strip())

with open("corpus_final.txt", "w", encoding="utf-8") as f:
    for s in new_sentences:
        f.write(s + "\n")