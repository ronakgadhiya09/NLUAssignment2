from wordcloud import WordCloud
import matplotlib.pyplot as plt

# read corpus
with open("corpus.txt", "r", encoding="utf-8") as f:
    sentences = [line.strip() for line in f if line.strip()]

# create tokens
tokens = [word for s in sentences for word in s.split()]

# join into single text
text = " ".join(tokens)

# generate word cloud
wc = WordCloud(width=800, height=400, background_color='white').generate(text)

# plot
plt.figure(figsize=(10, 5))
plt.imshow(wc)
plt.axis("off")
plt.title("Word Cloud of Corpus")

# ✅ save image
plt.savefig("wordcloud.png", dpi=300, bbox_inches='tight')

# plt.show()