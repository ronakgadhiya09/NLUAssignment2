"""
=============================================================================
  Word2Vec from Scratch — IIT Jodhpur Corpus  (v2 — improved preprocessing)
  Assignment 2 | NLP Course
  Key fixes in v2:
    • Aggressive stopword removal (NLTK + custom domain stopwords)
    • Min token length filter (removes single-char garbage)
    • Frequency-cap subsampling threshold lowered
    • Higher min_count to remove rare noise
    • Improved wordcloud (stopword-filtered tokens, plasma colormap)
    • "exam" → "examination" alias added for probe words
=============================================================================
"""

# ── 0. DEPENDENCIES ──────────────────────────────────────────────────────────
# Colab setup cell — run once:
#   !pip install gensim scikit-learn wordcloud tqdm
#   import nltk; nltk.download('stopwords')

import os, re, json, time, pickle, random, math
from pathlib import Path
from collections import Counter
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

try:
    from nltk.corpus import stopwords as nltk_sw
    import nltk
    nltk.download("stopwords", quiet=True)
    NLTK_STOPWORDS = set(nltk_sw.words("english"))
except Exception:
    NLTK_STOPWORDS = set()
    print("[WARN] NLTK stopwords unavailable — using fallback list only.")

try:
    from gensim.models import Word2Vec as GensimW2V
    GENSIM_AVAILABLE = True
except ImportError:
    GENSIM_AVAILABLE = False

try:
    from wordcloud import WordCloud, STOPWORDS as WC_STOPWORDS
    WC_AVAILABLE = True
except ImportError:
    WC_AVAILABLE = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Device: {DEVICE}")

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ── 1. STOPWORD LIST ─────────────────────────────────────────────────────────

# Domain-specific noise: frequent in IIT docs but carry zero semantic signal
_DOMAIN_NOISE = {
    "shall", "may", "also", "one", "two", "per", "etc", "ie", "eg",
    "within", "without", "upon", "hence", "thus", "thereof", "therein",
    "http", "www", "iitj", "co",
    "iit", "jodhpur", "technology",
}

def build_stopword_set() -> set:
    sw = set(NLTK_STOPWORDS)    # ~180 standard English stopwords
    sw |= _DOMAIN_NOISE
    return sw

STOPWORDS: set = build_stopword_set()


# ── 2. CONFIGURATION ─────────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    model_type:  str
    embed_dim:   int   = 100
    window_size: int   = 5
    neg_samples: int   = 5
    min_count:   int   = 3        # raised: removes more rare noise words
    epochs:      int   = 15       # more epochs now that data is cleaner
    batch_size:  int   = 512
    lr:          float = 0.001
    subsample_t: float = 1e-4     # lower threshold → aggressively drop freq words
    tag:         str   = ""

    def __post_init__(self):
        if not self.tag:
            self.tag = (f"{self.model_type}_d{self.embed_dim}"
                        f"_w{self.window_size}_n{self.neg_samples}")


EXPERIMENT_CONFIGS: List[ModelConfig] = [
    # ── CBOW ──
    ModelConfig("cbow",     embed_dim=50,  window_size=2, neg_samples=5,  epochs=15, tag="cbow_d50_w2_n5"),
    ModelConfig("cbow",     embed_dim=100, window_size=5, neg_samples=5,  epochs=15, tag="cbow_d100_w5_n5"),
    ModelConfig("cbow",     embed_dim=100, window_size=5, neg_samples=10, epochs=15, tag="cbow_d100_w5_n10"),
    # ── Skip-gram ──
    ModelConfig("skipgram", embed_dim=50,  window_size=2, neg_samples=5,  epochs=15, tag="sg_d50_w2_n5"),
    ModelConfig("skipgram", embed_dim=100, window_size=5, neg_samples=5,  epochs=15, tag="sg_d100_w5_n5"),
    ModelConfig("skipgram", embed_dim=100, window_size=5, neg_samples=10, epochs=15, tag="sg_d100_w5_n10"),
]


# ── 3. VOCABULARY ─────────────────────────────────────────────────────────────

class Vocabulary:
    PAD, UNK = "<PAD>", "<UNK>"

    def __init__(self, min_count: int = 3, subsample_t: float = 1e-4):
        self.min_count   = min_count
        self.subsample_t = subsample_t
        self.word2idx:       Dict[str, int]   = {}
        self.idx2word:       Dict[int, str]   = {}
        self.word_freq:      Dict[str, int]   = {}
        self.subsample_probs: Dict[str, float] = {}
        self._noise_dist: Optional[np.ndarray] = None

    def build(self, sentences: List[List[str]]) -> "Vocabulary":
        counter     = Counter(w for sent in sentences for w in sent)
        vocab_words = [w for w, c in counter.items() if c >= self.min_count]
        self.word_freq = {w: counter[w] for w in vocab_words}

        special   = [self.PAD, self.UNK]
        all_words = special + sorted(vocab_words)
        self.word2idx = {w: i for i, w in enumerate(all_words)}
        self.idx2word = {i: w for w, i in self.word2idx.items()}

        total = sum(self.word_freq.values())
        self.subsample_probs = {
            w: max(0.0, 1.0 - math.sqrt(self.subsample_t / (c / total)))
            for w, c in self.word_freq.items()
        }

        freqs = np.array([
            self.word_freq.get(self.idx2word[i], 0) ** 0.75
            for i in range(len(self.word2idx))
        ], dtype=np.float64)
        freqs[:2] = 0   # never sample PAD / UNK as negatives
        self._noise_dist = freqs / freqs.sum()
        return self

    def __len__(self) -> int:
        return len(self.word2idx)

    def encode(self, word: str) -> int:
        return self.word2idx.get(word, self.word2idx[self.UNK])

    def decode(self, idx: int) -> str:
        return self.idx2word.get(idx, self.UNK)

    def negative_sample(self, k: int, exclude: set) -> List[int]:
        samples = []
        while len(samples) < k:
            cands = np.random.choice(len(self), size=k * 3, p=self._noise_dist)
            for c in cands:
                if c not in exclude and len(samples) < k:
                    samples.append(int(c))
        return samples

    def should_subsample(self, word: str) -> bool:
        return random.random() < self.subsample_probs.get(word, 0.0)

    def show_top_words(self, n: int = 30):
        top = sorted(self.word_freq.items(), key=lambda x: -x[1])[:n]
        print(f"\n  Top-{n} words after stopword removal + min_count filter:")
        for i, (w, c) in enumerate(top, 1):
            print(f"    {i:3d}. {w:20s}  freq={c:6d}")


# ── 4. CORPUS ─────────────────────────────────────────────────────────────────

class Corpus:
    """
    Loads corpus.txt → two views:
      raw_sentences      — lower-cased + alpha-only (no stopword removal)
      filtered_sentences — raw_sentences with stopwords removed  ← used for training
    """

    def __init__(self, path: str = "corpus.txt",
                 stopwords: set = STOPWORDS,
                 min_token_len: int = 3):
        self.path          = path
        self.stopwords     = stopwords
        self.min_token_len = min_token_len
        self.raw_sentences:      List[List[str]] = []
        self.filtered_sentences: List[List[str]] = []
        self._load()

    def _clean(self, line: str) -> Tuple[List[str], List[str]]:
        line = line.lower()
        line = re.sub(r"http\S+|www\.\S+", " ", line)
        line = re.sub(r"[^a-z\s]", " ", line)
        line = re.sub(r"\s{2,}", " ", line).strip()
        tokens   = [t for t in line.split() if len(t) >= self.min_token_len]
        filtered = [t for t in tokens if t not in self.stopwords]
        return tokens, filtered

    def _load(self):
        with open(self.path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                raw, fil = self._clean(line)
                if len(raw) > 1:
                    self.raw_sentences.append(raw)
                if len(fil) > 1:
                    self.filtered_sentences.append(fil)
        print(f"[Corpus] {len(self.raw_sentences):,} sentences loaded")
        print(f"         Raw tokens      : {self._tok(self.raw_sentences):,}")
        print(f"         Filtered tokens : {self._tok(self.filtered_sentences):,}  "
              "(after stopword removal)")

    @staticmethod
    def _tok(sents): return sum(len(s) for s in sents)

    @property
    def total_tokens(self):          return self._tok(self.raw_sentences)
    @property
    def filtered_tokens(self):       return self._tok(self.filtered_sentences)
    @property
    def raw_vocab_size(self):        return len({w for s in self.raw_sentences for w in s})
    @property
    def filtered_vocab_size(self):   return len({w for s in self.filtered_sentences for w in s})

    def print_stats(self, vocab: "Vocabulary"):
        print("\n" + "=" * 60)
        print("  DATASET STATISTICS")
        print("=" * 60)
        print(f"  Total sentences            : {len(self.raw_sentences):>10,}")
        print(f"  Total tokens (raw)         : {self.total_tokens:>10,}")
        print(f"  Total tokens (filtered)    : {self.filtered_tokens:>10,}")
        print(f"  Vocabulary (raw)           : {self.raw_vocab_size:>10,}")
        print(f"  Vocabulary (filtered)      : {self.filtered_vocab_size:>10,}")
        print(f"  Vocabulary (min_count≥{vocab.min_count})  : {len(vocab):>10,}")
        print("=" * 60)
        vocab.show_top_words(20)

    def plot_wordcloud(self, save_path: str = "outputs/wordcloud.png"):
        """
        Wordcloud from filtered_sentences (stopwords already removed),
        with an extra pass through WordCloud's own STOPWORDS set.
        """
        if not WC_AVAILABLE:
            print("[WARN] wordcloud library not available.")
            return

        freq    = Counter(w for s in self.filtered_sentences for w in s)
        extra   = set(WC_STOPWORDS) | self.stopwords

        wc = WordCloud(
            width=900, height=450,
            background_color="white",
            colormap="plasma",
            stopwords=extra,
            max_words=200,
            collocations=False,
            min_font_size=8,
        ).generate_from_frequencies(freq)

        fig, ax = plt.subplots(figsize=(13, 6))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title("Word Cloud — IIT Jodhpur Corpus (stopwords removed)",
                     fontsize=13, fontweight="bold", pad=12)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"[WordCloud] Saved → {save_path}")

    def get_sentences(self, vocab: "Vocabulary",
                      subsample: bool = True) -> List[List[int]]:
        """Convert filtered sentences to index lists, optionally subsampling."""
        result = []
        for sent in self.filtered_sentences:
            idxs = []
            for w in sent:
                if w not in vocab.word2idx:
                    continue
                if subsample and vocab.should_subsample(w):
                    continue
                idxs.append(vocab.encode(w))
            if len(idxs) > 1:
                result.append(idxs)
        return result


# ── 5. DATASETS ───────────────────────────────────────────────────────────────

class CBOWDataset(Dataset):
    def __init__(self, indexed_sentences, window_size, vocab, neg_samples):
        self.window      = window_size
        self.vocab       = vocab
        self.neg_samples = neg_samples
        self.samples:    List[Tuple] = []
        self._build(indexed_sentences)

    def _build(self, sentences):
        for sent in sentences:
            n = len(sent)
            for i, target in enumerate(sent):
                ctx = (
                    [sent[j] for j in range(max(0, i - self.window), i)] +
                    [sent[j] for j in range(i + 1, min(n, i + self.window + 1))]
                )
                if not ctx:
                    continue
                while len(ctx) < 2 * self.window:
                    ctx.append(0)   # pad with PAD idx
                ctx  = ctx[:2 * self.window]
                negs = self.vocab.negative_sample(self.neg_samples, {target})
                self.samples.append((ctx, target, negs))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        ctx, target, negs = self.samples[idx]
        return (torch.tensor(ctx,    dtype=torch.long),
                torch.tensor(target, dtype=torch.long),
                torch.tensor(negs,   dtype=torch.long))


class SkipgramDataset(Dataset):
    def __init__(self, indexed_sentences, window_size, vocab, neg_samples):
        self.window      = window_size
        self.vocab       = vocab
        self.neg_samples = neg_samples
        self.samples:    List[Tuple] = []
        self._build(indexed_sentences)

    def _build(self, sentences):
        for sent in sentences:
            n = len(sent)
            for i, centre in enumerate(sent):
                dw = random.randint(1, self.window)   # dynamic window
                for j in range(max(0, i - dw), min(n, i + dw + 1)):
                    if j == i:
                        continue
                    pos  = sent[j]
                    negs = self.vocab.negative_sample(self.neg_samples, {centre, pos})
                    self.samples.append((centre, pos, negs))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        centre, pos, negs = self.samples[idx]
        return (torch.tensor(centre, dtype=torch.long),
                torch.tensor(pos,   dtype=torch.long),
                torch.tensor(negs,  dtype=torch.long))


# ── 6. MODELS ─────────────────────────────────────────────────────────────────

class _BaseWord2Vec(nn.Module):
    """Shared backbone: W_in (word embeddings) + W_out (context embeddings)."""

    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim  = embed_dim
        self.W_in  = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.W_out = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self._init_weights()

    def _init_weights(self):
        nn.init.uniform_(self.W_in.weight,  -0.5 / self.embed_dim, 0.5 / self.embed_dim)
        nn.init.zeros_(self.W_out.weight)

    def _ns_loss(self, hidden: torch.Tensor,
                 pos_idx: torch.Tensor,
                 neg_idx: torch.Tensor) -> torch.Tensor:
        """Negative-sampling binary cross-entropy loss (Mikolov et al., 2013)."""
        pos_emb   = self.W_out(pos_idx)                              # (B, D)
        neg_emb   = self.W_out(neg_idx)                              # (B, K, D)
        pos_score = torch.sum(hidden * pos_emb, dim=1)               # (B,)
        neg_score = torch.bmm(neg_emb, hidden.unsqueeze(2)).squeeze(2)  # (B, K)
        return -(F.logsigmoid(pos_score).mean() +
                 F.logsigmoid(-neg_score).sum(dim=1).mean())

    @torch.no_grad()
    def get_embeddings(self) -> np.ndarray:
        return self.W_in.weight.cpu().numpy()


class CBOWModel(_BaseWord2Vec):
    """CBOW: mean-pool context embeddings → predict target (no hidden layer)."""
    def forward(self, ctx_idx, pos_idx, neg_idx):
        ctx_emb = self.W_in(ctx_idx)                                 # (B, 2W, D)
        mask    = (ctx_idx != 0).float().unsqueeze(-1)               # (B, 2W, 1)
        hidden  = (ctx_emb * mask).sum(1) / mask.sum(1).clamp(min=1) # (B, D)
        return self._ns_loss(hidden, pos_idx, neg_idx)


class SkipgramModel(_BaseWord2Vec):
    """Skip-gram: centre embedding directly predicts context words."""
    def forward(self, centre_idx, pos_idx, neg_idx):
        return self._ns_loss(self.W_in(centre_idx), pos_idx, neg_idx)


# ── 7. TRAINER ────────────────────────────────────────────────────────────────

class Word2VecTrainer:
    def __init__(self, cfg: ModelConfig, vocab: Vocabulary,
                 indexed_sentences: List[List[int]]):
        self.cfg    = cfg
        self.vocab  = vocab
        self.device = DEVICE

        if cfg.model_type == "cbow":
            ds         = CBOWDataset(indexed_sentences, cfg.window_size, vocab, cfg.neg_samples)
            self.model = CBOWModel(len(vocab), cfg.embed_dim).to(self.device)
        else:
            ds         = SkipgramDataset(indexed_sentences, cfg.window_size, vocab, cfg.neg_samples)
            self.model = SkipgramModel(len(vocab), cfg.embed_dim).to(self.device)

        self.loader    = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                                    num_workers=2, pin_memory=(DEVICE.type == "cuda"))
        self.optimiser = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimiser, T_max=cfg.epochs)
        self.loss_history: List[float] = []
        print(f"\n[Trainer] {cfg.tag} | vocab={len(vocab):,} "
              f"| samples={len(ds):,} | batches/ep={len(self.loader):,}")

    def train(self) -> "Word2VecTrainer":
        self.model.train()
        for epoch in range(1, self.cfg.epochs + 1):
            t0, total, steps = time.time(), 0.0, 0
            for batch in self.loader:
                batch = [b.to(self.device) for b in batch]
                self.optimiser.zero_grad()
                loss = self.model(*batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                self.optimiser.step()
                total += loss.item(); steps += 1
            avg = total / max(steps, 1)
            self.loss_history.append(avg)
            self.scheduler.step()
            print(f"  Epoch {epoch:02d}/{self.cfg.epochs} | loss={avg:.4f} | "
                  f"time={time.time()-t0:.1f}s | "
                  f"lr={self.scheduler.get_last_lr()[0]:.2e}")
        return self

    def save(self, out_dir: Path = OUTPUT_DIR) -> Path:
        path = out_dir / f"{self.cfg.tag}.pt"
        torch.save({"cfg": self.cfg, "model_state": self.model.state_dict(),
                    "loss_history": self.loss_history}, path)
        print(f"  [Saved] {path}")
        return path

    @staticmethod
    def load(path: str, vocab: Vocabulary,
             indexed_sentences: List[List[int]]) -> "Word2VecTrainer":
        ckpt    = torch.load(path, map_location=DEVICE)
        trainer = Word2VecTrainer(ckpt["cfg"], vocab, indexed_sentences)
        trainer.model.load_state_dict(ckpt["model_state"])
        trainer.loss_history = ckpt["loss_history"]
        return trainer


# ── 8. EVALUATOR ──────────────────────────────────────────────────────────────

class Word2VecEvaluator:
    def __init__(self, model: _BaseWord2Vec, vocab: Vocabulary):
        self.model = model
        self.vocab = vocab
        emb              = model.get_embeddings()                    # (V, D)
        norms            = np.linalg.norm(emb, axis=1, keepdims=True)
        self._emb_norm   = emb / np.where(norms == 0, 1, norms)

    def cosine_similarity(self, w1: str, w2: str) -> float:
        return float(np.dot(self._emb_norm[self.vocab.encode(w1)],
                            self._emb_norm[self.vocab.encode(w2)]))

    def most_similar(self, word: str, topk: int = 5) -> List[Tuple[str, float]]:
        idx = self.vocab.encode(word)
        if self.vocab.decode(idx) == self.vocab.UNK:
            print(f"  [WARN] '{word}' not in vocabulary.")
            return []
        sims       = self._emb_norm @ self._emb_norm[idx]
        sims[idx]  = -1.0   # exclude self
        sims[0]    = -1.0   # exclude PAD
        sims[1]    = -1.0   # exclude UNK
        best = np.argsort(sims)[::-1][:topk]
        return [(self.vocab.decode(int(i)), float(sims[i])) for i in best]

    def analogy(self, a: str, b: str, c: str,
                topk: int = 5) -> List[Tuple[str, float]]:
        """b - a + c ≈ d  (3CosMul — Levy & Goldberg 2014)."""
        ia, ib, ic = (self.vocab.encode(x) for x in (a, b, c))
        query = self._emb_norm[ib] - self._emb_norm[ia] + self._emb_norm[ic]
        n = np.linalg.norm(query)
        if n > 0: query /= n
        sims = self._emb_norm @ query
        for i in (ia, ib, ic, 0, 1): sims[i] = -1.0
        best = np.argsort(sims)[::-1][:topk]
        return [(self.vocab.decode(int(i)), float(sims[i])) for i in best]

    def intrinsic_eval(self, probe_words: List[str],
                       analogies: List[Tuple], tag: str = "") -> Dict:
        print(f"\n{'='*60}\n  SEMANTIC EVALUATION — {tag}\n{'='*60}")
        results = {"tag": tag, "neighbors": {}, "analogies": []}

        print("\n  ── TOP-5 NEAREST NEIGHBOURS ──")
        for word in probe_words:
            nbrs = self.most_similar(word, topk=5)
            results["neighbors"][word] = nbrs
            s = ", ".join(f"{w}({sc:.3f})" for w, sc in nbrs) if nbrs else "N/A"
            print(f"  {word:18s} →  {s}")

        print("\n  ── ANALOGIES  (a : b :: c : ?) ──")
        for a, b, c, expected in analogies:
            preds    = self.analogy(a, b, c, topk=5)
            top_word = preds[0][0] if preds else "N/A"
            correct  = (top_word == expected)
            results["analogies"].append({
                "query": f"{a}:{b}::{c}:?",
                "expected": expected, "top5": preds, "correct": correct,
            })
            ps  = ", ".join(f"{w}({sc:.3f})" for w, sc in preds[:3])
            flg = "✓" if correct else "✗"
            print(f"  {a}:{b}::{c}:?  →  {ps}  [expected={expected}] {flg}")
        return results


# ── 9. VISUALISER ─────────────────────────────────────────────────────────────

class Word2VecVisualiser:
    CLUSTER_WORDS = {
        "Research":      ["research", "publication", "journal", "paper",
                          "laboratory", "experiment", "data", "analysis",
                          "findings", "study"],
        "Student_Life":  ["student", "hostel", "campus", "library",
                          "canteen", "club", "sports", "placement",
                          "internship", "scholarship"],
        "Degrees":       ["phd", "mtech", "btech", "undergraduate",
                          "postgraduate", "degree", "admission",
                          "fellowship", "thesis", "dissertation"],
        "Courses":       ["course", "syllabus", "credits", "grade",
                          "semester", "examination", "assignment",
                          "lecture", "marks", "cgpa"],
        "Faculty_Infra": ["professor", "department", "centre", "facility",
                          "building", "office", "hall", "dean",
                          "committee", "senate"],
    }

    def __init__(self, emb_norm: np.ndarray, vocab: Vocabulary):
        self._emb  = emb_norm
        self.vocab = vocab

    def _get_valid(self, words):
        valid, vecs = [], []
        for w in words:
            idx = self.vocab.encode(w)
            if self.vocab.decode(idx) != self.vocab.UNK:
                valid.append(w); vecs.append(self._emb[idx])
        return valid, (np.array(vecs) if vecs else np.empty((0, self._emb.shape[1])))

    def _project(self, vecs: np.ndarray, method: str = "pca") -> np.ndarray:
        if vecs.shape[0] < 2: return vecs
        if method == "tsne":
            perp = min(30, max(5, vecs.shape[0] // 3))
            return TSNE(n_components=2, perplexity=perp,
                        random_state=42, max_iter=1000).fit_transform(vecs)
        return PCA(n_components=2).fit_transform(vecs)

    def plot(self, method: str = "pca", title: str = "",
             save_path: Optional[str] = None):
        all_words, all_vecs, labels = [], [], []
        for cl, words in self.CLUSTER_WORDS.items():
            valid, vecs = self._get_valid(words)
            if not valid: continue
            all_words.extend(valid)
            all_vecs = vecs if len(all_vecs) == 0 else np.vstack([all_vecs, vecs])
            labels.extend([cl] * len(valid))

        if len(all_words) < 2:
            print("[Visualiser] Too few vocab hits — skipping.")
            return

        coords   = self._project(all_vecs, method)
        clusters = sorted(set(labels))
        cmap     = dict(zip(clusters, cm.tab10(np.linspace(0, 1, len(clusters)))))

        fig, ax = plt.subplots(figsize=(12, 8))
        for cl in clusters:
            mask = [i for i, c in enumerate(labels) if c == cl]
            ax.scatter(coords[mask, 0], coords[mask, 1],
                       color=cmap[cl], label=cl, s=70, alpha=0.85, zorder=3)
            for i in mask:
                ax.annotate(all_words[i], (coords[i, 0], coords[i, 1]),
                            fontsize=7.5, alpha=0.85,
                            xytext=(5, 4), textcoords="offset points")

        ax.set_title(f"{title} — {method.upper()}", fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
        ax.set_xlabel("Component 1"); ax.set_ylabel("Component 2")
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150); print(f"  [Plot] {save_path}")
        plt.show()


# ── 10. GENSIM COMPARISON ────────────────────────────────────────────────────

class GensimComparison:
    def __init__(self, sentences: List[List[str]], cfg: ModelConfig):
        if not GENSIM_AVAILABLE:
            self.model = None; return
        self.model = GensimW2V(
            sentences=sentences,
            vector_size=cfg.embed_dim,
            window=cfg.window_size,
            min_count=cfg.min_count,
            sg=(1 if cfg.model_type == "skipgram" else 0),
            negative=cfg.neg_samples,
            epochs=cfg.epochs,
            seed=42,
        )
        print(f"[Gensim] {cfg.tag} | vocab={len(self.model.wv):,}")

    def compare(self, evaluator: Word2VecEvaluator,
                probe_words: List[str], topk: int = 5):
        if self.model is None: return
        print("\n  ── FROM-SCRATCH vs GENSIM ──")
        print(f"  {'Word':18s} | {'Scratch (top-3)':42s} | Gensim (top-3)")
        print("  " + "-" * 105)
        for word in probe_words:
            scratch = evaluator.most_similar(word, topk=topk)[:3]
            try:
                gensim_ = [(w, round(s, 3))
                           for w, s in self.model.wv.most_similar(word, topn=topk)][:3]
            except KeyError:
                gensim_ = [("N/A", 0.0)]
            s = ", ".join(f"{w}({sc:.3f})" for w, sc in scratch)
            g = ", ".join(f"{w}({sc:.3f})" for w, sc in gensim_)
            print(f"  {word:18s} | {s:42s} | {g}")


# ── 11. UTILITIES ─────────────────────────────────────────────────────────────

def plot_loss_curves(trainers: List[Word2VecTrainer],
                     save_path: str = "outputs/loss_curves.png"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for t in trainers:
        ax    = axes[0] if t.cfg.model_type == "cbow" else axes[1]
        label = f"d={t.cfg.embed_dim} w={t.cfg.window_size} n={t.cfg.neg_samples}"
        ax.plot(t.loss_history, label=label, marker="o", markersize=3)
    for ax, title in zip(axes, ["CBOW", "Skip-gram"]):
        ax.set_title(f"{title} — Training Loss", fontweight="bold")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Avg NS Loss")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150); plt.show()
    print(f"[Loss curves] {save_path}")


def inspect_vocab_coverage(vocab: Vocabulary, probe_words: List[str]):
    """Debug helper — confirms which probe words survived the vocab filter."""
    print("\n  ── VOCABULARY COVERAGE CHECK ──")
    for w in probe_words:
        idx  = vocab.encode(w)
        hit  = vocab.decode(idx) != vocab.UNK
        freq = vocab.word_freq.get(w, 0)
        print(f"  {'✓' if hit else '✗'}  {w:20s}  freq={freq:5d}")


# ── 12. MAIN PIPELINE ─────────────────────────────────────────────────────────

# Probe words — using forms that actually appear in IIT Jodhpur academic docs
PROBE_WORDS = [
    "research", "student", "phd",
    "examination",       # corpus uses full form, not "exam"
    "faculty",
    "thesis", "semester", "cgpa", "credits", "laboratory",
]

ANALOGIES = [
    # (a, b, c, expected_d)
    ("undergraduate", "btech",    "postgraduate", "mtech"),
    ("professor",     "teaching", "student",      "learning"),
    ("department",    "faculty",  "course",       "syllabus"),
    ("btech",         "degree",   "phd",          "thesis"),
    ("semester",      "credits",  "course",       "grade"),
]


def run_pipeline(corpus_path: str = "corpus.txt",
                 configs:     List[ModelConfig] = EXPERIMENT_CONFIGS,
                 retrain:     bool = True):

    # ── 1. Corpus + Vocabulary ───────────────────────────────────────────────
    corpus = Corpus(corpus_path, stopwords=STOPWORDS, min_token_len=3)
    vocab  = Vocabulary(min_count=configs[0].min_count,
                        subsample_t=configs[0].subsample_t
                        ).build(corpus.filtered_sentences)
    corpus.print_stats(vocab)
    corpus.plot_wordcloud(str(OUTPUT_DIR / "wordcloud.png"))
    inspect_vocab_coverage(vocab, PROBE_WORDS)

    indexed = corpus.get_sentences(vocab, subsample=True)
    print(f"\n[Data] {len(indexed):,} training sentences | "
          f"{sum(len(s) for s in indexed):,} tokens (post-subsample)")

    # ── 2. Train ─────────────────────────────────────────────────────────────
    trainers: List[Word2VecTrainer] = []
    for cfg in configs:
        ckpt = OUTPUT_DIR / f"{cfg.tag}.pt"
        if not retrain and ckpt.exists():
            t = Word2VecTrainer.load(str(ckpt), vocab, indexed)
        else:
            t = Word2VecTrainer(cfg, vocab, indexed).train()
            t.save(OUTPUT_DIR)
        trainers.append(t)

    with open(OUTPUT_DIR / "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)

    # ── 3. Loss curves ───────────────────────────────────────────────────────
    plot_loss_curves(trainers)

    # ── 4. Semantic evaluation ───────────────────────────────────────────────
    best_cbow = next(t for t in trainers
                     if t.cfg.model_type == "cbow"
                     and t.cfg.embed_dim == 100 and t.cfg.neg_samples == 5)
    best_sg   = next(t for t in trainers
                     if t.cfg.model_type == "skipgram"
                     and t.cfg.embed_dim == 100 and t.cfg.neg_samples == 5)

    eval_cbow = Word2VecEvaluator(best_cbow.model, vocab)
    eval_sg   = Word2VecEvaluator(best_sg.model,   vocab)

    res_cbow = eval_cbow.intrinsic_eval(PROBE_WORDS, ANALOGIES, best_cbow.cfg.tag)
    res_sg   = eval_sg.intrinsic_eval(  PROBE_WORDS, ANALOGIES, best_sg.cfg.tag)

    with open(OUTPUT_DIR / "eval_results.json", "w") as f:
        json.dump({"cbow": res_cbow, "skipgram": res_sg}, f, indent=2)

    # ── 5. Visualisation ─────────────────────────────────────────────────────
    for trainer, label in [(best_cbow, "CBOW"), (best_sg, "Skipgram")]:
        emb = trainer.model.get_embeddings()
        nrm = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-12)
        vis = Word2VecVisualiser(nrm, vocab)
        for method in ["pca", "tsne"]:
            vis.plot(method=method, title=label,
                     save_path=str(OUTPUT_DIR / f"viz_{label.lower()}_{method}.png"))

    # ── 6. Gensim comparison ─────────────────────────────────────────────────
    for trainer, ev, label in [
        (best_sg,   eval_sg,   "Skip-gram"),
        (best_cbow, eval_cbow, "CBOW"),
    ]:
        print(f"\n[Gensim comparison — {label}]")
        gc = GensimComparison(corpus.filtered_sentences, trainer.cfg)
        gc.compare(ev, PROBE_WORDS)

    print(f"\n[✓] Pipeline complete. Outputs → {OUTPUT_DIR.resolve()}")
    return trainers, vocab, {"cbow": eval_cbow, "skipgram": eval_sg}


# ── ENTRY POINT ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # To resume without retraining:  run_pipeline(retrain=False)
    # ───────────────────────────────────────────────────────────────────────
    trainers, vocab, evals = run_pipeline(
        corpus_path="corpus.txt",
        configs=EXPERIMENT_CONFIGS,
        retrain=True,
    )