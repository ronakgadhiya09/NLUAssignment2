"""
=============================================================================
  Character-Level Name Generation — Assignment 2, Problem 2
  Models : Vanilla RNN | Bidirectional LSTM | RNN + Attention
  All models implemented FROM SCRATCH using PyTorch
  Compatible : Google Colab (GPU)
=============================================================================

Colab quick-start:
  !pip install matplotlib
  # Upload names.txt to /content/names.txt
  # Then: !python name_gen.py   OR run cells in the notebook version
=============================================================================
"""

# ── 0. IMPORTS ────────────────────────────────────────────────────────────────
import os, re, json, time, random, math
from pathlib import Path
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = Path("outputs_p2")
OUTPUT_DIR.mkdir(exist_ok=True)
print(f"[INFO] Device : {DEVICE}")


# ══════════════════════════════════════════════════════════════════════════════
#  1. VOCABULARY
# ══════════════════════════════════════════════════════════════════════════════

class CharVocabulary:
    """
    Character-level vocabulary.
    Special tokens:
        <PAD> idx=0  — padding (unused in generation but kept for safety)
        <SOS> idx=1  — start-of-sequence token
        <EOS> idx=2  — end-of-sequence token
    """
    PAD, SOS, EOS = "<PAD>", "<SOS>", "<EOS>"
    PAD_IDX, SOS_IDX, EOS_IDX = 0, 1, 2

    def __init__(self):
        self.char2idx: Dict[str, int] = {}
        self.idx2char: Dict[int, str] = {}
        self._specials = [self.PAD, self.SOS, self.EOS]

    # ------------------------------------------------------------------ build
    def build(self, names: List[str]) -> "CharVocabulary":
        chars = sorted({c for name in names for c in name.lower()})
        all_tokens = self._specials + chars
        self.char2idx = {c: i for i, c in enumerate(all_tokens)}
        self.idx2char = {i: c for c, i in self.char2idx.items()}
        return self

    def __len__(self) -> int:
        return len(self.char2idx)

    def encode(self, name: str) -> List[int]:
        """name → [SOS, c1, c2, ..., cn, EOS]"""
        return ([self.SOS_IDX]
                + [self.char2idx[c] for c in name.lower() if c in self.char2idx]
                + [self.EOS_IDX])

    def decode(self, indices: List[int],
               strip_special: bool = True) -> str:
        chars = [self.idx2char.get(i, "") for i in indices]
        if strip_special:
            chars = [c for c in chars
                     if c not in (self.PAD, self.SOS, self.EOS)]
        return "".join(chars).capitalize()

    def __repr__(self):
        return (f"CharVocabulary(size={len(self)}, "
                f"chars={list(self.char2idx.keys())[3:]})")


# ══════════════════════════════════════════════════════════════════════════════
#  2. DATASET
# ══════════════════════════════════════════════════════════════════════════════

class NamesDataset(Dataset):
    """
    Each item  : (input_seq, target_seq)
    input_seq  : [SOS, c1, c2, ..., cn]       length = name_len + 1
    target_seq : [c1,  c2, ..., cn,  EOS]     length = name_len + 1
    (teacher-forcing style: predict next char at every step)
    """

    def __init__(self, names: List[str], vocab: CharVocabulary):
        self.vocab   = vocab
        self.samples: List[Tuple[List[int], List[int]]] = []
        for name in names:
            encoded = vocab.encode(name)             # SOS + chars + EOS
            self.samples.append((encoded[:-1],       # input  (drop EOS)
                                 encoded[1:]))        # target (drop SOS)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        inp, tgt = self.samples[idx]
        return torch.tensor(inp, dtype=torch.long), \
               torch.tensor(tgt, dtype=torch.long)

    @staticmethod
    def collate(batch):
        """Pad sequences in a batch to the same length."""
        inputs, targets = zip(*batch)
        max_len = max(x.size(0) for x in inputs)
        inp_pad = torch.zeros(len(inputs), max_len, dtype=torch.long)
        tgt_pad = torch.full((len(targets), max_len), -1, dtype=torch.long)  # -1 = ignore
        for i, (inp, tgt) in enumerate(zip(inputs, targets)):
            inp_pad[i, :inp.size(0)] = inp
            tgt_pad[i, :tgt.size(0)] = tgt
        return inp_pad, tgt_pad


# ══════════════════════════════════════════════════════════════════════════════
#  3. MODEL CONFIGURATIONS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ModelConfig:
    model_type:  str            # "vanilla_rnn" | "blstm" | "attention_rnn"
    embed_dim:   int  = 64
    hidden_size: int  = 256
    num_layers:  int  = 2
    dropout:     float= 0.3
    lr:          float= 0.001
    epochs:      int  = 150
    batch_size:  int  = 64
    clip_grad:   float= 5.0
    tag:         str  = ""

    def __post_init__(self):
        if not self.tag:
            self.tag = self.model_type


# ══════════════════════════════════════════════════════════════════════════════
#  4. MODELS  (all from scratch)
# ══════════════════════════════════════════════════════════════════════════════

# ── 4a. Vanilla RNN ───────────────────────────────────────────────────────────

class VanillaRNN(nn.Module):
    """
    Architecture:
        Embedding → stacked RNN cells (tanh) → Linear → softmax

    The RNN cell update (manual, not nn.RNN) at each timestep t:
        h_t = tanh( W_ih · x_t  +  W_hh · h_{t-1}  +  b )

    We use nn.RNN which implements exactly this — no LSTM gates,
    no GRU gates — just the raw recurrence equation.
    """

    def __init__(self, vocab_size: int, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(vocab_size, cfg.embed_dim,
                                      padding_idx=CharVocabulary.PAD_IDX)
        self.rnn = nn.RNN(
            input_size=cfg.embed_dim,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            nonlinearity="tanh",
        )
        self.drop   = nn.Dropout(cfg.dropout)
        self.fc_out = nn.Linear(cfg.hidden_size, vocab_size)
        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

    def forward(self, x: torch.Tensor,
                hidden: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x      : (B, T)  token indices
        hidden : (num_layers, B, H)
        returns: logits (B, T, V), hidden (num_layers, B, H)
        """
        emb    = self.drop(self.embedding(x))       # (B, T, E)
        out, h = self.rnn(emb, hidden)              # out: (B, T, H)
        logits = self.fc_out(self.drop(out))        # (B, T, V)
        return logits, h

    def init_hidden(self, batch_size: int) -> torch.Tensor:
        return torch.zeros(self.cfg.num_layers, batch_size,
                           self.cfg.hidden_size, device=DEVICE)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── 4b. Bidirectional LSTM ────────────────────────────────────────────────────

class BidirectionalLSTM(nn.Module):
    """
    Architecture:
        Embedding → BiLSTM (forward + backward passes concatenated)
                  → Linear projection (2H → H)
                  → Linear output (H → V)

    LSTM cell equations at each timestep t:
        f_t = σ( W_f·[h_{t-1}, x_t] + b_f )   ← forget gate
        i_t = σ( W_i·[h_{t-1}, x_t] + b_i )   ← input  gate
        g_t = tanh(W_g·[h_{t-1}, x_t] + b_g)  ← cell   gate
        o_t = σ( W_o·[h_{t-1}, x_t] + b_o )   ← output gate
        c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t
        h_t = o_t ⊙ tanh(c_t)

    Bidirectional: run forward (l→r) AND backward (r→l),
    concatenate both h_t vectors → doubled hidden dimension.
    A projection layer brings it back to hidden_size for the output head.

    NOTE: At generation time we only use the FORWARD pass
          (since future characters are unknown). The backward
          pass enriches training representations via fuller context.
    """

    def __init__(self, vocab_size: int, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(vocab_size, cfg.embed_dim,
                                      padding_idx=CharVocabulary.PAD_IDX)
        self.lstm = nn.LSTM(
            input_size=cfg.embed_dim,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        # Project 2*H → H so the output head is the same size
        self.proj   = nn.Linear(cfg.hidden_size * 2, cfg.hidden_size)
        self.drop   = nn.Dropout(cfg.dropout)
        self.fc_out = nn.Linear(cfg.hidden_size, vocab_size)
        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
                # Set forget gate bias to 1 (Jozefowicz et al. 2015)
                if "bias_ih" in name or "bias_hh" in name:
                    n = p.size(0)
                    p.data[n // 4: n // 2].fill_(1.0)

    def forward(self, x, hidden=None):
        emb         = self.drop(self.embedding(x))
        out, (h, c) = self.lstm(emb, hidden)          # (B, T, 2H)

        # During autoregressive generation (T=1), the backward LSTM has no
        # future context — its activations are noise. Zero them out so the
        # projection layer only sees meaningful forward features.
        H = self.cfg.hidden_size
        if x.size(1) == 1:
            out = torch.cat([out[:, :, :H],
                            torch.zeros_like(out[:, :, :H])], dim=-1)

        projected = torch.tanh(self.proj(self.drop(out)))
        logits    = self.fc_out(projected)
        return logits, (h, c)

    def init_hidden(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # 2 * num_layers because bidirectional
        h = torch.zeros(self.cfg.num_layers * 2, batch_size,
                        self.cfg.hidden_size, device=DEVICE)
        c = torch.zeros_like(h)
        return h, c

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── 4c. RNN + Basic Attention ─────────────────────────────────────────────────

class BahdanauAttention(nn.Module):
    """
    Additive (Bahdanau-style) attention over the encoder hidden states.

    Score:   e_t  = v^T · tanh( W_enc·h_enc  +  W_dec·h_dec )
    Weight:  α_t  = softmax(e_t)
    Context: c    = Σ α_t · h_enc

    Here we use a simplified single-encoder setup:
        encoder outputs  = all RNN hidden states  (B, T, H)
        query            = current step's hidden   (B, 1, H)
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.W_enc = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_dec = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v     = nn.Linear(hidden_size, 1,           bias=False)

    def forward(self, encoder_outputs: torch.Tensor,
                decoder_hidden: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        encoder_outputs : (B, T, H)
        decoder_hidden  : (B, 1, H)   last layer hidden expanded
        returns:
            context     : (B, H)
            weights     : (B, T)      for visualisation
        """
        energy  = self.v(torch.tanh(
            self.W_enc(encoder_outputs) +          # (B, T, H)
            self.W_dec(decoder_hidden)             # (B, 1, H) → broadcasts
        )).squeeze(-1)                             # (B, T)
        weights = F.softmax(energy, dim=-1)        # (B, T)
        context = torch.bmm(weights.unsqueeze(1),  # (B, 1, T)
                            encoder_outputs        # (B, T, H)
                            ).squeeze(1)           # (B, H)
        return context, weights


class AttentionRNN(nn.Module):
    """
    Architecture:
        Embedding → stacked RNN → BahdanauAttention
                  → concat[h_t, context] → Linear → V

    At each timestep:
      1. RNN produces h_t from embedding(x_t) and h_{t-1}
      2. Attention reads ALL previous h_1..h_t to produce context c_t
      3. Output = W · [h_t ; c_t]

    This lets every output step 'look back' at the full
    character history, addressing the vanishing-gradient
    limitation of the vanilla RNN on longer names.
    """

    def __init__(self, vocab_size: int, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(vocab_size, cfg.embed_dim,
                                      padding_idx=CharVocabulary.PAD_IDX)
        self.rnn = nn.RNN(
            input_size=cfg.embed_dim,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            nonlinearity="tanh",
        )
        self.attention = BahdanauAttention(cfg.hidden_size)
        self.drop      = nn.Dropout(cfg.dropout)
        # Input to output head is concat of h_t and context → 2*H
        self.fc_out    = nn.Linear(cfg.hidden_size * 2, vocab_size)
        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if "weight" in name and p.dim() > 1:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

    def forward(self, x: torch.Tensor,
                hidden: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        returns: logits (B,T,V), hidden (L,B,H), attn_weights (B,T,T)
        """
        emb         = self.drop(self.embedding(x))      # (B, T, E)
        rnn_out, h  = self.rnn(emb, hidden)             # (B, T, H)

        # Build context for every timestep
        T = rnn_out.size(1)
        contexts     = []
        attn_weights = []
        for t in range(T):
            # query = hidden at step t from top layer, shape (B,1,H)
            query   = rnn_out[:, t:t+1, :]
            # keys   = all RNN outputs up to step t (causal mask)
            keys    = rnn_out[:, :t+1, :]
            ctx, w  = self.attention(keys, query)       # (B,H), (B,t+1)
            # pad w to length T for stacking
            pad = torch.zeros(w.size(0), T - (t + 1), device=DEVICE)
            attn_weights.append(torch.cat([w, pad], dim=1))
            contexts.append(ctx)

        contexts     = torch.stack(contexts, dim=1)     # (B, T, H)
        attn_weights = torch.stack(attn_weights, dim=1) # (B, T, T)

        combined = torch.cat([self.drop(rnn_out), contexts], dim=-1)  # (B,T,2H)
        logits   = self.fc_out(combined)                               # (B,T,V)
        return logits, h, attn_weights

    def init_hidden(self, batch_size: int) -> torch.Tensor:
        return torch.zeros(self.cfg.num_layers, batch_size,
                           self.cfg.hidden_size, device=DEVICE)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ══════════════════════════════════════════════════════════════════════════════
#  5. TRAINER
# ══════════════════════════════════════════════════════════════════════════════

class NameGenTrainer:
    """
    Unified training loop for all three model types.
    Uses teacher forcing (NLLLoss on shifted targets).
    """

    def __init__(self, model, cfg: ModelConfig,
                 train_loader: DataLoader, val_loader: DataLoader):
        self.model       = model.to(DEVICE)
        self.cfg         = cfg
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.optimiser    = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                                             weight_decay=1e-4)
        self.scheduler    = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimiser, patience=10, factor=0.5)
        # ignore_index=-1 → padded positions don't contribute to loss
        self.criterion = nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=0.1)
        self.train_losses: List[float] = []
        self.val_losses:   List[float] = []
        print(f"\n[Trainer — {cfg.tag}]  "
              f"params={model.count_parameters():,}  "
              f"lr={cfg.lr}  epochs={cfg.epochs}")

    # ----------------------------------------------------------------- helpers
    def _forward(self, inp: torch.Tensor) -> torch.Tensor:
        """Run forward pass regardless of model type, return logits (B,T,V)."""
        if isinstance(self.model, AttentionRNN):
            h       = self.model.init_hidden(inp.size(0))
            logits, _, _ = self.model(inp, h)
        elif isinstance(self.model, BidirectionalLSTM):
            h       = self.model.init_hidden(inp.size(0))
            logits, _ = self.model(inp, h)
        else:  # VanillaRNN
            h       = self.model.init_hidden(inp.size(0))
            logits, _ = self.model(inp, h)
        return logits

    def _loss(self, logits: torch.Tensor,
              targets: torch.Tensor) -> torch.Tensor:
        # logits : (B, T, V) → (B*T, V)
        # targets: (B, T)    → (B*T,)
        return self.criterion(logits.reshape(-1, logits.size(-1)),
                              targets.reshape(-1))

    def _run_epoch(self, loader: DataLoader,
                   train: bool = True) -> float:
        self.model.train(train)
        total, count = 0.0, 0
        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for inp, tgt in loader:
                inp, tgt = inp.to(DEVICE), tgt.to(DEVICE)
                if train: self.optimiser.zero_grad()
                logits = self._forward(inp)
                loss   = self._loss(logits, tgt)
                if train:
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(),
                                             self.cfg.clip_grad)
                    self.optimiser.step()
                total += loss.item(); count += 1
        return total / max(count, 1)

    # ------------------------------------------------------------------ train
    def train(self) -> "NameGenTrainer":
        best_val   = float("inf")
        best_state = None
        for epoch in range(1, self.cfg.epochs + 1):
            t0       = time.time()
            tr_loss  = self._run_epoch(self.train_loader, train=True)
            val_loss = self._run_epoch(self.val_loader,   train=False)
            self.train_losses.append(tr_loss)
            self.val_losses.append(val_loss)
            self.scheduler.step(val_loss)

            if val_loss < best_val:
                best_val   = val_loss
                best_state = {k: v.clone() for k, v in
                              self.model.state_dict().items()}

            if epoch % 10 == 0 or epoch == 1:
                print(f"  Epoch {epoch:4d}/{self.cfg.epochs} | "
                      f"train={tr_loss:.4f}  val={val_loss:.4f} | "
                      f"time={time.time()-t0:.1f}s | "
                      f"lr={self.optimiser.param_groups[0]['lr']:.2e}")

        # Restore best weights
        if best_state:
            self.model.load_state_dict(best_state)
            print(f"  [Best val loss restored: {best_val:.4f}]")
        return self

    def save(self, out_dir: Path = OUTPUT_DIR) -> Path:
        path = out_dir / f"{self.cfg.tag}.pt"
        torch.save({"cfg": self.cfg,
                    "model_state": self.model.state_dict(),
                    "train_losses": self.train_losses,
                    "val_losses": self.val_losses}, path)
        print(f"  [Saved] {path}")
        return path


# ══════════════════════════════════════════════════════════════════════════════
#  6. GENERATOR
# ══════════════════════════════════════════════════════════════════════════════

class NameGenerator:
    """
    Autoregressive character-by-character sampling.
    Supports temperature scaling and top-k / nucleus (top-p) sampling.
    """

    def __init__(self, model, vocab: CharVocabulary, max_len: int = 20):
        self.model   = model
        self.vocab   = vocab
        self.max_len = max_len

    @torch.no_grad()
    def generate_one(self, temperature: float = 0.8,
                     top_k: int = 0,
                     top_p: float = 0.9) -> str:
        self.model.eval()
        # initialise hidden state
        if isinstance(self.model, BidirectionalLSTM):
            hidden = self.model.init_hidden(1)
        else:
            hidden = self.model.init_hidden(1)

        # seed with SOS
        inp    = torch.tensor([[self.vocab.SOS_IDX]], device=DEVICE)
        result = []

        for _ in range(self.max_len):
            if isinstance(self.model, AttentionRNN):
                logits, hidden, _ = self.model(inp, hidden)
            else:
                logits, hidden = self.model(inp, hidden)

            # logits: (1, 1, V)
            logits = logits[:, -1, :] / temperature   # (1, V)

            # top-k filtering
            if top_k > 0:
                vals, _ = torch.topk(logits, top_k)
                logits[logits < vals[:, -1:]] = float("-inf")

            # nucleus (top-p) filtering
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove    = cum_probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[remove] = float("-inf")
                logits.scatter_(1, sorted_idx, sorted_logits)

            probs   = F.softmax(logits, dim=-1)          # (1, V)
            next_idx = torch.multinomial(probs, 1).item()

            if next_idx == self.vocab.EOS_IDX:
                break
            if next_idx not in (self.vocab.PAD_IDX, self.vocab.SOS_IDX):
                result.append(next_idx)

            inp = torch.tensor([[next_idx]], device=DEVICE)

        return self.vocab.decode(result)

    def generate_batch(self, n: int = 200,
                       temperature: float = 0.8,
                       top_k: int = 5,
                       top_p: float = 0.9) -> List[str]:
        names = []
        for _ in range(n):
            name = self.generate_one(temperature, top_k, top_p)
            # basic validity: at least 2 chars, all letters
            if len(name) >= 2 and name.replace(" ", "").isalpha():
                names.append(name)
        return names


# ══════════════════════════════════════════════════════════════════════════════
#  7. EVALUATOR  (Task 2)
# ══════════════════════════════════════════════════════════════════════════════

class NameEvaluator:
    """
    Computes Task-2 metrics:
        • Novelty Rate  : % of generated names NOT in training set
        • Diversity     : unique generated names / total generated names
        • Avg Length    : mean character length of generated names
        • Valid Rate    : % of non-empty valid names produced
    """

    def __init__(self, training_names: List[str]):
        self.training_set = {n.lower().strip() for n in training_names}

    def evaluate(self, generated_names: List[str],
                 total_requested: int,
                 tag: str = "") -> Dict:
        if not generated_names:
            return {}

        valid        = [n for n in generated_names if n]
        unique       = list({n.lower() for n in valid})
        novel        = [n for n in unique if n not in self.training_set]

        novelty_rate = len(novel)  / max(len(unique), 1) * 100.0
        diversity    = len(unique) / max(len(valid),  1) * 100.0
        valid_rate   = len(valid)  / max(total_requested, 1) * 100.0
        avg_len      = sum(len(n) for n in valid) / max(len(valid), 1)

        results = {
            "tag":               tag,
            "total_requested":   total_requested,
            "total_valid":       len(valid),
            "total_unique":      len(unique),
            "total_novel":       len(novel),
            "novelty_rate_%":    round(novelty_rate, 2),
            "diversity_%":       round(diversity, 2),
            "valid_rate_%":      round(valid_rate, 2),
            "avg_length":        round(avg_len, 2),
            "sample_names":      unique[:30],
        }
        return results

    @staticmethod
    def print_results(results: Dict):
        print(f"\n{'='*55}")
        print(f"  EVALUATION — {results.get('tag','')}")
        print(f"{'='*55}")
        print(f"  Generated (requested)  : {results['total_requested']:>6}")
        print(f"  Valid names produced   : {results['total_valid']:>6}")
        print(f"  Unique names           : {results['total_unique']:>6}")
        print(f"  Novel names (unseen)   : {results['total_novel']:>6}")
        print(f"  Novelty Rate           : {results['novelty_rate_%']:>6.2f} %")
        print(f"  Diversity              : {results['diversity_%']:>6.2f} %")
        print(f"  Valid Rate             : {results['valid_rate_%']:>6.2f} %")
        print(f"  Avg Name Length        : {results['avg_length']:>6.2f} chars")
        print(f"\n  Sample (first 20):")
        for i, n in enumerate(results["sample_names"][:20], 1):
            print(f"    {i:2d}. {n}")
        print(f"{'='*55}")

    @staticmethod
    def compare_table(all_results: List[Dict]):
        """Print a side-by-side comparison table."""
        print(f"\n{'─'*70}")
        print(f"  {'Metric':<28} | "
              + " | ".join(f"{r['tag']:>12}" for r in all_results))
        print(f"{'─'*70}")
        keys = [
            ("novelty_rate_%",  "Novelty Rate (%)"),
            ("diversity_%",     "Diversity (%)"),
            ("valid_rate_%",    "Valid Rate (%)"),
            ("avg_length",      "Avg Length (chars)"),
            ("total_unique",    "Unique Names"),
        ]
        for k, label in keys:
            row = f"  {label:<28} | "
            row += " | ".join(f"{r[k]:>12}" for r in all_results)
            print(row)
        print(f"{'─'*70}")


# ══════════════════════════════════════════════════════════════════════════════
#  8. VISUALISER
# ══════════════════════════════════════════════════════════════════════════════

class Visualiser:

    @staticmethod
    def plot_loss_curves(trainers: List[NameGenTrainer],
                         save_path: str = "outputs_p2/loss_curves.png"):
        fig, axes = plt.subplots(1, len(trainers), figsize=(6 * len(trainers), 4),
                                 sharey=False)
        if len(trainers) == 1:
            axes = [axes]
        for ax, t in zip(axes, trainers):
            epochs = range(1, len(t.train_losses) + 1)
            ax.plot(epochs, t.train_losses, label="Train", linewidth=1.5)
            ax.plot(epochs, t.val_losses,   label="Val",   linewidth=1.5,
                    linestyle="--")
            ax.set_title(t.cfg.tag, fontweight="bold")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Cross-Entropy Loss")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        plt.suptitle("Training & Validation Loss", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.show()
        print(f"[Loss curves] {save_path}")

    @staticmethod
    def plot_metrics_comparison(all_results: List[Dict],
                                save_path: str = "outputs_p2/metrics.png"):
        metrics = ["novelty_rate_%", "diversity_%", "valid_rate_%"]
        labels  = ["Novelty Rate (%)", "Diversity (%)", "Valid Rate (%)"]
        tags    = [r["tag"] for r in all_results]
        x       = np.arange(len(metrics))
        width   = 0.25
        colours = ["#4C72B0", "#DD8452", "#55A868"]

        fig, ax = plt.subplots(figsize=(10, 5))
        for i, (r, col) in enumerate(zip(all_results, colours)):
            vals = [r[m] for m in metrics]
            bars = ax.bar(x + i * width, vals, width, label=r["tag"], color=col,
                          alpha=0.85, edgecolor="white")
            ax.bar_label(bars, fmt="%.1f", fontsize=7.5, padding=2)

        ax.set_xticks(x + width)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Score (%)")
        ax.set_title("Model Comparison — Evaluation Metrics",
                     fontweight="bold", fontsize=12)
        ax.legend(fontsize=9)
        ax.set_ylim(0, 115)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.show()
        print(f"[Metrics chart] {save_path}")

    @staticmethod
    def plot_name_length_dist(all_generated: Dict[str, List[str]],
                              training_names: List[str],
                              save_path: str = "outputs_p2/length_dist.png"):
        fig, ax = plt.subplots(figsize=(9, 4))
        colours = ["#4C72B0", "#DD8452", "#55A868"]
        for (tag, names), col in zip(all_generated.items(), colours):
            lengths = [len(n) for n in names if n]
            ax.hist(lengths, bins=range(2, 18), alpha=0.6,
                    label=tag, color=col, edgecolor="white", density=True)
        tr_lens = [len(n) for n in training_names]
        ax.hist(tr_lens, bins=range(2, 18), alpha=0.35,
                label="Training", color="grey", edgecolor="white",
                density=True, linestyle="--", histtype="step", linewidth=2)
        ax.set_xlabel("Name Length (chars)")
        ax.set_ylabel("Density")
        ax.set_title("Name Length Distribution per Model",
                     fontweight="bold", fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.show()
        print(f"[Length dist] {save_path}")

    @staticmethod
    def plot_char_freq(all_generated: Dict[str, List[str]],
                       save_path: str = "outputs_p2/char_freq.png"):
        fig, axes = plt.subplots(1, len(all_generated),
                                 figsize=(6 * len(all_generated), 4), sharey=False)
        if len(all_generated) == 1:
            axes = [axes]
        for ax, (tag, names) in zip(axes, all_generated.items()):
            freq = Counter(c.lower() for n in names for c in n if c.isalpha())
            top  = freq.most_common(15)
            chars, counts = zip(*top) if top else ([], [])
            ax.bar(chars, counts, color="#4C72B0", alpha=0.85, edgecolor="white")
            ax.set_title(f"{tag} — top-15 chars", fontweight="bold")
            ax.set_xlabel("Character"); ax.set_ylabel("Frequency")
            ax.grid(axis="y", alpha=0.3)
        plt.suptitle("Character Frequency in Generated Names",
                     fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.show()
        print(f"[Char freq] {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
#  9. DATA UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def load_names(path: str = "names.txt") -> List[str]:
    """Load and clean names from a flat text file (one name per line)."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = [line.strip() for line in f if line.strip()]
    # keep only alphabetic names (handles any stray numbers / symbols)
    names = [re.sub(r"[^a-zA-Z ]", "", n).strip() for n in raw]
    names = [n for n in names if len(n) >= 2]
    print(f"[Data] Loaded {len(names):,} names from '{path}'")
    return names


def print_architecture_summary(model, cfg: ModelConfig, vocab: CharVocabulary):
    """Print a clean architecture + parameter report for the report."""
    print(f"\n{'='*60}")
    print(f"  ARCHITECTURE — {cfg.tag.upper()}")
    print(f"{'='*60}")
    arch_desc = {
        "vanilla_rnn": (
            "Embedding → stacked RNN (tanh) → Dropout → Linear → softmax\n"
            "  Cell: h_t = tanh(W_ih·x_t + W_hh·h_{t-1} + b)"
        ),
        "blstm": (
            "Embedding → BiLSTM (fwd+bwd) → Projection(2H→H) → Linear → softmax\n"
            "  Gates: forget/input/cell/output with sigmoid & tanh activations\n"
            "  Bidirectional: forward + backward passes concatenated"
        ),
        "attention_rnn": (
            "Embedding → RNN (tanh) → Bahdanau Attention → concat[h,ctx] → Linear\n"
            "  Attention: e=v·tanh(W_enc·h_enc + W_dec·h_dec),  α=softmax(e)\n"
            "  Context:   c = Σ α_t · h_enc  (causal — only past steps)"
        ),
    }
    print(f"  {arch_desc.get(cfg.model_type, '')}")
    print(f"\n  Hyperparameters:")
    print(f"    Vocabulary size : {len(vocab):>8,}")
    print(f"    Embedding dim   : {cfg.embed_dim:>8,}")
    print(f"    Hidden size     : {cfg.hidden_size:>8,}")
    print(f"    Num layers      : {cfg.num_layers:>8,}")
    print(f"    Dropout         : {cfg.dropout:>8.2f}")
    print(f"    Learning rate   : {cfg.lr:>8.4f}")
    print(f"    Epochs          : {cfg.epochs:>8,}")
    print(f"    Batch size      : {cfg.batch_size:>8,}")
    print(f"\n  Trainable parameters: {model.count_parameters():>10,}")
    print(f"{'='*60}")


# ══════════════════════════════════════════════════════════════════════════════
#  10. MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

# ── Experiment configs (tune freely) ─────────────────────────────────────────
CONFIGS = {
    "vanilla_rnn":    ModelConfig("vanilla_rnn",    embed_dim=64, hidden_size=256,
                                  num_layers=2, dropout=0.3, lr=0.001,
                                  epochs=150, batch_size=64, tag="vanilla_rnn"),
    "blstm":          ModelConfig("blstm", embed_dim=32, hidden_size=128,
                                  num_layers=1, dropout=0.5, lr=0.002,
                                  epochs=150, batch_size=32, tag="blstm"),
    "attention_rnn":  ModelConfig("attention_rnn",  embed_dim=64, hidden_size=256,
                                  num_layers=2, dropout=0.3, lr=0.001,
                                  epochs=150, batch_size=64, tag="attention_rnn"),
}

N_GENERATE     = 300   # names to generate per model for evaluation
TEMPERATURE    = 0.8
TOP_K          = 5
TOP_P          = 0.9
VAL_SPLIT      = 0.1   # 10% of names held out as validation


def run_pipeline(names_path: str = "names.txt",
                 configs:    Dict[str, ModelConfig] = CONFIGS,
                 retrain:    bool = True):

    # ── 1. Data ───────────────────────────────────────────────────────────────
    names = load_names(names_path)
    random.shuffle(names)
    n_val    = max(1, int(len(names) * VAL_SPLIT))
    val_names, train_names = names[:n_val], names[n_val:]
    print(f"[Data] Train={len(train_names)}  Val={len(val_names)}")

    vocab    = CharVocabulary().build(names)
    print(f"[Vocab] {vocab}")

    train_ds = NamesDataset(train_names, vocab)
    val_ds   = NamesDataset(val_names,   vocab)
    train_dl = DataLoader(train_ds, batch_size=64, shuffle=True,
                          collate_fn=NamesDataset.collate)
    val_dl   = DataLoader(val_ds,   batch_size=64, shuffle=False,
                          collate_fn=NamesDataset.collate)

    # ── 2. Build, (optionally) train, save ───────────────────────────────────
    model_map = {
        "vanilla_rnn":   VanillaRNN,
        "blstm":         BidirectionalLSTM,
        "attention_rnn": AttentionRNN,
    }

    trainers:   Dict[str, NameGenTrainer] = {}
    generators: Dict[str, NameGenerator]  = {}

    for key, cfg in configs.items():
        ModelClass = model_map[key]
        model      = ModelClass(len(vocab), cfg)
        print_architecture_summary(model, cfg, vocab)

        ckpt_path  = OUTPUT_DIR / f"{cfg.tag}.pt"
        if not retrain and ckpt_path.exists():
            ckpt = torch.load(str(ckpt_path), map_location=DEVICE)
            model.load_state_dict(ckpt["model_state"])
            trainer = NameGenTrainer(model, cfg, train_dl, val_dl)
            trainer.train_losses = ckpt["train_losses"]
            trainer.val_losses   = ckpt["val_losses"]
            print(f"  [Loaded checkpoint] {ckpt_path}")
        else:
            trainer = NameGenTrainer(model, cfg, train_dl, val_dl)
            trainer.train()
            trainer.save(OUTPUT_DIR)

        trainers[key]   = trainer
        generators[key] = NameGenerator(model, vocab, max_len=20)

    # ── 3. Loss curves ───────────────────────────────────────────────────────
    Visualiser.plot_loss_curves(list(trainers.values()))

    # ── 4. Generate names ────────────────────────────────────────────────────
    all_generated: Dict[str, List[str]] = {}
    evaluator = NameEvaluator(train_names)
    all_results: List[Dict] = []

    for key, gen in generators.items():
        print(f"\n[Generating {N_GENERATE} names — {key}]")
        generated = gen.generate_batch(N_GENERATE, TEMPERATURE, TOP_K, TOP_P)
        all_generated[key] = generated

        # Save names to file
        out_file = OUTPUT_DIR / f"generated_{key}.txt"
        with open(out_file, "w") as f:
            f.write("\n".join(generated))
        print(f"  [Saved] {out_file}")

        # Evaluate
        results = evaluator.evaluate(generated, N_GENERATE, tag=key)
        NameEvaluator.print_results(results)
        all_results.append(results)

    # ── 5. Comparison table ──────────────────────────────────────────────────
    NameEvaluator.compare_table(all_results)

    # ── 6. Visualisations ────────────────────────────────────────────────────
    Visualiser.plot_metrics_comparison(all_results)
    Visualiser.plot_name_length_dist(all_generated, names)
    Visualiser.plot_char_freq(all_generated)

    # ── 7. Save evaluation JSON ──────────────────────────────────────────────
    with open(OUTPUT_DIR / "eval_results.json", "w") as f:
        # convert sample_names list → serialisable
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n[✓] Done. All outputs → {OUTPUT_DIR.resolve()}")

    return trainers, generators, all_results


# ── ENTRY POINT ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ─────────────────────────────────────────────────────────────────────────
    # To skip retraining and reload saved checkpoints:
    #   run_pipeline(retrain=False)
    # ─────────────────────────────────────────────────────────────────────────
    run_pipeline(
        names_path="names.txt",
        configs=CONFIGS,
        retrain=True,
    )