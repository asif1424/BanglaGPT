# %% [markdown]
# # BanglaGPT: a small Bangla language model built from scratch
#
# Every part of this project is written from scratch in plain PyTorch:
#
# | Step | What it does |
# |---|---|
# | 1. Data | downloads Bangla Wikipedia and cleans it |
# | 2. Tokenizer | learns a byte-pair-encoding (BPE) vocabulary for Bangla |
# | 3. Model | a GPT-style transformer with rotary position embeddings and a KV-cache |
# | 4. Tests | checks the tokenizer and the model before any training |
# | 5. Training | AdamW, warm-up + cosine learning rate, gradient clipping, checkpoints |
# | 6. Experiments | a scaling law over model sizes, and BPE vs character-level tokens |
# | 7. Results | exact loss on the whole validation set, in nats/token and bits/character |
# | 8. Analysis | attention maps and "previous-token heads" |
# | 9. Generation | Bangla text from the trained model, and KV-cache speed |
# | 10. Save | model, tokenizer and a summary of every number |
# | 11. Demo | optional web demo (Gradio) |
#
# **How to run (Colab):** *Runtime > Change runtime type > T4 GPU* (optional), then *Runtime > Run all*.
# With a GPU the whole notebook takes about 10-15 minutes; on a 2-core CPU about 2 hours.
# Every training run saves checkpoints, so a stopped run continues where it left off.

# %% [markdown]
# ## 0. Setup and configuration
#
# All settings are in one place (`CFG`), so every experiment is easy to reproduce.

# %%
import heapq
import json
import math
import os
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Show figures inline in a notebook; when run as a script, only save them.
try:
    get_ipython()  # noqa: F821
    IN_NOTEBOOK = True
except NameError:
    IN_NOTEBOOK = False
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CFG = dict(
    # data
    DATA_MB=30,              # size of the cleaned Bangla corpus (megabytes of UTF-8 text)
    VAL_FRACTION=0.05,       # share of ARTICLES held out for validation
    # tokenizer
    VOCAB_SIZE=3000,         # BPE vocabulary size
    TOKENIZER_TRAIN_CHARS=1_200_000,  # characters used to learn the BPE merges
    # training (identical for every run, so all runs use equal compute)
    BLOCK=128,               # context length in tokens
    BATCH=32,                # sequences per step
    STEPS=8000,              # optimisation steps per run
    LR=3e-3, WARMUP=200, MIN_LR_FRAC=0.1, WEIGHT_DECAY=0.1, GRAD_CLIP=1.0,
    EVAL_EVERY=250,          # steps between quick validation checks
    EVAL_BATCHES=20,         # batches used by the quick check (the final evaluation uses everything)
    CKPT_EVERY=500,          # steps between checkpoints
    SEED=1337,
    # model sizes for the scaling experiment; the largest one is the main model
    SIZES={"tiny": dict(n_layer=2, n_embd=64, n_head=2),
           "small": dict(n_layer=3, n_embd=96, n_head=3),
           "medium": dict(n_layer=4, n_embd=128, n_head=4)},
    QUICK_TEST=False,        # True = a 1-minute run that only checks that everything works
    VERSION="v2",            # part of checkpoint names, so files from older runs are never reused
)
# A fourth, larger model is added when a GPU is available (it would take too long on a CPU).
if DEVICE == "cuda":
    CFG["SIZES"]["large"] = dict(n_layer=6, n_embd=192, n_head=6)

if os.environ.get("QUICK_TEST") == "1":
    CFG["QUICK_TEST"] = True
if CFG["QUICK_TEST"]:
    CFG.update(DATA_MB=1, VOCAB_SIZE=600, TOKENIZER_TRAIN_CHARS=200_000, STEPS=60, EVAL_EVERY=20,
               EVAL_BATCHES=3, CKPT_EVERY=30, WARMUP=10, BATCH=8)

# Optional: save everything to Google Drive, so nothing is lost if Colab disconnects.
USE_DRIVE = False
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs("/content/drive/MyDrive/BanglaGPT", exist_ok=True)
    os.chdir("/content/drive/MyDrive/BanglaGPT")

for folder in ("data", "ckpt", "results", "figures", "model"):
    os.makedirs(folder, exist_ok=True)

if DEVICE == "cpu":
    torch.set_num_threads(os.cpu_count() or 1)
print(f"device: {DEVICE} | torch {torch.__version__} | CPU threads {torch.get_num_threads()} | "
      f"model sizes: {list(CFG['SIZES'])}")

# %% [markdown]
# ## 1. Data: Bangla Wikipedia
#
# * Articles are streamed from Hugging Face (`wikimedia/wikipedia`, Bangla) until `DATA_MB` is reached.
# * Cleaning keeps Bangla letters and digits, basic punctuation, single spaces and line breaks.
# * **Split by article:** articles are shuffled with a fixed seed and 5% are held out.
#   Validation text therefore comes from the same mix of topics as training text,
#   but no validation article is ever seen during training.
#
# To use your own text instead, upload a UTF-8 `.txt` file and set `MY_TEXT_FILE`
# (separate documents by a blank line).

# %%
MY_TEXT_FILE = ""                          # e.g. "/content/my_bangla_text.txt"
ARTICLES_FILE = "data/bn_articles.jsonl"   # one cleaned article per line

# Characters to KEEP: Bangla block, zero-width (non-)joiner, ASCII digits, danda, punctuation.
_DROP = re.compile(r"[^ঀ-৿‌‍0-9।॥.,;:!?'\"()\-\n ]")


def clean_text(text):
    """Normalise Unicode, drop other scripts and symbols, tidy whitespace."""
    text = unicodedata.normalize("NFC", text)
    text = _DROP.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)                            # one space between words
    text = "\n".join(line.strip() for line in text.split("\n"))    # no spaces at line ends
    text = re.sub(r"\n{3,}", "\n\n", text)                         # at most one blank line
    return text.strip()


def bangla_share(text):
    """Fraction of non-space characters that are Bangla (filters out non-Bangla pages)."""
    chars = [c for c in text if not c.isspace()]
    return sum("ঀ" <= c <= "৿" for c in chars) / max(len(chars), 1)


def download_articles(target_mb):
    """Return a list of cleaned articles with about target_mb megabytes of text."""
    target = int(target_mb * 1_000_000)
    if MY_TEXT_FILE:
        raw = open(MY_TEXT_FILE, encoding="utf-8").read()
        docs = [clean_text(d) for d in raw.split("\n\n")]
    else:
        try:
            from datasets import load_dataset
        except ImportError:
            raise SystemExit("Install the datasets package first:  pip install datasets")
        docs = (clean_text(ex["text"]) for ex in
                load_dataset("wikimedia/wikipedia", "20231101.bn", split="train", streaming=True))
    articles, size = [], 0
    for doc in docs:
        if len(doc) < 200 or bangla_share(doc) < 0.8:        # skip stubs and non-Bangla pages
            continue
        articles.append(doc)
        size += len(doc.encode("utf-8"))
        if size >= target:
            break
    return articles


# Step 1a: download once, then reuse the saved file.
if not os.path.exists(ARTICLES_FILE) or CFG["QUICK_TEST"]:
    t0 = time.time()
    with open(ARTICLES_FILE, "w", encoding="utf-8") as f:
        for a in download_articles(CFG["DATA_MB"]):
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    print(f"articles downloaded and cleaned in {time.time() - t0:.0f}s")
ARTICLES = [json.loads(line) for line in open(ARTICLES_FILE, encoding="utf-8")]

# Step 1b: shuffle the articles with a fixed seed and hold out VAL_FRACTION of them.
order = list(range(len(ARTICLES)))
random.Random(CFG["SEED"]).shuffle(order)
n_val = max(1, int(CFG["VAL_FRACTION"] * len(ARTICLES)))
VAL_TEXT = "\n\n".join(ARTICLES[i] for i in order[:n_val])
TRAIN_TEXT = "\n\n".join(ARTICLES[i] for i in order[n_val:])

print(f"{len(ARTICLES):,} articles | train {len(TRAIN_TEXT):,} characters | "
      f"validation {len(VAL_TEXT):,} characters ({n_val} articles) | "
      f"distinct characters {len(set(TRAIN_TEXT + VAL_TEXT))}")
print("sample:", TRAIN_TEXT[:250].replace("\n", " / "))

# %% [markdown]
# ## 2. Tokenizers
#
# **BPE (written from scratch).** Text is first split into words. A word that follows a
# space is marked with `▁`, so decoding gives back exactly the original text.
# Training starts from single characters and repeatedly merges the most frequent pair of
# neighbouring symbols. Pair counts are updated incrementally with a heap, so learning
# 3,000 tokens takes seconds.
#
# **Character-level**, for comparison: one token per character.

# %%
# A "word" is a run of Bangla letters, a run of digits, or a run of other non-space
# symbols, optionally preceded by one space; a line break is its own word.
PRETOKENIZE = re.compile(r" ?[ঀ-৿‌‍]+| ?[0-9]+| ?[^\sঀ-৿0-9]+|\n")
SPACE = "▁"   # "▁" marks a word that follows a space


def pretokenize(text):
    return [w.replace(" ", SPACE) for w in PRETOKENIZE.findall(text)]


class BPETokenizer:
    name = "bpe"

    def train(self, text, vocab_size):
        # Count every distinct word once, with its frequency.
        words = Counter(pretokenize(text))
        chars = Counter()
        for w, c in words.items():
            for ch in w:
                chars[ch] += c
        self.vocab = ["<unk>"] + sorted(chars)       # start: one token per character
        seqs = [list(w) for w in words]               # each word as a list of symbols
        freqs = list(words.values())

        # Count adjacent symbol pairs, and remember which words contain each pair.
        counts, where = Counter(), defaultdict(set)
        for i, s in enumerate(seqs):
            for p in zip(s, s[1:]):
                counts[p] += freqs[i]
                where[p].add(i)
        heap = [(-c, p) for p, c in counts.items()]   # max-heap of pair counts
        heapq.heapify(heap)

        self.merges = []
        while len(self.vocab) < vocab_size and heap:
            negc, best = heapq.heappop(heap)
            if counts.get(best, 0) != -negc:          # outdated heap entry: skip it
                continue
            if -negc < 2:                             # no pair occurs twice: stop
                break
            a, b = best
            new = a + b
            self.merges.append(best)
            self.vocab.append(new)
            changed = set()
            # Merge the pair in every word that contains it, updating the pair counts.
            for i in list(where[best]):
                s, f = seqs[i], freqs[i]
                for p in zip(s, s[1:]):
                    counts[p] -= f
                    changed.add(p)
                out, j = [], 0
                while j < len(s):
                    if j < len(s) - 1 and s[j] == a and s[j + 1] == b:
                        out.append(new)
                        j += 2
                    else:
                        out.append(s[j])
                        j += 1
                seqs[i] = out
                for p in zip(out, out[1:]):
                    counts[p] += f
                    where[p].add(i)
                    changed.add(p)
            counts.pop(best, None)
            where.pop(best, None)
            for p in changed:
                if counts.get(p, 0) > 0:
                    heapq.heappush(heap, (-counts[p], p))
        self._build_lookups()
        return self

    def _build_lookups(self):
        self.stoi = {t: i for i, t in enumerate(self.vocab)}
        self.rank = {p: r for r, p in enumerate(self.merges)}   # earlier merge = higher priority
        self.cache = {}

    def encode_word(self, w):
        """Apply the learned merges to one word, earliest merge first (cached)."""
        if w not in self.cache:
            s = list(w)
            while len(s) > 1:
                r, k = min((self.rank.get(p, 1 << 30), k) for k, p in enumerate(zip(s, s[1:])))
                if r == 1 << 30:
                    break
                s = s[:k] + [s[k] + s[k + 1]] + s[k + 2:]
            self.cache[w] = [self.stoi.get(t, 0) for t in s]
        return self.cache[w]

    def encode(self, text):
        return [i for w in pretokenize(text) for i in self.encode_word(w)]

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids).replace(SPACE, " ")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab, "merges": self.merges}, f, ensure_ascii=False)

    def load(self, path):
        d = json.load(open(path, encoding="utf-8"))
        self.vocab, self.merges = d["vocab"], [tuple(m) for m in d["merges"]]
        self._build_lookups()
        return self


class CharTokenizer:
    name = "char"

    def train(self, text, vocab_size=None):
        self.vocab = ["<unk>"] + sorted(set(text))
        self.stoi = {t: i for i, t in enumerate(self.vocab)}
        return self

    def encode(self, text):
        return [self.stoi.get(c, 0) for c in text]

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)


# Step 2a: learn the BPE vocabulary (from training text only) and the character vocabulary.
t0 = time.time()
BPE = BPETokenizer().train(TRAIN_TEXT[:CFG["TOKENIZER_TRAIN_CHARS"]], CFG["VOCAB_SIZE"])
BPE.save("model/bpe_tokenizer.json")
CHAR = CharTokenizer().train(TRAIN_TEXT)
print(f"BPE: {len(BPE.vocab)} tokens ({len(BPE.merges)} merges, {time.time() - t0:.0f}s) | "
      f"character-level: {len(CHAR.vocab)} tokens")

# Step 2b: encode the training and validation text with both tokenizers.
DATA = {}
for tok in (BPE, CHAR):
    t0 = time.time()
    train_ids = torch.tensor(tok.encode(TRAIN_TEXT), dtype=torch.long)
    val_ids = torch.tensor(tok.encode(VAL_TEXT), dtype=torch.long)
    DATA[tok.name] = dict(train=train_ids, val=val_ids, vocab=len(tok.vocab),
                          chars_per_token=len(VAL_TEXT) / len(val_ids))
    print(f"{tok.name:4s}: {len(train_ids):>10,} train tokens | {len(val_ids):>8,} validation tokens | "
          f"{DATA[tok.name]['chars_per_token']:.2f} characters per token ({time.time() - t0:.0f}s)")

longest = sorted(BPE.vocab[1:], key=len, reverse=True)[:12]
print("longest BPE tokens (whole words learned):", [t.replace(SPACE, "_") for t in longest])

# %% [markdown]
# ## 3. Model: a GPT with rotary position embeddings and a KV-cache
#
# * **Rotary embeddings (RoPE)** encode position by rotating query and key vectors.
# * **Pre-norm blocks**: LayerNorm → attention → residual, then LayerNorm → MLP → residual.
# * **Weight tying**: the output layer shares its weights with the token embedding.
# * **KV-cache**: during generation, keys and values of earlier tokens are stored, so each
#   new token needs one short forward step instead of re-reading the whole context.

# %%
def rope_tables(head_dim, max_len, base=10000.0):
    """Precompute the rotation angles used by rotary position embeddings."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_len).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate each pair of features (x1, x2) by the angle of its position."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.n_head, self.head_dim = n_head, n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)   # queries, keys, values at once
        self.proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x, cos, sin, cache=None, return_attn=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, heads, T, head_dim)
        q, k, v = (z.view(B, T, self.n_head, self.head_dim).transpose(1, 2) for z in (q, k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        past = 0                                   # number of cached earlier tokens
        if cache is not None:
            if cache.get("k") is not None:
                past = cache["k"].shape[2]
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v

        attn = None
        if return_attn:                            # explicit version, to inspect the weights
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            causal = torch.ones(T, k.shape[2], dtype=torch.bool, device=x.device).tril(diagonal=past)
            attn = scores.masked_fill(~causal, float("-inf")).softmax(dim=-1)
            y = attn @ v
        else:                                      # fast fused version
            y = F.scaled_dot_product_attention(q, k, v, is_causal=(past == 0 and T > 1))
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), attn


class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head)
        self.mlp = nn.Sequential(nn.Linear(n_embd, 4 * n_embd, bias=False), nn.GELU(),
                                 nn.Linear(4 * n_embd, n_embd, bias=False))

    def forward(self, x, cos, sin, cache=None, return_attn=False):
        a, attn = self.attn(self.ln1(x), cos, sin, cache, return_attn)
        x = x + a                                  # residual connection around attention
        x = x + self.mlp(self.ln2(x))              # residual connection around the MLP
        return x, attn


class GPT(nn.Module):
    def __init__(self, vocab_size, n_layer, n_embd, n_head, block_size):
        super().__init__()
        self.block_size = block_size
        self.emb = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.ModuleList(Block(n_embd, n_head) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.head.weight = self.emb.weight         # weight tying
        cos, sin = rope_tables(n_embd // n_head, 2 * block_size)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        # GPT-2 style initialisation; residual output layers are scaled down with depth.
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def n_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        return n - self.emb.weight.numel() if non_embedding else n

    def forward(self, idx, targets=None, caches=None, pos0=0, return_attn=False):
        T = idx.shape[1]
        cos, sin = self.cos[pos0:pos0 + T], self.sin[pos0:pos0 + T]   # positions pos0 .. pos0+T-1
        x = self.emb(idx)
        attns = []
        for i, block in enumerate(self.blocks):
            x, attn = block(x, cos, sin, None if caches is None else caches[i], return_attn)
            attns.append(attn)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss, attns

    @torch.no_grad()
    def generate(self, idx, max_new, temperature=0.8, top_k=40, greedy=False, use_cache=True, gen=None):
        """Continue the token sequence idx; stops at the context length."""
        self.eval()
        max_new = min(max_new, self.block_size - idx.shape[1])
        caches = [dict() for _ in self.blocks] if use_cache else None
        logits = self(idx, caches=caches)[0]
        for _ in range(max_new):
            last = logits[:, -1, :]
            if greedy:
                nxt = last.argmax(dim=-1, keepdim=True)
            else:
                last = last / temperature
                kth = torch.topk(last, min(top_k, last.size(-1))).values[:, [-1]]
                last = last.masked_fill(last < kth, float("-inf"))     # keep the top_k tokens
                nxt = torch.multinomial(last.softmax(dim=-1), 1, generator=gen)
            pos = idx.shape[1]
            idx = torch.cat([idx, nxt], dim=1)
            logits = self(nxt, caches=caches, pos0=pos)[0] if use_cache else self(idx)[0]
        return idx

# %% [markdown]
# ## 4. Tests (run before any training)

# %%
# Tokenizers: decoding must give back exactly the original text.
for tok in (BPE, CHAR):
    sample = VAL_TEXT[:20000]
    assert tok.decode(tok.encode(sample)) == sample, f"{tok.name}: round trip failed"

# Model: a future token must never change the output at an earlier position (causality).
_m = GPT(50, n_layer=2, n_embd=32, n_head=2, block_size=16)
_x = torch.randint(0, 50, (1, 12))
_y = _x.clone()
_y[0, 8:] = (_y[0, 8:] + 1) % 50
assert torch.allclose(_m(_x)[0][:, :8], _m(_y)[0][:, :8], atol=1e-5), "future tokens leak into the past"

# KV-cache: generating with the cache must give exactly the same tokens as without it.
assert torch.equal(_m.generate(_x[:, :4], 10, greedy=True, use_cache=True),
                   _m.generate(_x[:, :4], 10, greedy=True, use_cache=False)), "KV-cache changes the output"

# Explicit attention: same output as the fused version, and each row of weights sums to 1.
with torch.no_grad():
    _logits, _, _attn = _m(_x, return_attn=True)
    assert torch.allclose(_logits, _m(_x)[0], atol=1e-5)
assert torch.allclose(_attn[0].sum(-1), torch.ones(1))
print("all tests passed: tokenizer round trip, causality, KV-cache, attention weights")

# %% [markdown]
# ## 5. Training
#
# * Batches are random windows of `BLOCK + 1` tokens from the training text.
# * Learning rate: linear warm-up, then cosine decay to 10% of the peak.
# * AdamW with weight decay on matrices only, and gradient-norm clipping at 1.0.
# * Every run uses the same seed, number of steps, batch size and context length.
# * A checkpoint is saved every `CKPT_EVERY` steps; a finished run is loaded, not retrained.
# * At the end, the loss is measured exactly on **all** validation tokens, and on an equally
#   large slice of training text in the same way, so the two can be compared fairly.

# %%
def get_batch(data, gen):
    """Random training windows: x = tokens, y = the same tokens shifted by one."""
    ix = torch.randint(0, len(data) - CFG["BLOCK"] - 1, (CFG["BATCH"],), generator=gen)
    x = torch.stack([data[i:i + CFG["BLOCK"]] for i in ix])
    y = torch.stack([data[i + 1:i + CFG["BLOCK"] + 1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def quick_loss(model, data):
    """Mean loss on EVAL_BATCHES fixed random batches (used to monitor training)."""
    model.eval()
    gen = torch.Generator().manual_seed(0)          # the same batches at every check
    losses = [model(*get_batch(data, gen))[1].item() for _ in range(CFG["EVAL_BATCHES"])]
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def full_loss(model, data, batch=64):
    """Exact mean loss over ALL tokens of `data`, in non-overlapping windows."""
    model.eval()
    T = CFG["BLOCK"]
    n = (len(data) - 1) // T
    x_all = data[:n * T].view(n, T)
    y_all = data[1:n * T + 1].view(n, T)
    total, count = 0.0, 0
    for i in range(0, n, batch):
        x, y = x_all[i:i + batch].to(DEVICE), y_all[i:i + batch].to(DEVICE)
        logits = model(x)[0]
        total += F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item()
        count += y.numel()
    model.train()
    return total / count


def lr_at(step):
    """Linear warm-up, then cosine decay from LR to MIN_LR_FRAC * LR."""
    if step < CFG["WARMUP"]:
        return CFG["LR"] * (step + 1) / CFG["WARMUP"]
    progress = (step - CFG["WARMUP"]) / max(1, CFG["STEPS"] - CFG["WARMUP"])
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return CFG["LR"] * (CFG["MIN_LR_FRAC"] + (1 - CFG["MIN_LR_FRAC"]) * cosine)


def train_run(name, tok_name, size):
    """Train one model. Returns (model, results). Skips finished runs, resumes stopped ones."""
    res_path = f"results/run_{name}_{CFG['VERSION']}.json"
    ckpt_path = f"ckpt/{name}_{CFG['VERSION']}.pt"
    d = DATA[tok_name]
    torch.manual_seed(CFG["SEED"])
    model = GPT(d["vocab"], block_size=CFG["BLOCK"], **CFG["SIZES"][size]).to(DEVICE)

    if os.path.exists(res_path) and os.path.exists(ckpt_path) and not CFG["QUICK_TEST"]:
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE)["model"])
        print(f"[{name}] already trained: loaded")
        return model, json.load(open(res_path))

    # Weight decay on matrices only (not on LayerNorm parameters).
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": CFG["WEIGHT_DECAY"]},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=CFG["LR"], betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(CFG["SEED"])     # controls which batches are drawn
    hist, step, elapsed = {"step": [], "train": [], "val": []}, 0, 0.0

    if os.path.exists(ckpt_path) and not CFG["QUICK_TEST"]:   # resume an interrupted run
        ck = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        hist, step, elapsed = ck["hist"], ck["step"], ck["elapsed"]
        print(f"[{name}] resuming at step {step}")

    print(f"[{name}] {model.n_params() / 1e6:.2f}M parameters "
          f"({model.n_params(True) / 1e6:.2f}M non-embedding) | tokenizer: {tok_name}")
    model.train()
    t0, window = time.time() - elapsed, []
    while step < CFG["STEPS"]:
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        x, y = get_batch(d["train"], gen)
        loss = model(x, y)[1]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["GRAD_CLIP"])
        opt.step()
        window.append(loss.item())
        step += 1

        if step == 20 and elapsed == 0:                    # early time estimate
            sec = (time.time() - t0) / 20
            print(f"[{name}] {sec:.3f} s/step -> about {sec * CFG['STEPS'] / 60:.0f} min for this run")
        if step % CFG["EVAL_EVERY"] == 0 or step == CFG["STEPS"]:
            hist["step"].append(step)
            hist["train"].append(float(np.mean(window)))    # mean training loss since last check
            hist["val"].append(quick_loss(model, d["val"]))
            window = []
            print(f"[{name}] step {step:5d} | train {hist['train'][-1]:.3f} | "
                  f"val {hist['val'][-1]:.3f} | {(time.time() - t0) / 60:.1f} min")
        if step % CFG["CKPT_EVERY"] == 0 or step == CFG["STEPS"]:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(),
                        "hist": hist, "step": step, "elapsed": time.time() - t0}, ckpt_path)

    # Final evaluation: exact loss on the whole validation set, and on an equally large
    # slice of training text measured the same way.
    minutes = (time.time() - t0) / 60
    val = full_loss(model, d["val"])
    train = full_loss(model, d["train"][:len(d["val"])])
    to_bpc = 1.0 / (d["chars_per_token"] * math.log(2))      # nats/token -> bits/character
    res = dict(name=name, tokenizer=tok_name, size=size, **CFG["SIZES"][size],
               params=model.n_params(), non_embedding_params=model.n_params(True),
               steps=CFG["STEPS"], tokens_seen=CFG["STEPS"] * CFG["BATCH"] * CFG["BLOCK"],
               epochs=CFG["STEPS"] * CFG["BATCH"] * CFG["BLOCK"] / len(d["train"]),
               val_loss=val, train_loss=train, gap=val - train,
               val_bpc=val * to_bpc, train_bpc=train * to_bpc, minutes=minutes, hist=hist)
    json.dump(res, open(res_path, "w"), indent=1)
    print(f"[{name}] final (all tokens): val {val:.3f} | train {train:.3f} | "
          f"val bits/char {res['val_bpc']:.3f}")
    return model, res

# %% [markdown]
# ## 6. Experiments
#
# 1. **Scaling**: every model size is trained on the same data with the same compute.
# 2. **Tokenizer**: BPE vs character-level, same model size (`small`) and same compute.
#
# Losses per token are not comparable across tokenizers, so the comparisons use
# **bits per character** = loss per token ÷ characters per token ÷ ln 2.

# %%
T_ALL = time.time()
RUNS, MODELS = {}, {}
for size in CFG["SIZES"]:
    MODELS[f"bpe_{size}"], RUNS[f"bpe_{size}"] = train_run(f"bpe_{size}", "bpe", size)
MODELS["char_small"], RUNS["char_small"] = train_run("char_small", "char", "small")
TRAIN_MINUTES = (time.time() - T_ALL) / 60
print(f"all training done in {TRAIN_MINUTES:.1f} min")

# %% [markdown]
# ## 7. Results

# %%
# Table of every run (exact losses over all tokens).
print(f"{'run':12s} {'params':>10s} {'non-emb':>10s} {'epochs':>7s} {'val loss':>9s} "
      f"{'train loss':>10s} {'gap':>6s} {'val bits/char':>14s}")
for k, r in RUNS.items():
    print(f"{k:12s} {r['params']:10,d} {r['non_embedding_params']:10,d} {r['epochs']:7.1f} "
          f"{r['val_loss']:9.3f} {r['train_loss']:10.3f} {r['gap']:6.3f} {r['val_bpc']:14.3f}")

# Scaling law: bits/char = a * N^slope, fitted on the BPE models (N = non-embedding parameters).
SCALE = [RUNS[f"bpe_{s}"] for s in CFG["SIZES"]]
N = np.array([r["non_embedding_params"] for r in SCALE], float)
L = np.array([r["val_bpc"] for r in SCALE])
slope, intercept = np.polyfit(np.log(N), np.log(L), 1)
print(f"\nscaling fit over {len(N)} sizes: bits/char = {math.exp(intercept):.2f} * N^({slope:.3f})")

bpe_s, chr_s = RUNS["bpe_small"], RUNS["char_small"]
TOK_GAIN = 100 * (1 - bpe_s["val_bpc"] / chr_s["val_bpc"])
print(f"tokenizer comparison (small model, equal compute): BPE {bpe_s['val_bpc']:.3f} vs "
      f"character-level {chr_s['val_bpc']:.3f} bits/char ({TOK_GAIN:.1f}% lower with BPE)")

# Figure: training curves, scaling law, tokenizer comparison.
blues = ["#a9cdf2", "#6aa6e6", "#2a78d6", "#0b3f8a"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for s, c in zip(CFG["SIZES"], blues[-len(CFG["SIZES"]):]):
    r = RUNS[f"bpe_{s}"]
    ax[0].plot(r["hist"]["step"], r["hist"]["val"], color=c,
               label=f"{s} ({r['non_embedding_params'] / 1e6:.2f}M)")
ax[0].set(xlabel="step", ylabel="validation loss (nats/token)", title="Training curves (BPE)")
ax[0].legend()
ax[1].loglog(N, L, "o", color="#0b3f8a", ms=8)
grid = np.geomspace(N.min() / 1.5, N.max() * 1.5, 50)
ax[1].loglog(grid, math.exp(intercept) * grid ** slope, "--", color="#6b6b66",
             label=f"fit: slope {slope:.3f}")
ax[1].set(xlabel="non-embedding parameters", ylabel="validation bits per character", title="Scaling law")
ax[1].legend()
for k, c, label in (("bpe_small", "#2a78d6", "BPE"), ("char_small", "#eb6834", "character-level")):
    r = RUNS[k]
    to_bpc = 1.0 / (DATA[r["tokenizer"]]["chars_per_token"] * math.log(2))
    ax[2].plot(r["hist"]["step"], np.array(r["hist"]["val"]) * to_bpc, color=c, label=label)
ax[2].set(xlabel="step (equal compute)", ylabel="validation bits per character",
          title="Tokenizer comparison (small model)")
ax[2].legend()
plt.tight_layout()
plt.savefig("figures/results.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 8. Analysis: attention
#
# **Previous-token heads.** For every head we measure, on validation text, the average
# attention weight a token puts on the token just before it. A score near 1 means the head
# mostly "looks one step back", a pattern also found in large language models.
#
# Matplotlib cannot draw Bangla conjuncts correctly, so the heat maps use token positions;
# the tokens themselves are printed below the figure.

# %%
MAIN_NAME = f"bpe_{list(CFG['SIZES'])[-1]}"        # the largest model is the main model
MAIN = MODELS[MAIN_NAME]

# Average attention on the previous token, per layer and head, over 16 validation windows.
with torch.no_grad():
    x, _ = get_batch(DATA["bpe"]["val"], torch.Generator().manual_seed(1))
    attns = MAIN(x[:16], return_attn=True)[2]
PREV = np.array([a.diagonal(offset=-1, dim1=-2, dim2=-1).mean(dim=(0, 2)).cpu().numpy() for a in attns])
print("previous-token score (rows = layers, columns = heads):")
print(np.round(PREV, 2))
layer, head = np.unravel_index(PREV.argmax(), PREV.shape)
print(f"strongest previous-token head: layer {layer}, head {head} (score {PREV.max():.2f})")

# Heat maps for one sentence, last layer.
SENTENCE = "বাংলাদেশের রাজধানী ঢাকা একটি বড় শহর।"
ids = BPE.encode(SENTENCE)
with torch.no_grad():
    A = MAIN(torch.tensor([ids], device=DEVICE), return_attn=True)[2][-1][0].cpu().numpy()
fig, axes = plt.subplots(1, A.shape[0], figsize=(3.2 * A.shape[0], 3.2))
for h, axh in enumerate(np.atleast_1d(axes)):
    axh.imshow(A[h], cmap="viridis", vmin=0, vmax=1)
    axh.set(title=f"head {h} (prev-token {PREV[-1, h]:.2f})", xlabel="key position", ylabel="query position")
plt.tight_layout()
plt.savefig("figures/attention.png", dpi=150, bbox_inches="tight")
plt.show()
print("tokens:", {i: BPE.vocab[t].replace(SPACE, "_") for i, t in enumerate(ids)})

# %% [markdown]
# ## 9. Text generation and KV-cache speed

# %%
PROMPTS = ["বাংলাদেশ", "ঢাকা শহরের", "রবীন্দ্রনাথ ঠাকুর", "বিজ্ঞান", "নদী"]
gen = torch.Generator(device=DEVICE).manual_seed(CFG["SEED"])
SAMPLES = []
for p in PROMPTS:
    ids = torch.tensor([BPE.encode(p)], device=DEVICE)
    text = BPE.decode(MAIN.generate(ids, 80, temperature=0.8, top_k=40, gen=gen)[0].tolist())
    SAMPLES.append(text)
    print(f"\n>>> {text}")
with open("results/samples.txt", "w", encoding="utf-8") as f:
    f.write("\n\n---\n\n".join(SAMPLES))

# KV-cache speed, measured on the CPU (on a GPU a model this small is limited by
# launch overhead, which hides the effect).
cpu_model = GPT(DATA["bpe"]["vocab"], block_size=CFG["BLOCK"], **CFG["SIZES"][RUNS[MAIN_NAME]["size"]])
cpu_model.load_state_dict({k: v.cpu() for k, v in MAIN.state_dict().items()})
ids = torch.tensor([BPE.encode(PROMPTS[0])])
SPEED = {}
for use_cache in (False, True):
    cpu_model.generate(ids, 8, greedy=True, use_cache=use_cache)          # warm-up
    t0 = time.time()
    for _ in range(3):
        cpu_model.generate(ids, CFG["BLOCK"], greedy=True, use_cache=use_cache)
    SPEED["with_cache" if use_cache else "without_cache"] = (time.time() - t0) / 3 * 1000
print(f"\nCPU time to generate {CFG['BLOCK'] - ids.shape[1]} tokens: "
      f"{SPEED['without_cache']:.0f} ms without cache, {SPEED['with_cache']:.0f} ms with cache "
      f"({SPEED['without_cache'] / SPEED['with_cache']:.1f}x faster)")

# %% [markdown]
# ## 10. Save the model and a summary of every number

# %%
torch.save({"model": MAIN.state_dict(), "config": CFG["SIZES"][RUNS[MAIN_NAME]["size"]],
            "block_size": CFG["BLOCK"], "vocab_size": DATA["bpe"]["vocab"]}, "model/banglagpt.pt")

SUMMARY = dict(
    device=DEVICE, torch=torch.__version__,
    config=CFG,
    data=dict(articles=len(ARTICLES), val_articles=n_val, train_characters=len(TRAIN_TEXT),
              val_characters=len(VAL_TEXT), train_tokens_bpe=len(DATA["bpe"]["train"]),
              chars_per_token={k: round(v["chars_per_token"], 3) for k, v in DATA.items()}),
    runs={k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in r.items() if kk != "hist"}
          for k, r in RUNS.items()},
    scaling_fit=dict(sizes=len(N), slope=round(slope, 4), coefficient=round(math.exp(intercept), 4)),
    tokenizer_gain_percent=round(TOK_GAIN, 1),
    previous_token_score=np.round(PREV, 3).tolist(),
    kv_cache_cpu_ms={k: round(v, 1) for k, v in SPEED.items()},
    training_minutes=round(TRAIN_MINUTES, 1),
)
with open("results/summary.json", "w", encoding="utf-8") as f:
    json.dump(SUMMARY, f, indent=1, ensure_ascii=False)
with open("results/history.json", "w") as f:
    json.dump({k: r["hist"] for k, r in RUNS.items()}, f)
print(json.dumps({k: SUMMARY[k] for k in ("scaling_fit", "tokenizer_gain_percent",
                                          "kv_cache_cpu_ms", "training_minutes")}, indent=1))
print("done. Results in results/, figures in figures/, model and tokenizer in model/.")

# %% [markdown]
# ## 11. Optional: web demo
#
# Set `RUN_DEMO = True` to start a small web page where anyone can type Bangla text and
# see the model continue it. In Colab, Gradio prints a public link.

# %%
RUN_DEMO = False

if RUN_DEMO:
    import gradio as gr

    def continue_text(prompt, length, temperature):
        ids = torch.tensor([BPE.encode(prompt.strip() or "বাংলাদেশ")], device=DEVICE)
        out = MAIN.generate(ids, int(length), temperature=float(temperature), top_k=40)
        return BPE.decode(out[0].tolist())

    gr.Interface(fn=continue_text,
                 inputs=[gr.Textbox(label="Bangla prompt", value="বাংলাদেশ"),
                         gr.Slider(10, 120, value=60, step=10, label="new tokens"),
                         gr.Slider(0.3, 1.5, value=0.8, step=0.1, label="temperature")],
                 outputs=gr.Textbox(label="BanglaGPT continuation"),
                 title="BanglaGPT",
                 description="A small Bangla language model trained from scratch on Bangla Wikipedia.",
                 ).launch(share=True)
