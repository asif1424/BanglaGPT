# BanglaGPT: a small Bangla language model built from scratch

A GPT-style language model for **Bangla**, with every part written from scratch in plain
PyTorch: a byte-pair-encoding tokenizer, a transformer with rotary position embeddings and a
KV-cache, the training loop, and the evaluation. Trained on 30 MB of Bangla Wikipedia, it is
used to study three questions:

1. **Scaling:** how does the loss fall as the model grows, with data fixed?
2. **Tokenization:** how much does BPE help over character-level tokens for Bangla?
3. **Interpretability:** do specialised attention heads appear, even in a 3M-parameter model?

The whole notebook runs in about 15 minutes on a free Colab GPU (about 2 hours on a CPU).

![Results](figures/results.png)

## Quick start

**In Colab (easiest):** open `BanglaGPT.ipynb` in Colab, choose *Runtime → Change runtime type
→ T4 GPU*, then *Runtime → Run all*.

**Locally:**

```bash
git clone https://github.com/asif1424/BanglaGPT.git
cd BanglaGPT
pip install -r requirements.txt
python banglagpt.py
```

Set `QUICK_TEST=1` to run a one-minute check of the whole pipeline:
`QUICK_TEST=1 python banglagpt.py`.

## What is built from scratch

| Part | Details |
|---|---|
| **Data** | Bangla Wikipedia via Hugging Face, cleaned (Unicode NFC, Bangla script, digits, punctuation); 1,545 articles, 11.3M characters; **split by article** (5% held out, fixed seed) |
| **Tokenizer** | Byte-pair encoding with incremental pair counts and a heap (3,000 tokens learned in 5 s); exact round trip; plus a character-level tokenizer for comparison |
| **Model** | Decoder-only transformer: pre-norm blocks, multi-head causal self-attention, **rotary position embeddings**, GELU MLP, weight tying, GPT-2 initialisation |
| **Generation** | Top-k sampling with temperature and a **KV-cache** |
| **Training** | AdamW (weight decay on matrices only), linear warm-up + cosine decay, gradient clipping, checkpoints with exact resume |
| **Evaluation** | Exact loss over every validation token, reported in nats/token and **bits per character** (comparable across tokenizers) |
| **Tests** | Tokenizer round trip, causality (no information from future tokens), KV-cache gives identical output, attention weights sum to one |

## Results

All runs use the same data, seed and compute: 8,000 steps of 32 × 128 tokens
(about 10 passes over the 3.4M training tokens). Losses are exact, over all 242,640
validation tokens. Full output: [`results/training_log.txt`](results/training_log.txt).

### 1. Scaling: bigger is better, until data runs out

| Model | Layers × width | Non-embedding parameters | Validation bits/char | Train–validation gap (nats) |
|---|---|---|---|---|
| tiny | 2 × 64 | 0.10M | 2.016 | 0.06 |
| small | 3 × 96 | 0.33M | 1.861 | 0.18 |
| medium | 4 × 128 | 0.79M | 1.770 | 0.29 |
| large | 6 × 192 | 2.66M | **1.713** | 0.60 |

A power-law fit gives bits/char ≈ 3.55 · N<sup>−0.050</sup>. Every larger model is better,
but the gains shrink and the largest model lies above the fitted line. The growing
train–validation gap shows why: with the data fixed, the larger models begin to memorise
the training text. The experiment is **data-limited**, which is the situation the Chinchilla
scaling laws describe: model size and data must grow together. Four small models can only
show the trend; they do not estimate a general exponent.

### 2. Tokenization: BPE is 12.6% better than characters

At the same model size (`small`) and the same compute, BPE reaches **1.861 bits per
character** against **2.130** for character-level tokens. A BPE token covers 3.1 characters on
average, so the model sees about three times more text per step. The learned vocabulary
contains whole words such as বিশ্ববিদ্যালয়ের ("of the university"), প্রত্নতাত্ত্বিক
("archaeological") and যুক্তরাষ্ট্রের ("of the United States").

### 3. A previous-token head emerges

For each head, the *previous-token score* is the average attention a token puts on the token
just before it (measured on validation text). In the large model:

| Layer | Head 0 | Head 1 | Head 2 | Head 3 | Head 4 | Head 5 |
|---|---|---|---|---|---|---|
| 0 | 0.36 | 0.06 | 0.09 | 0.03 | 0.03 | 0.07 |
| 1 | 0.17 | 0.11 | 0.21 | 0.21 | 0.18 | 0.16 |
| 2 | 0.08 | 0.06 | 0.20 | 0.16 | 0.11 | 0.11 |
| 3 | 0.09 | 0.08 | 0.10 | 0.07 | 0.11 | 0.18 |
| 4 | 0.50 | 0.11 | 0.50 | **0.77** | 0.12 | 0.26 |
| 5 | 0.11 | 0.27 | 0.18 | 0.03 | 0.03 | 0.17 |

**Layer 4, head 3** puts 77% of its attention on the previous token, and two more heads in
the same layer score 0.50. Such *previous-token heads* are a known building block of larger
language models (they feed the "induction heads" that copy patterns), and here they appear
in a model of 3 million parameters. The heat maps in [`figures/attention.png`](figures/attention.png)
show the last layer (layer 5) on one sentence; the strong previous-token heads are in layer 4.

### 4. KV-cache: 3.8× faster generation

Generating 127 tokens on a CPU takes 1,659 ms without the cache and 434 ms with it. A test
confirms that both give identical tokens. (On a GPU a model this small is limited by kernel
launch overhead, so the speed-up is measured on the CPU.)

### 5. Generated text

Prompt **"ঢাকা শহরের"** ("of Dhaka city"), large model, temperature 0.8:

> ঢাকা শহরের উপকেন্দ্রে অবস্থিত। এটি ভারতের বৃহত্তম শহর এবং ২০১১ সালের তথ্য অনুসারে, বিশ্বের তৃতীয় বৃহত্তম শহর ...
>
> অর্থনীতি
> ভারতের অন্যতম প্রধান প্রধানত কয়লা এবং ...

The model has learned the form of a Wikipedia article: section headings such as অর্থনীতি
("economy"), dates, census phrases and lists. Short stretches are grammatical, but the facts are
invented, as expected at this size. More samples: [`results/samples.txt`](results/samples.txt).

## What I learned

- **Data limits small models quickly.** With 3.4M tokens, a 2.7M-parameter model already
  overfits; a fair scaling study must grow the data with the model.
- **Evaluation details change conclusions.** In an earlier run, the validation set was the
  last 5% of the corpus, whose articles cover different topics; the tiny model's validation
  loss was then 0.44 above its training loss. Splitting by article and measuring both losses
  the same way, over all tokens, brings that gap to 0.06.
- **Compare tokenizers per character, not per token.** Per-token losses of BPE and
  character models are not comparable; bits per character is.
- **Interpretability is possible at small scale.** A single number per head was enough to find
  a previous-token head.

## Limitations

- Small models (up to 3.2M parameters) and a small corpus (11M characters of Wikipedia), so
  the generated text is not factually reliable.
- One seed per configuration; differences between neighbouring model sizes are not tested
  for statistical significance.
- The scaling fit uses four points in a data-limited regime.
- Bangla conjuncts cannot be drawn by Matplotlib, so attention maps use token positions
  (the tokens are printed in the notebook).

## Repository contents

| File | Description |
|---|---|
| `BanglaGPT.ipynb` | The notebook, with the outputs of the run reported above (Colab, T4 GPU) |
| `banglagpt.py` | The same code as a Python script |
| `figures/results.png` | Training curves, scaling law, tokenizer comparison |
| `figures/attention.png` | Attention maps, last layer of the large model |
| `results/training_log.txt` | Complete console output of the run |
| `results/samples.txt` | Generated text for five prompts |
| `requirements.txt` | Python dependencies |

Running the notebook also creates `model/` (trained model and tokenizer), `ckpt/`
(checkpoints) and `results/summary.json` (every number of the run).

## Optional web demo

Set `RUN_DEMO = True` in the last cell to start a Gradio page where anyone can type a Bangla
prompt and see the model continue it; in Colab it prints a public link.

## Citation

```bibtex
@software{rahaman2026banglagpt,
  author = {Rahaman, Asifur},
  title  = {BanglaGPT: a small Bangla language model built from scratch},
  year   = {2026},
  url    = {https://github.com/asif1424/BanglaGPT}
}
```

## Licence

MIT — see [`LICENSE`](LICENSE). The training data, Bangla Wikipedia, is available under
CC BY-SA 4.0.
