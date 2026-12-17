# Module 0: Transformers from Scratch — Abstractive Dialogue Summarization

A PyTorch **encoder–decoder Transformer built from first principles** (random initialization, no pretrained weights, no pretrained tokenizer) that summarizes chat conversations from the [SAMSum](https://huggingface.co/datasets/knkarthick/samsum) dataset.

The project started as a vanilla Transformer. It then went through a diagnose-and-fix cycle: the baseline hallucinated names, truncated most of its inputs, and ignored the encoder. Each failure was measured, traced to a root cause, and fixed with a specific technique. The final model is a **Pre-LN, asymmetric, weight-tied Transformer with a Pointer-Generator copy head, speaker-aware inputs and beam-search decoding**.

> **Status:** the architecture, data pipeline, diagnostics and training runs are complete. A formal held-out **ROUGE evaluation on the test set has not been run yet** (see [Roadmap](#-roadmap--known-limitations)). All numbers below are cross-entropy / perplexity / token accuracy from the training logs, plus qualitative samples.

---

## 📑 Table of Contents

1. [Project Overview](#-project-overview)
2. [Final Architecture (Updated Diagram)](#-final-architecture-updated-diagram)
3. [Dataset & Preprocessing](#-dataset--preprocessing)
4. [The Journey: Vanilla Transformer → Final Model](#-the-journey-vanilla-transformer--final-model)
5. [Issues Faced & Concepts Used to Fix Them (Summary Table)](#-issues-faced--concepts-used-to-fix-them)
6. [Detailed Description of Every Update](#-detailed-description-of-every-update)
7. [Diagnostic Audits](#-diagnostic-audits)
8. [Model-Size Experiments & Results](#-model-size-experiments--results)
9. [Qualitative Results: Before vs After](#-qualitative-results-before-vs-after)
10. [Training Recipe](#-training-recipe)
11. [Inference](#-inference)
12. [Repository Structure](#-repository-structure)
13. [Getting Started](#-getting-started)
14. [Roadmap & Known Limitations](#-roadmap--known-limitations)
15. [License](#-license)

---

## 📌 Project Overview

**Task:** abstractive summarization of multi-speaker chat dialogues. Given a conversation such as

```text
Amanda: I baked cookies. Do you want some?
Jerry: Sure!
Amanda: I'll bring you tomorrow :-)
```

the model generates a *new* sentence, not a copy of an input line:

```text
Amanda baked cookies and will bring Jerry some tomorrow.
```

**Constraints that shaped every decision**

| Constraint | Detail |
| :--- | :--- |
| From scratch | No pretrained weights (BERT/T5/BART/GPT), no pretrained tokenizer, no inference API. |
| Local hardware | Intel i7, 16 GB RAM, **RTX 4060 Laptop GPU (8 GB VRAM)**, Windows. Large runs were later moved to Kaggle (2× Tesla T4). |
| Data hygiene | Tokenizer trained **only** on the training split; no dialogue shared between splits. |
| Diagnose first | Verify data alignment, masks and gradient flow before adding model capacity. |

---

## 🏛️ Final Architecture (Updated Diagram)

### End-to-end system

```mermaid
flowchart TD
    subgraph DATA["Data pipeline (text_processing_p2.ipynb)"]
        RAW["SAMSum raw JSON<br/>train 14,731 / val 818 / test 819"] --> CLEAN["Whitespace clean, drop degenerate rows, de-duplicate"]
        CLEAN --> LEAK["Cross-split leakage removal<br/>val 818 to 771, test 814 to 768"]
        LEAK --> FMT["DialogueFormatter<br/>speaker_N and turn tags"]
        FMT --> TOK["WordPiece tokenizer<br/>8,000 vocab, 15 special tokens,<br/>trained on train split only"]
        TOK --> DL["Dataset + dynamic-padding DataLoader<br/>MAX_SRC_LEN 400 / MAX_TGT_LEN 80"]
    end

    subgraph MODEL["Model (model_training_p3.ipynb)"]
        DL --> EMB["Shared token embedding<br/>x sqrt d_model + positional encoding<br/>tied across encoder, decoder, output head"]
        EMB --> ENC["Encoder: N Pre-LN blocks<br/>self-attention + FFN"]
        ENC -->|"keys / values"| DEC["Decoder: M Pre-LN blocks<br/>causal self-attn, cross-attn, FFN"]
        EMB -->|"shifted target"| DEC
        DEC --> HEAD["Tied linear head + softmax<br/>P_vocab"]
        DEC -->|"cross-attention weights alpha"| COPY["Copy distribution<br/>over source tokens"]
        DEC -->|"context h*, state s, embedding x"| PGEN["p_gen switch<br/>sigmoid of linear 3 x d_model to 1"]
        HEAD --> MIX["Final distribution<br/>p_gen * P_vocab + (1 - p_gen) * scatter_add of alpha"]
        COPY --> MIX
        PGEN --> MIX
    end

    subgraph RUN["Training and inference"]
        MIX --> LOSS["NLL loss on mixture, PAD ignored"]
        LOSS --> OPT["AdamW + warmup/cosine LR + grad clip<br/>early stopping, patience 3"]
        MIX --> BEAM["Beam search<br/>width 4, length penalty, repetition penalty,<br/>no-repeat 3-gram"]
        BEAM --> OUT["Abstractive summary"]
    end
```

### Inside one decoding step (Pointer-Generator)

```mermaid
flowchart LR
    S["Decoder state s_t"] --> PV["P_vocab: softmax over 8,000 subwords"]
    E["Encoder states h_i"] --> A["Cross-attention alpha_t,i over source positions"]
    S --> A
    A --> H["Context vector h*_t"]
    H --> G["p_gen = sigmoid(W [h*_t, s_t, x_t] + b)"]
    S --> G
    X["Current input embedding x_t"] --> G
    PV --> F["P(w) = p_gen * P_vocab(w) + (1 - p_gen) * sum of alpha_t,i where x_i = w"]
    A --> F
    G --> F
    F --> W["Next token: generated or copied from the dialogue"]
```

### Vanilla vs final

| Component | Vanilla baseline | Final model |
| :--- | :--- | :--- |
| Norm placement | Post-LN | **Pre-LN** |
| Depth | 4 encoder / 4 decoder (symmetric) | **Asymmetric**, encoder deeper than decoder (e.g. 6/2, 8/4, 10/6) |
| Embeddings | 3 separate tables | **One shared table** (encoder = decoder = output head) |
| Output layer | Softmax over vocab only | **Pointer-Generator**: vocab + copy-from-source mixture |
| Input format | Plain `Name: text` | **Speaker-tagged turns** (`<speaker_k> Name : text <turn>`) |
| Source length | 128 tokens (43% of dialogues cut) | **400 tokens** (about 3.5% cut) |
| Embedding init | PyTorch default N(0, 1) | **N(0, d_model^-0.5)** |
| Splits | Contained leaked duplicates | **Zero overlap** across train/val/test |
| Decoding | Greedy | **Beam search** with repetition control |
| Training control | Fixed epochs | **Warmup + cosine LR, selective weight decay, grad clip, early stopping** |

---

## 📚 Dataset & Preprocessing

**Dataset:** SAMSum (`knkarthick/samsum`), human-written summaries of messenger-style chats. The earlier brief (`antigravity.md`) considered a different candidate; SAMSum was adopted because its dialogue format directly motivates the speaker-aware and copy-based upgrades below.

| Split | Raw | Processed | After leakage removal |
| :--- | ---: | ---: | ---: |
| Train | 14,731 | 14,685 | 14,685 |
| Validation | 818 | 818 | **771** (47 train-duplicates removed) |
| Test | 819 | 814 | **768** (46 train/val-duplicates removed) |

Training-set text statistics (`dataset_metrics.json`): dialogues average about 503 characters (median 394, p95 1,272, max 4,160); summaries average about 110 characters (max 300). In tokens, dialogues average 138.8 (p95 = 347, max = 1,118) and summaries about 27 (p95 = 58).

**Pipeline** (`text_processing.ipynb` → `text_processing_p2.ipynb`):

1. Load raw JSON splits (downloaded from Hugging Face on first run, cached to `data/raw/`).
2. `clean_text`: collapse repeated spaces/tabs and blank lines. Punctuation, numbers, stop words and casing are deliberately **kept**, because a generative model needs them (the notebook documents each skipped classical-NLP step and why).
3. Drop null/degenerate rows (dialogue under 10 words, summary under 3 words) and de-duplicate.
4. Train a **WordPiece** tokenizer from scratch (NFKC normalizer, whitespace pre-tokenizer, WordPiece decoder, vocab size 8,000, `min_frequency=2`) on the training split only.
5. Reserve 15 fixed special-token IDs (see below) and save to `data/processed/tokenizer.json`.
6. Apply the idempotent `DialogueFormatter` (speaker/turn tags) and cross-split de-duplication.
7. Build a PyTorch `Dataset` + collate function with **dynamic per-batch padding**, teacher-forcing shift, padding mask and causal mask.

**Special tokens (fixed IDs):**

| ID | Token | Purpose |
| ---: | :--- | :--- |
| 0 | `<PAD>` | Batch alignment; ignored in loss. |
| 1 | `<UNK>` | Unknown fallback. |
| 2 | `<SOS>` | Starts decoding. |
| 3 | `<EOS>` | Ends decoding. |
| 4–12 | `<speaker_1>` … `<speaker_9>` | Per-conversation speaker identity, assigned in order of first appearance. |
| 13 | `<speaker_n>` | Fallback for the 10th and later speakers. |
| 14 | `<turn>` | End-of-utterance delimiter. |

---

## 🧭 The Journey: Vanilla Transformer → Final Model

| Stage | Notebook(s) | What happened |
| :--- | :--- | :--- |
| 1. Data & tokenizer | `text_processing.ipynb` | Load SAMSum, clean, train WordPiece tokenizer (4 special tokens). |
| 2. Vanilla Transformer | `model_training_p1.ipynb` | Hand-written Positional Encoding, Multi-Head Attention, FFN, Encoder/Decoder blocks, Transformer; trained 11.7M and 25.79M Post-LN models. Beam search added to `run_model_inference`. |
| 3. Diagnosis | `model_training_p1_verification.ipynb` | Reproduced failures (name hallucination, n-gram hijacking, role reversal) and ran four audits that located the root causes. |
| 4. Fix plan | `Model Fixes/` | Three LLM-assisted write-ups (GPT, Gemini, and a merged master blueprint) turned the findings into a phased plan. The merged document also keeps a running progress log. |
| 5. Data & tokenizer v2 | `text_processing_p2.ipynb` | Speaker/turn special tokens in the tokenizer. |
| 6. Refactor | `model_training_p2.ipynb` | Pre-LN blocks, asymmetric stacks, 3-way weight tying, dialogue formatter, longer sequence limits, leakage removal, Pointer-Generator head. |
| 7. Scaling study | `model_training_p3.ipynb` | Embedding-init fix, overfit sanity test, grid of model sizes from 0.6M to 167.8M parameters, early stopping. |
| 8. Multi-GPU | `model_training_p4_parallel_processing.ipynb` (+ `Kaggle/`) | `DataParallel` on 2× Tesla T4 on Kaggle, 293.73M-parameter configuration. |

---

## 🧩 Issues Faced & Concepts Used to Fix Them

| # | Issue / symptom observed | Root cause | Concept / technique used | Outcome |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **Entity hallucination**: summary of Nathaniel's dialogue said *"Dale is in the doctor's been sick…"*; Nigel/Brett's said *"…season of Thrones"*. | Rare names compete with frequent training collocations in an 8k vocab; the decoder behaved like an unconditioned language model. | **Pointer-Generator copy mechanism** (See et al., 2017): `p_gen` switch mixing vocab distribution with a cross-attention copy distribution via `scatter_add`. | Names now come from the source: *"Nathaniel didn't sleep well…"*, *"Nigel watched … True Detective season."* |
| 2 | **N-gram collocation hijacking** (`season of` → `Thrones`). | Greedy decoding committed to the strongest statistical bigram. | Copy head (above) plus **beam search** (width 4), **repetition penalty**, **no-repeat 3-gram blocking**. | The Thrones hijack disappears; fewer cyclic phrases. |
| 3 | **Compounding errors / ungrammatical output** at inference. | Greedy `argmax` commits permanently to each token (exposure bias: trained on gold history, run on its own). | **Beam search** with length-normalised scoring, min target length. | More fluent, complete summaries (zero retraining needed). |
| 4 | **43% of training dialogues truncated** at `max_src_len=128`. | The decisive last turns were cut, so the model was trained to predict facts it never saw. | **Sequence-length audit** and increase to `MAX_SRC_LEN` 384/400, `MAX_TGT_LEN` 80; dynamic padding keeps short batches cheap. | Truncation 42.96% → 3.51% (train). |
| 5 | **Train/val/test leakage**: 47 val and 46 test dialogues duplicated in train. | Dataset overlap. | **Cross-split de-duplication** with a re-check. | 0 duplicates; val 771, test 768. |
| 6 | **Weak source conditioning**: shuffling dialogues across a batch raised loss only 3.75 → 5.12 (1.37×). | Decoder relied on its own language prior. | **Shuffled-source cross-attention test** to detect it; **asymmetric 6-enc/2-dec** stack to fix it. | Shallow decoder cannot memorise templates and must read the encoder. |
| 7 | **Cross-attention gradient starvation**: grad-norm ratio cross-attn / self-attn = 0.413. | Post-LN attenuates gradients through stacked LayerNorms. | **Pre-LN** residual stream (`x + Sublayer(LN(x))`) giving an identity gradient highway. | Stable training of much deeper stacks (up to 12 enc / 8 dec). |
| 8 | **Parameter waste**: three separate 8000×384 matrices (about 9.2M, about 35% of 25.8M). | Decoupled encoder/decoder/output embeddings. | **3-way weight tying** (Press & Wolf, 2017). | −6.14M parameters; 25.79M → 18.45M together with the layer shift. |
| 9 | **Role reversal**: *"Alex will be late…"* when Sam was late. | Speaker names were plain tokens with no structure. | **Speaker-turn markers**: `<speaker_k>` and `<turn>` special tokens via `DialogueFormatter`. | Fixed landmarks for who-said-what; checked by idempotency assertions. |
| 10 | **Validation plateau** (val loss 4.536, PPL about 93) while train loss kept falling. | Memorisation of 14k samples. | **Early stopping** (patience 3, min-delta 0.001), best-checkpoint saving, weight decay, dropout. | Training halts at the best epoch (6–9 for large models). |
| 11 | **Initial loss of 11–13** (worse than uniform guessing, ln 8000 = 8.99); some runs stalled at val loss about 10.7. | Default N(0,1) embeddings × √d_model, tied to the output head, produced huge initial logits. | **Transformer embedding init** `N(0, d_model^-0.5)` with a zeroed PAD row. | Initial loss about 5.8; runs converge normally (val about 2.7–3.2). |
| 12 | **Unstable / unverified training code.** | No way to know whether a bug or lack of capacity caused bad loss. | **Verification suite**: 1-batch gradient step, **64-sample extreme overfit test**, tensor/mask contract checks, probability-sum check (`final_dist.sum == 1`). | Confidence that failures were modelling, not plumbing. |
| 13 | **Optimisation instability** on larger models. | Raw LR, no schedule, no clipping. | **AdamW** (β=0.9/0.98) with **selective weight decay**, **linear warmup (5%) + cosine decay**, **grad-norm clipping 1.0**, **gradient accumulation**. | Smooth, monotone loss curves. |
| 14 | **Training too slow on the 8 GB laptop GPU** (the 167.8M model took roughly 2.5 h/epoch). | Hardware limit. | Moved to **Kaggle 2× Tesla T4** with `nn.DataParallel`, `num_workers`, `drop_last`, DataParallel-safe checkpoint loading. | 293.7M model trains at about 22 min/epoch. |
| 15 | **No model beyond ~9M helped** (val loss flat from 8.9M to 293M parameters). | Only 14.7k training dialogues. | **Scaling study** across 13 runs to find the data-limited regime. | Evidence-based guidance: improve data/regularisation, not size. |

---

## 🔬 Detailed Description of Every Update

### 1. Pre-Layer Normalization (Pre-LN)
Baseline blocks computed `x ← LayerNorm(x + Sublayer(x))` (Post-LN). The audit showed the cross-attention projections received only 0.41× the gradient of decoder self-attention. Pre-LN uses `x ← x + Dropout(Sublayer(LayerNorm(x)))`, leaving an unobstructed residual path from the loss to the encoder. Implemented as `PreLNEncoderBlock` and `PreLNDecoderBlock`, each followed by a final LayerNorm in the `Encoder` / `Decoder`.

### 2. Asymmetric encoder/decoder depth
Reading a multi-party chat (slang, emoji, coreference) is much harder than emitting a 20-word summary. The 4/4 baseline was replaced with a deeper encoder and a shallow decoder so the decoder lacks the capacity to act as a stand-alone language model and must rely on cross-attention. Final studied shapes include 3/1, 4/2, 6/2, 8/4, 10/6 and 12/8 (encoder/decoder layers).

### 3. Three-way weight tying + correct initialisation
One `shared_tok_embed` matrix is used by the encoder input, decoder input and (transposed) output projection (`fc_out.weight = shared_tok_embed.weight`). Because the shared table also produces output logits, it must be initialised as `N(0, d_model^-0.5)`; the default N(0,1) gave initial losses of 11–13 and several runs that never recovered (see Issue 11).

### 4. Speaker/turn-aware dialogue formatting
`DialogueFormatter` rewrites each turn as `<speaker_k> Name : utterance <turn>`, numbering speakers by order of appearance (up to 9, then `<speaker_n>`). It first strips existing tags, so it is **idempotent**, and assertions check that the first token is `<speaker_1>` and that tags are never doubled. This gives attention heads discrete landmarks for who said what.

### 5. Longer sequences and clean splits
Source limit 128 → 384 → 400 tokens, target limit 64 → 80 (covers 99.8% of summaries). Leaked validation/test duplicates were removed so reported numbers reflect unseen dialogues.

### 6. Pointer-Generator copy head
`MultiHeadAttention` can return head-averaged attention weights. The top decoder layer's cross-attention gives the copy distribution α and the context vector h*. A linear layer (`3·d_model → 1`) over `[h*, s_t, x_t]` produces `p_gen`. The final distribution is `p_gen · P_vocab + (1 − p_gen) · Σ α` where source token IDs are scattered onto the vocabulary axis with `scatter_add`. Tests confirm each distribution sums to 1.000 and shapes match `[B, T, 8000]`. The loss is the NLL of this mixture (`compute_pointer_nll_loss`, PAD ignored).

### 7. Beam-search inference engine
`beam_search_decode` / `run_model_inference` support a loaded checkpoint or an in-memory model and expose `beam_width` (4), `alpha` length penalty, `repetition_penalty`, `no_repeat_ngram_size` (3), `min_tgt_len` and `max_src_len`/`max_tgt_len`. It strips the `module.` prefix so DataParallel checkpoints load on one device.

### 8. Training engine
AdamW (β=(0.9, 0.98), ε=1e-8) with decay on ≥2-D weights only, 5% linear warmup then cosine decay to a 1% floor, gradient clipping at 1.0, gradient accumulation (2 steps), best-checkpoint saving, early stopping, and per-epoch logging of train loss, validation loss, perplexity, token accuracy, VRAM, steps/s and tokens/s. Every run writes a documentation file to `model documentation/`.

### 9. Multi-GPU Kaggle runs
`model_training_p4_parallel_processing.ipynb` adds a `KAGGLE` flag (data from `/kaggle/input/...`, outputs to the working directory), automatic `nn.DataParallel` on ≥2 GPUs, worker/`drop_last` handling, and a per-GPU live log. The `Kaggle/` folder holds the exact tokenizer and JSON splits uploaded as the Kaggle dataset.

---

## 🧪 Diagnostic Audits

Run on the 25.79M baseline in `model_training_p1_verification.ipynb`:

| Audit | Method | Result |
| :--- | :--- | :--- |
| 2.1 Data alignment & truncation | Measure token lengths at 128/64, check special tokens and row integrity. | **42.96% / 40.34% / 43.10%** of train/val/test dialogues truncated; 47 + 46 leaked duplicates found. Fixed (limits raised, duplicates removed). |
| 2.2 Shift / padding / masks | Check `decoder_target[t] == decoder_input[t+1]`, causal mask leakage, padding mask, PAD gradient. | **Passed**: 0 leaked future positions; exactly 0.0 loss and gradient at PAD. |
| 2.3 Shuffled-source test | Same targets, sources permuted across the batch. | Matched loss 3.7476 (PPL 42.4) vs shuffled 5.1225 (PPL 167.8), ratio **1.37×** → **weak cross-attention**. |
| 2.4 Layer-wise gradient norms | L2 grad norm per submodule on one batch. | Cross-attn 0.1205 vs decoder self-attn 0.2921 (ratio **0.413**) → **gradient starvation** under Post-LN. |

Additional checks in the refactored notebooks: shape tests, softmax-mixture probability-sum test, 1-batch gradient-flow test (embeddings, encoder, cross-attention and `p_gen` all receive gradient), and a 64-sample overfit test.

---

## 📈 Model-Size Experiments & Results

All runs use the pointer-generator Pre-LN model, vocab 8,000, dropout 0.1. Logs live in `model documentation/`. "Val loss" is the mean per-token NLL of the final mixture distribution; perplexity = exp(loss).

**Baselines (Post-LN, before the refactor)**

| Model | Config | Best val loss | Perplexity | Note |
| :--- | :--- | ---: | ---: | :--- |
| 11.7M | d=256, 3 enc / 3 dec, 4 heads, FFN 1024 | 3.9314 | — | 128-token truncation |
| 25.79M | d=384, 4 / 4, 6 heads, FFN 1536 | 4.5360 | about 93 | Plateaued at epoch 10; hallucinating |

**Refactored (Pre-LN + weight tying + pointer-generator + speaker tags)**

| Params | d_model | Enc / Dec | Heads | FFN | Best val loss | Val PPL | Val token acc. | Epochs run (best) | Notes |
| ---: | ---: | :-: | :-: | ---: | ---: | ---: | ---: | :-: | :--- |
| 0.63M | 64 | 2 / 1 | 2 | 128 | 4.2035 | 66.9 | 20.9% | 30 | Launched **before** init fix (first-epoch val loss 11.8) |
| 0.63M | 64 | 2 / 1 | 2 | 128 | 3.1617 | 23.6 | 32.3% | 30 | After init fix (first-epoch val loss 5.26) |
| 1.88M | 128 | 3 / 1 | 4 | 512 | 3.9373 | 51.3 | 24.5% | 30 (29) | Pre-fix run (first-epoch val loss 11.6) |
| 4.95M | 256 | 3 / 1 | 8 | 768 | 2.9004 | 18.2 | 38.3% | 15 (9) | Early stopped |
| 6.53M | 256 | 4 / 2 | 8 | 768 | 10.7052 | 44,589 | 23.7% | 16 (10) | **Failed run**: init bug |
| 7.32M | 256 | 4 / 2 | 8 | 1024 | 2.8379 | 17.1 | 38.8% | 15 (9) | Early stopped |
| 7.45M | 256 | 4 / 3 | 8 | 768 | 10.6223 | 41,040 | 24.2% | 14 (14) | **Failed run**: init bug |
| 8.90M | 256 | 6 / 2 | 4 | 1024 | **2.7745** | 16.0 | 39.9% | 13 (8) | Best small model |
| 33.54M | 512 | 8 / 4 | 8 | 1024 | **2.7209** | 15.2 | 40.6% | 9 (6) | Best validation loss overall |
| 167.80M | 1024 | 10 / 6 | 16 | 2048 | 2.7779 | 16.1 | 40.4% | 9 (6) | About 2.5 h per epoch on the RTX 4060 |
| 293.73M | 1024 | 12 / 8 | 16 | 4096 | 2.7927 | 16.3 | — | logged through epoch 6 | Kaggle 2× T4, about 22 min/epoch |

**Takeaways**

- Fixing the embedding initialisation is what unblocked training: runs that began at loss > 11 either never recovered or ended far worse than same-size post-fix runs.
- Validation loss stops improving at roughly **2.72–2.79 regardless of size** from 8.9M to 293M parameters. With only 14.7k training dialogues, the bottleneck is **data, not capacity**; larger models just overfit sooner (train loss about 2.4 vs val about 2.78 at the best epoch).
- The 8.9M and 33.5M models give the best accuracy/cost trade-off and are the practical choices for local use.

> Model checkpoints (`artifacts/*.pt`, up to about 2 GB each) are **not** stored in this repository because of GitHub's file-size limit.

---

## 🔍 Qualitative Results: Before vs After

Examples from the SAMSum training set (index shown). Predictions from the refactored 167.8M checkpoint (epoch 6, val loss 2.7779) using beam search. *These examples were sampled from the training split and illustrate the targeted failure modes; they are not a held-out evaluation.*

| Case | Reference | Baseline 25.79M (before) | Refactored model (after) |
| :--- | :--- | :--- | :--- |
| Nathaniel breathing / doctor (#12249) | *Nathaniel didn't sleep well, had some problems with breathing. He's seeing a doctor in 2 days.* | *Dale is going to be in 2 days.* (hallucinated name) | *Nathaniel didn't sleep well because she slept well.* (correct name; "she" is wrong) |
| True Detective (#4606) | *Nigel and Brett have seen the first four episodes of True Detective's third season and they like them. Charles will watch this series too.* | *Brett has watched the first season of the new season of Thrones.* | *Nigel watched the first four episodes of True Detective season.* |
| Laura / Warsaw cookies (#5799) | *Laura got some cookies sponsored by the new Mayor of Warsaw at a subway station.* | *Laura is in Warsaw. She is going to Warsaw for a coffee.* | *Laura has a new president in Warsaw.* |
| Alex & Sam lab meeting (custom) | *Sam will be late for the meeting; Alex will inform the team.* | *Alex will be late for the meeting at 3 : 30. Alex will pick Alex up at 3. 30.* (role reversal + loop) | *Sam will be late for the lab meeting.* |

**Honest observations:** names and topics are now copied from the dialogue, and role reversal is resolved in the custom example. Remaining weaknesses: occasional wrong pronouns, omitted second-speaker actions, and **subword artifacts when copying long names** (e.g. `decyla`, `Torontoie` in a long Jon/Dad dialogue), because copying operates on WordPiece fragments.

---

## 🏋️ Training Recipe

| Setting | Value |
| :--- | :--- |
| Optimizer | AdamW, β=(0.9, 0.98), ε=1e-8 |
| Weight decay | 0.01 on ≥2-D weights; 0 on biases and LayerNorm |
| Peak LR | 3e-4 (large models) / 5e-4 (small/medium) |
| Schedule | Linear warmup (5% of steps) → cosine decay to 1% floor |
| Gradient clipping | max norm 1.0 |
| Batch size | 16 (large), 32 (medium), 64 (tiny); gradient accumulation 2 |
| Loss | NLL of the pointer-generator mixture, PAD ignored (no label smoothing) |
| Precision | Pure FP32 |
| Early stopping | Patience 3 (6 in some small-model runs), min-delta 0.001 |
| Sequence limits | Source 400 tokens, target 80 tokens |
| Logged per epoch | Train/val loss, perplexity, token accuracy, VRAM, steps/s, tokens/s |

---

## 🧠 Inference

```python
output = run_model_inference(
    model_path="artifacts/33_54M_Model_best_model.pt",  # or pass model=<in-memory model>
    text="Alex: Are you coming to the lab meeting at 3 PM?\n"
         "Sam: I have a dentist appointment, will be late by 30 mins.\n"
         "Alex: Okay, I'll update the team and save the slides for you.",
    beam_width=4,
    alpha=0.5,
    repetition_penalty=1.3,
    no_repeat_ngram_size=3,
)
```

`run_model_inference` is defined in the training notebooks. It applies the dialogue formatter, encodes with the saved tokenizer, runs beam search with copy-aware scoring, and decodes back to text.

---

## 🗂️ Repository Structure

```text
Module-0-Transformers-from-Scratch/
├── README.md                                   # This document
├── antigravity.md                              # Original project brief / requirements
├── dataset_metrics.json                        # Raw/processed split counts and length statistics
├── .gitignore                                  # Excludes model weights (*.pt, *.pth, ...)
├── text_processing.ipynb                       # Data loading, cleaning, WordPiece tokenizer v1
├── text_processing_p2.ipynb                    # Tokenizer v2 with speaker/turn special tokens
├── model_training_p1.ipynb                     # Vanilla (Post-LN) Transformer built from scratch + baseline training
├── model_training_p1_verification.ipynb        # Failure reproduction + Audits 2.1-2.4 on the baseline
├── model_training_p2.ipynb                     # Refactor: Pre-LN, asymmetric, weight tying, formatter, pointer-generator
├── model_training_p3.ipynb                     # Embedding-init fix, overfit test, model-size sweep, 167.8M run
├── model_training_p4_parallel_processing.ipynb # Kaggle 2x T4 DataParallel, 293.7M run
├── data/
│   ├── raw/                                    # SAMSum train/val/test JSON
│   └── processed/                              # Cleaned splits + tokenizer.json
├── Kaggle/                                     # Files uploaded to Kaggle (splits, tokenizer, notebook copy, temp log)
├── Model Fixes/                                # Diagnosis write-ups and the master fix blueprint
│   ├── Model_Fixes_Combined.md
│   ├── model_fixes_GPT.md
│   └── model_fixed_Gemini.md
├── model documentation/                        # Auto-generated log of every training run (.txt)
└── artifacts/                                  # Checkpoints (.pt) - NOT tracked in git (too large)
```

---

## 🛠️ Getting Started

The project is notebook-driven; the model code lives inside the notebooks.

### 1. Environment

```bash
conda create -n LLM python=3.11 -y
conda activate LLM
pip install torch pandas numpy matplotlib tqdm datasets tokenizers rouge_score jupyter
```

A CUDA GPU is strongly recommended. The notebooks print the active device at startup.

### 2. Run order

1. `text_processing.ipynb`, then `text_processing_p2.ipynb`: downloads SAMSum, trains the tokenizer and writes `data/processed/`.
2. `model_training_p3.ipynb`: the most complete local notebook. Toggle `TRAIN_TEMP_MODEL` (sanity checks / overfit test) and `TRAIN_MAIN_MODEL` (full run) near the training section, and set the hyperparameters in the *Model Hyper-Parameters* cell.
3. For multi-GPU / Kaggle, use `model_training_p4_parallel_processing.ipynb` with `KAGGLE = True` and the dataset path set to your uploaded input.
4. Run the "Checking Model Outputs" cells to generate summaries from a saved checkpoint.

> The first cell of each notebook calls `os.chdir(...)` with an absolute Windows path. Change it to your local project path before running.

### 3. Getting trained weights

Weights are not in this repository. Retrain with the notebooks (the 8.9M and 33.5M configurations are the most cost-effective), or host your own checkpoints on Hugging Face Hub / Kaggle Datasets and download them into `artifacts/`.

---

## 🛣️ Roadmap & Known Limitations

**Not yet done**
- [ ] Held-out evaluation on the 768-sample test set: ROUGE-1/2/L, test perplexity, comparison with a Lead-1 extractive baseline.
- [ ] Re-run Audits 2.3 and 2.4 on a trained refactored model to confirm the conditioning gap and gradient ratio improved.
- [ ] 50-sample manual error taxonomy (hallucinated entity, role reversal, omission, grammatical derailment).
- [ ] Finish and document the 293.73M Kaggle run (the saved notebook logs epochs 1–6).

**Known limitations**
- Qualitative examples above come from the training split; generalisation has not been quantified yet.
- Data-limited: about 14.7k dialogues; scaling parameters beyond about 9M did not reduce validation loss.
- Copying operates on WordPiece fragments, so long or rare names can be stitched incorrectly.
- Pointer loss uses plain NLL; label smoothing from the original plan is not applied.
- Pronoun errors and dropped second-speaker facts still occur.

**Ideas**
- Data augmentation or pretraining on larger unlabeled dialogue text (while keeping the from-scratch rule).
- Character- or byte-level fallback or whole-word copy for names; coverage mechanism to reduce repetition.
- Mixed precision to speed up the large runs.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE). The SAMSum dataset is distributed under its own license (CC BY-NC-ND 4.0); check it before any redistribution or commercial use.
