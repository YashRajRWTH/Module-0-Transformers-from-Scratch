# CLAUDE.md — Project handover for any new Claude session

> **Read this file first. You should not need to read any other file to understand the project, where we are, and what to do next.**
> `antigravity.md` (the original brief) is **retired/outdated** — everything still relevant from it is merged here.
> Last updated: 2026-12-18. Update the "Current status" and "Fixes" sections when the user confirms a step is done, and keep `EXPERIMENTS.md` (run registry: which run has which change + results) current after every training run.

---

## 0. How to work with this user (READ THIS BEFORE DOING ANYTHING)

> ## ⛔ HARD RULE FOR EVERY AGENT: NEVER CHANGE THE USER'S CODE YOURSELF
> **No agent may modify any notebook, script or code file in this project on its own — not with Edit, Write, NotebookEdit, shell commands, or any other tool — and may not run training/notebook code.**
> The ONLY way to deliver code is **in the chat window**: give the snippet, tell the user **what to search for (Ctrl+F)** and exactly where it goes. The user reads and understands the code, then **pastes it into the notebook manually**. You do not decide to "just apply" a change, even a one-line fix, even if it seems obviously correct.
> The only files an agent may write are documentation such as this `claude.md`, and only when the user asks.

1. **Do not run training/notebook code and do not edit the notebooks.** The user pastes code into notebook cells by hand after reading and verifying it. Output cells are theirs. (You may read files and run read-only checks.)
2. **Deliver code as small snippets with a Ctrl+F anchor**: (a) a short, unique line to search for, (b) exactly what to replace/add and where, (c) a sanity-check cell, (d) what output to expect, then ask them to send the output back. **Keep it compact (token cost): do NOT re-paste whole cells full of unchanged standard code** — give only the changed line(s). The user can see LINE numbers inside a cell, so say e.g. "in that cell, line 50: replace X with Y" (state which lines refer to the cell as it is BEFORE any of your edits and tell them to edit bottom-up so numbers stay valid; double-check numbers against the actual notebook source). Whole-cell code only for NEW cells or when asked. (Decision 2026-12-19: the user briefly asked for whole-cell pastes, then reverted to this compact style because of token cost.)
3. **One change at a time.** Every change = snippet → sanity check → one training run → compare against the previous best in the dashboard/metrics → adopt / iterate / revert. Do not bundle changes (that is exactly how the project lost track of what helped).
4. **Keep the user's code style**: long `# ----` banner comments, per-line explanatory comments, section headers like `# 1. ARCHITECTURE HYPERPARAMETERS`. When replacing a cell, keep the old comments and layout, and say what changed.
5. **Be honest about evidence.** Several earlier "fixes" were never tested in isolation, demo outputs came from the *training* split, and some docs overclaim. Say what is verified vs. hypothesis.
6. **Ask before** anything outward-facing (uploading to W&B/Kaggle/HF, git commits/pushes, downloading data). Don't commit unless asked. Never put API keys in a notebook; use `wandb login` in a terminal.
7. **Environment facts:** Windows 11, PowerShell/Git-Bash. Conda env `LLM` at `C:\Users\yashr\anaconda3\envs\LLM\python.exe` (Python 3.12.15, torch 2.6.0+cu124, CUDA works). `rouge_score`, `nltk`, `evaluate`, `scipy`, `pandas`, `matplotlib` installed; **`wandb`, `sacrebleu`, `bert_score` NOT installed**; NLTK data (WordNet/punkt) NOT downloaded. Starting the env's Python can take 60+ s — run checks in the background.
8. **Cell numbers:** in this file notebook cells are **0-indexed**. VS Code shows them **1-indexed (+1)** — but **the user's editor does NOT display cell numbers**, so never use them as a location for the user; find cells by Ctrl+F anchor and then refer to **line numbers inside the cell** (which the user can see).

---

## 1. What the project is

**Module 0 of an LLM-learning path: build an encoder–decoder Transformer from scratch (PyTorch, random init) for abstractive summarization of chat dialogues**, learn by building and diagnosing it, and end with a rigorously evaluated, documented model.

- **Task:** given a multi-speaker chat (SAMSum), generate a new 1–3 sentence summary.
- **Hard constraints (from the original brief, still binding):**
  - No pretrained weights, no pretrained tokenizer, no hosted inference APIs. Standard PyTorch ops allowed.
  - Must run locally on: Intel i7, 16 GB RAM, **RTX 4060 Laptop GPU (8 GB VRAM)**, Windows. (Larger runs were done on Kaggle 2× Tesla T4.)
  - Tokenizer trained on the **training split only**; never train on val/test; no leakage between splits.
  - Set/record random seeds; print the device at startup; don't claim metrics that weren't measured.
  - Diagnose first (data alignment, masks, gradient flow) before adding capacity.
- **Start goal:** a working vanilla Transformer summarizer (done, `model_training_p1.ipynb`).
- **End goal:** a trained, *measured* model with: held-out test metrics (several, not just ROUGE) vs. a simple extractive baseline, error analysis, saved checkpoint + working inference function, experiment tracking in Weights & Biases, and honest documentation of what works and what doesn't. Then optionally scale up the winning configuration.
- **The project is notebook-driven** (no `src/` package). The original brief's repo layout (`src/`, `tests/`, `scripts/`, `configs/`, `DATASET_CARD.md`, `requirements.txt`) was **never built**; that is optional polish for the very end.

---

## 2. Repository map

Root: `d:\College\LLM\LLM Learning\Module 0\Module-0-Transformers-from-Scratch` (older notebooks hard-code `D:/College/AI/LLM Learning/...` — see Section 7).

| Path | What it is |
|---|---|
| `claude.md` | This file. |
| **`EXPERIMENTS.md`** | **Run registry: which named run (e.g. `quiet-island-8_90M`) contains which change, plus metrics and verdicts. Update after every run.** |
| `README.md` | Public write-up (long). Slightly optimistic in tone; this file is the source of truth for status. |
| `antigravity.md` | RETIRED original brief. |
| `Model_Fixes_Combined.md` (also `Model Fixes/model_fixes_GPT.md`, `model_fixed_Gemini.md`) | LLM-written diagnosis/fix blueprint. Useful history, but **contains errors** (Section 8). |
| `text_processing.ipynb` / `text_processing_p2.ipynb` | Data loading, cleaning, tokenizer v1 / v2 (adds 11 speaker/turn special tokens). *Not re-read when this file was written; details come from README.* |
| `model_training_p1.ipynb` | Original vanilla Post-LN Transformer, trained 11.7M and 25.79M models. |
| `model_training_p1_verification.ipynb` | Failure reproduction + diagnostic audits 2.1–2.4 (results in Section 4). |
| `model_training_p2.ipynb` | Refactor (Pre-LN, 6/2 layers, weight tying, pointer-generator, speaker tags). **Its main run failed** (val loss 10.72) because of an embedding-init bug. |
| `model_training_p3.ipynb` | `p2` + init fix, gradient accumulation, run logging, beam-search upgrades, model-size sweep. |
| `model_training_p4_parallel_processing.ipynb`, `Kaggle/` | Kaggle 2× T4 `DataParallel` runs (293.73M params). *Not read by the author of this file; details from README.* |
| **`model_training_p5.ipynb`** | **THE WORKING NOTEBOOK.** Was a byte-identical copy of `p3` on 2026-12-18; all new experiments go here. |
| `data/raw/`, `data/processed/` | `train.json`, `val.json`, `test.json`, `tokenizer.json` (8,000 vocab). |
| `artifacts/` | Checkpoints `.pt` (up to ~2 GB each; not in git). |
| `model documentation/` | One auto-generated `.txt` log per training run (config + per-epoch metrics). Best place to look up past results. |
| `dataset_metrics.json` | Split counts and length statistics. |

Git: branch `main`; many notebooks/folders are untracked. **Don't commit/push unless the user asks.**

---

## 3. Data

- **Dataset:** SAMSum (`knkarthick/samsum`), messenger-style dialogues with human summaries. README states license **CC BY-NC-ND 4.0** (non-commercial; verify before any redistribution). The old brief required a license audit and `DATASET_CARD.md` — not done.
- **Splits:** raw 14,731 / 818 / 819 → processed train **14,685**, val 818, test 814 → after cross-split de-duplication **val 771, test 768** (47 val and 46 test dialogues were exact copies of train/val dialogues). **The de-duplication runs in memory inside the notebook (p5 cells 19 and 22); `val.json`/`test.json` on disk still contain the duplicates.**
- **Dialogue format** (cell 22, `DialogueFormatter`, idempotent): `Amanda: hi` → `<speaker_1> Amanda : hi <turn>`. Speakers numbered by first appearance (9 max, then `<speaker_n>`). Applied to article text only, in memory.
- **Tokenizer:** WordPiece, NFKC normalizer, whitespace pre-tokenizer, vocab 8,000, trained on train only. Special IDs: `<PAD>`0 `<UNK>`1 `<SOS>`2 `<EOS>`3 `<speaker_1..9>`4–12 `<speaker_n>`13 `<turn>`14. **The ID layout changed from the old 4-special-token tokenizer, so `p1` checkpoints are NOT compatible.**
- **Lengths:** `MAX_SRC_LEN=400`, `MAX_TGT_LEN=80` (cell 29). With 128 the source was truncated for ~43% of dialogues; with 384–400 about 3.5% (train) / 5% (test). Dialogues: mean 139 tokens, p95 347, max 1,118. Summaries: mean 27, p95 58.
- **Dataset class** (`data_loader`, cell 24): returns `encoder_input` (truncated article ids), `decoder_input` = `[<SOS>] + summary`, `decoder_target` = `summary + [<EOS>]`. `collate_fn` pads dynamically per batch and builds `src_mask` `[B,1,1,S]` and `tgt_mask` `[B,1,T,T]` (padding AND causal). Boolean masks: True = may attend; masked scores get `-1e9`.

---

## 4. Model & code map (current code in `p5`; cell numbers 0-indexed)

| Cell | Contents |
|---|---|
| 0–4 | `%reset -f` cells and `nvidia-smi` (the resets wipe state — always run top-down). |
| 6 | `os.chdir(...)` — **hard-coded old path `D:/College/AI/...`** (see Section 7). |
| 7, 13 | seed 42; `set_seed()` (torch only; python/numpy seeded in cell 7); device print. |
| 16–21 | load tokenizer, special-token ids, `VOCAB_SIZE`; load splits, de-duplicate (19). |
| 22 | `DialogueFormatter` + formatting of all three DataFrames. |
| 24 | `data_loader` Dataset + `collate_fn`. |
| 29–31 | `BATCH_SIZE`, `MAX_SRC_LEN`, `MAX_TGT_LEN`; datasets; loaders. |
| 38 | `PositionalEncoding` (sinusoidal, added to embeddings). |
| **42** | `MultiHeadAttention` (4 linear layers, 1/√d_k scaling, mask fill, softmax, **dropout on attention probs**, optional `return_attn` returning head-averaged weights). |
| 44 | `PositionWiseFeedForward` (Linear → ReLU → Dropout → Linear). |
| 46 / 49 | `PreLNEncoderBlock` / `PreLNDecoderBlock` (decoder returns `(x, cross_attn_weights, cross_out)`). |
| 52 / 55 | `Encoder` / `Decoder` (embed × √d_model, positional enc., N blocks, final LayerNorm; decoder returns top-layer attention + context). |
| **58** | `Transformer`: shared embedding (N(0, d^-0.5) init, PAD row zeroed), `fc_out.weight = shared_tok_embed.weight`, `p_gen_layer = Linear(3·d_model, 1)`; `decode()` builds `final_dist = p_gen·softmax(logits) + (1-p_gen)·α` with `scatter_add` over source token ids; `forward` returns `(final_dist, p_gen)`. |
| 60 | flags `TRAIN_TEMP_MODEL = False`, `TRAIN_MAIN_MODEL = True`. |
| **62** | `beam_search_decode`: beam 4, `min_tgt_len=8`, `alpha` length penalty 0.5, `repetition_penalty` 1.3 (on log-probs), no-repeat 3-gram, early-EOS rule (accept EOS candidate if p>0.12), stops after `2×beam` completed. **No KV cache** (re-runs the whole decoder each step) → slow for large models. |
| **63** | `run_model_inference(model|model_path, index|text, df, ...)`: loads checkpoint using its saved `config`, formats custom text with `DialogueFormatter` if no `<speaker_` tag is present, prints source/reference/prediction. |
| 66–74 | tiny-model sanity tests (1-batch gradient step, 3-epoch loop, overfit-64 test); only run when `TRAIN_TEMP_MODEL=True`. |
| **67, 85** | `compute_pointer_nll_loss(final_dist, targets, pad_idx)`: `log(final_dist.clamp(1e-12))` + `F.nll_loss(ignore_index=pad)`. **Defined twice (67 and 85; the later definition wins). No label smoothing.** |
| 78 | Hyper-parameter cell (`D_MODEL`, layers, heads, `EXPANSION_DIM`, `BATCH_SIZE`, `ACCUMULATION_STEPS`, `PEAK_LR`, early-stopping...). Being converted to 3 switchable presets (Step 0). |
| 81 / 83 / 85 | main loaders / `main_model` + AdamW (decay only on ≥2-D params) / LambdaLR warmup(5%)+cosine to 1% floor + loss def. |
| 87–91 | parameter summary; custom-text inference on the *untrained* model (garbage expected); architecture print; **`if TRAIN_MAIN_MODEL : print(stop)` — intentional `NameError` guard that stops "Run All" before training.** |
| **92** | **Training loop**: gradient accumulation, clip 1.0, per-epoch validation (loss, perplexity, token accuracy), best-checkpoint saving by val loss (`min_delta`), rolling epoch checkpoints, early stopping, writes `model documentation/<prefix>.txt`. Checkpoint dict has `model_state_dict`, `optimizer_state_dict`, `epoch`, `train_loss`/`val_loss`, and `config` (vocab_size, d_model, num_enc_layers, num_dec_layers, num_heads, expansion_dim, dropout, max_len, pad_idx). Run name was hard-coded `"167_80M_Model"` (Step 0d replaces it). |
| 94–101 | inference demos (custom text; train-split indices 12249, 4606, 5799, 3872). |
| 102–115 | **empty cells** — intended home for the new evaluation code. |

**Vanilla vs. current (what is non-vanilla):** Pre-LN (instead of Post-LN); encoder deeper than decoder; one shared embedding table tied to the output layer + small-std init; pointer-generator copy head (`p_gen`) trained with NLL on the mixture; speaker/turn special tokens; beam search with repetition/length controls; AdamW + warmup/cosine + clipping + accumulation + early stopping. Still vanilla: sinusoidal positions, ReLU FFN, learned-bias Q/K/V/O linears, LayerNorm.

**Parameter counts (verified in logs):** 8,895,233 (d256, 6 enc / 2 dec, 4 heads, FFN 1024); 18,454,657 (d384, 6/2, 6 heads, FFN 1536); 167,799,809 (d1024, 10/6, 16 heads, FFN 2048).

---

## 5. Results so far (honest summary)

Val loss = mean per-token NLL of the final distribution (pointer-generator era, **no label smoothing**, tokenizer v2, 771 val dialogues). **Not comparable** with `p1`'s 4.54 (label-smoothed, old tokenizer, 128-token truncation, different val set).

| Model | Config | Best val loss | Notes |
|---|---|---:|---|
| p1 baseline 25.79M | Post-LN 4/4, d384 | 4.536 (smoothed) | hallucinated names, plateaued |
| p2 18.45M | Pre-LN 6/2, d384, copy head | **10.72 (FAILED)** | worse than uniform guessing (ln 8000 = 8.99); embedding-init bug |
| 0.63M | d64, 2/1 | 3.16 | |
| 4.95M | d256, 3/1 | 2.90 | |
| 7.32M | d256, 4/2 | 2.84 | |
| **8.90M** | **d256, 6/2, 4 heads, FFN 1024, lr 5e-4, batch 32** | **2.7745** | ~93 s/epoch, best epoch 8, stopped at 13 — **chosen experiment baseline** |
| 33.54M | d512, 8/4 | 2.7209 | best val loss overall |
| 167.80M | d1024, 10/6 | 2.7779 | ~2.5 h/epoch locally, overfits after epoch 6 (train 1.80 vs val 2.92 at epoch 9) |
| 293.73M | d1024, 12/8 (Kaggle 2×T4) | 2.7927 | per README; ~22 min/epoch |

**Key conclusions:** (1) the embedding init fix unblocked training; (2) **val loss plateaus at ≈2.72–2.79 from 8.9M to 293M parameters → data-limited (14.7k dialogues), not capacity-limited**; (3) the basic problems (wrong names/facts, wrong pronouns, omitted second-speaker actions, subword artifacts when copying long names like `decyla`) **have not gone away**; (4) all qualitative demos used **training-split** dialogues, so generalization is unmeasured; (5) **no ROUGE / test-set evaluation has ever been run**.

Original failure cases to re-check after every change: Nathaniel/breathing/doctor (train idx 12249: expected "Nathaniel didn't sleep well…"; got "Dale…" in p1), True Detective (idx 4606; p1: "…Thrones"), Laura/Warsaw cookies (idx 5799), Jon/Dad Christmas (idx 3872), and the custom Alex/Sam lab-meeting dialogue (expected: Sam late, Alex informs team; current model only says Sam is late).

---

## 6. Fixes — ALREADY IMPLEMENTED (brief; do not redo)

| Issue | Fix | Where |
|---|---|---|
| 43% of dialogues truncated at 128 tokens | limits → source 400 / target 80 | p5 cell 29 |
| Leakage between splits | in-memory de-dup (val 771, test 768) | cells 19, 22 |
| Speaker role reversal | `<speaker_k>` / `<turn>` tokens via `DialogueFormatter` | tokenizer, cell 22 |
| Weak cross-attention (gradient ratio 0.41) | Pre-LN blocks | cells 46, 49 |
| Decoder acting like a standalone LM | encoder deeper than decoder (6/2 …) | cells 52, 55, 78 |
| Wasted parameters | 3-way weight tying | cell 58 |
| Training failed from the start (loss > 9) | embedding init N(0, d_model^-0.5), PAD row zeroed | cell 58 |
| Invented names | pointer-generator copy head + attention-weight return + mixture loss | cells 42, 49, 55, 58, 67/85 |
| Garbled / looping output | beam search, repetition penalty, 3-gram blocking, min length, EOS rule | cell 62 |
| Custom text didn't match training format | auto-format in `run_model_inference` | cell 63 |
| Small batches for big models | gradient accumulation | cell 92 |
| No run records | per-run log files in `model documentation/` | cell 92 |
| Basic optimization | AdamW + selective weight decay, warmup + cosine, clipping, early stopping | cells 83–92 |

---

## 7. Fixes — STILL TO DO (detailed)

### Agreed decisions
- **Experiment tiers:** `smoke` (d64, 2/1, ~0.6M params, 3 epochs; only to check snippets run) → **`base` (d256, 6/2, 4 heads, FFN 1024, ~8.9M params, lr 5e-4, batch 32, patience 5, ~93 s/epoch; ALL real comparisons use this)** → `large` (167.8M) only after fixes work on `base`.
- **Order: measurement first, then fixes.** W&B **online** (user has an account; login via terminal). Develop on **validation** data; score the **test set once** at the end.
- Same seed for all runs (`set_seed(SEED)` before model creation and before training). Final comparisons should use ≥ 2 seeds, with bootstrap confidence intervals on ROUGE, so noise isn't mistaken for improvement.

### Step 0 — Housekeeping  ✅ COMPLETED
- **0a** cell 6: change `os.chdir('D:/College/AI/...')` to `D:/College/LLM/LLM Learning/Module 0/Module-0-Transformers-from-Scratch`. Verify `data/processed` exists after.
- **0b** cell 78: replace with `MODEL_SIZE = "smoke"|"base"|"large"` + `SEED=42` + `pick(smoke, base, large)` helper, keeping the old banner-comment style; also builds `RUN_CONFIG` for W&B. Expected check: `smoke` ≈ 0.6M params (old log: 604,865), `base` = **8,895,233** exactly.
- **0c** add `set_seed(SEED)` above `main_model = Transformer(` (cell 83) and below `LOG_FILE_PATH = ...` (cell 92).
- **0d** cell 92: `model_name_prefix = f"{total_params/1e6:.2f}M".replace(".","_") + f"_Model_{MODEL_SIZE}"`.
- Success = smoke run completes 3 epochs with decreasing loss.

### Step 1 — Weights & Biases tracking  ✅ COMPLETED
- One-time: `pip install wandb` in the `LLM` env, `wandb login` in a terminal (never paste the key into a notebook).
- Log every N steps: train loss, LR, grad-norm, tokens/s, **peak** VRAM (`torch.cuda.max_memory_allocated()`; the existing log prints `memory_allocated()`, which is NOT the peak). Per epoch: val NLL, perplexity (raw), token accuracy, mean `p_gen` (how much the model copies), epoch time. Config from `RUN_CONFIG`. A small predictions table (≤10 rows: source / reference / generated) every few epochs. Do **not** upload checkpoints (too big).
- Privacy note: tables send dataset text to wandb.ai; offer `WANDB_MODE=offline` + `wandb sync` if the user prefers.

### Step 2 — Evaluation suite (7 tracked metrics) + baseline  ✅ COMPLETED (Step 3 baseline run also done: `quiet-island-8_90M`)
The user asked for 5–7 metrics because ROUGE alone rewards copying and misses the actual failures. Suggested set:
1. **ROUGE-1 / ROUGE-2 / ROUGE-L F1** (`rouge_score`, installed) — headline overlap numbers.
2. **BLEU** (`nltk.translate.bleu_score`, with smoothing) — n-gram precision.
3. **chrF** (`nltk.translate.chrf_score`) — character n-grams; tolerant to small name/spelling variants.
4. **METEOR** (`nltk`) — needs `nltk.download('wordnet')` (an external download — ask the user; make optional).
5. **Entity accuracy (custom)** — names (speaker names + capitalized words) in the summary that occur in the dialogue = precision (1 − hallucinated-name rate); reference names recovered = recall. Directly targets the "Dale" problem.
6. **Abstractiveness (custom)** — % of summary bigrams not in the dialogue vs. the reference's %, plus length ratio vs. reference. Detects "just copies".
7. **Repetition / degeneration rate (custom)** — repeated-trigram share, empty and max-length outputs. Targets looping.
- Always also: val NLL, perplexity, token accuracy (raw/unsmoothed).
- Optional: BERTScore (needs a downloaded pretrained model → conflicts with the from-scratch spirit if misused; user's call; evaluation-only).
- **Baseline:** Lead-1 (first sentence of the dialogue, speaker tags stripped; optionally Lead-3) scored with the same suite.
- **Protocol:** per-epoch W&B curves on a fixed 100-dialogue val subset with greedy decoding; end-of-run on full val (771) with beam 4; test (768) only once for the final model. Reuse `beam_search_decode` (cell 62). Put code in the empty cells 102+.
- Step 3 = run the unchanged `base` model to produce the baseline numbers in W&B.

### Step 4 — Fix copy weights taken *after* dropout (user's list item 6)  ✅ COMPLETED — KEPT by the user (run `clever-sparrow-8_90M`, result neutral; see EXPERIMENTS.md). New accepted reference run for Step 5. Sanity-check block "Edit C" given to the user (confirm it printed row sums 1.0)
- In `MultiHeadAttention.forward` (cell 42): `attn_weights = torch.softmax(...)` → `attn_weights = self.dropout(attn_weights)` → context uses it, and later `avg_attn_weights = attn_weights.mean(dim=1)`. During training dropout zeroes/rescales entries, so the copy distribution α does **not sum to 1**, corrupting `final_dist` while training (the existing probability-sum test only ran in `eval()`).
- Fix: keep `attn_probs = softmax(scores)`; use a dropout-ed copy only for `context`; return `attn_probs.mean(dim=1)`.
- Sanity check: in `train()` mode, `final_dist.sum(-1)` ≈ 1 for every position.

### Step 5 — Restore label smoothing (item 8)  ✅ COMPLETED — KEPT by the user (revert later = `LABEL_SMOOTHING = 0.0`). New accepted reference run: `misty-forest-8_90M`. Run `misty-forest-8_90M`: neutral/mixed vs `clever-sparrow-8_90M` (val loss 2.8056 vs 2.7865, ROUGE-1 38.18 vs 37.77, entity prec/rec 89.24/53.05 vs 87.50/51.74; all near noise; see EXPERIMENTS.md). Code: NEW function `compute_smoothed_pointer_loss` + `LABEL_SMOOTHING = 0.1` in RUN_CONFIG
- Dropped when the loss moved from `CrossEntropyLoss(label_smoothing=0.1)` to `compute_pointer_nll_loss`. Add a `label_smoothing` argument: `loss = (1-ε)·NLL + ε·mean_over_vocab(−log p)` (ε = 0.1) on the final mixture distribution.
- **Edit both definitions (cells 67 and 85; the later one wins).** Use smoothing **only in the training call**; validation keeps ε = 0 so val loss stays comparable across all runs. Watch the `clamp(1e-12)` interaction (copy mixture gives many near-zero probabilities).

### Step 6 — RoPE (item 14a)  ✅ COMPLETED — WORKED VERY WELL (user verdict 2026-12-18: "outputs are much better"). Run `tiny-quilt-8_90M`: val loss 2.4828 vs 2.8056, ROUGE-1 39.51 vs 38.18, entity precision 98.70 vs 89.24; see EXPERIMENTS.md. Training side AND loader side (`run_model_inference` + checkpoint-evaluation cell read `config.get("use_rope", False)`) are both applied. New accepted reference run: `tiny-quilt-8_90M`. Open small items: re-run the first demo cell (in-memory `model=main_model`; its saved output showed repeated tokens, unexplained), optional second seed.
- Rotate Q and K in **self-attention only** (encoder self-attn, decoder self-attn); cross-attention gets no rotary. When enabled, skip adding the sinusoidal `PositionalEncoding` in `Encoder`/`Decoder` (cells 52, 55). `d_k` = 64 (even) so it works. Implement behind a `use_rope` flag (default False) and store it in the checkpoint `config`; make `run_model_inference` read it with `.get(default)`.
- Risk: without absolute positions the encoder carries order information only via relative attention; ablate against sinusoidal.

### Step 7 — SwiGLU (item 14b)  ⬜ NOT STARTED
- New `SwiGLUFeedForward` (gate and up projections, SiLU, down projection) selected by `ffn_type="swiglu"`; hidden size ≈ 2/3 of the old FFN (e.g. 680 for 1024) to keep parameter count about equal. Replace in the blocks (cells 46, 49, 58), store flag in `config`.

### Step 8 — Replace the hard 3-gram ban with SOFT repetition penalties (decoding only)  ⬜ NOT STARTED  *(added 2026-12-18 by the user's decision)*
- **Problem:** `beam_search_decode` (anchor `no_repeat_ngram_size`) sets `log_probs[banned_id] = -inf` for any token that would complete an already-seen 3-gram of *token ids*. The tokenizer is WordPiece, so a long/rare name is several pieces (`yash ##as ##wini`) and repeated names or phrases are legitimately repeated 3-grams of pieces ("Sandra met Tom" the second time). The hard ban can cut a name the second time it appears or force a wrong continuation. The multiplicative `repetition_penalty=1.3` already discourages repeats too; one demo needed 2.5 (per-sample tuning is a smell).
- **Decision (user):** do NOT hard-ban; **penalize repeated tokens softly instead** (never `-inf`, so a repeated name can still come back when the model's probability for it is strong). Options considered, from a generic external chat answer (treat as hypotheses to test on OUR validation data, not as established facts):
  1. **Frequency/presence penalties** (what OpenAI-style APIs expose): subtract `frequency_penalty × count_so_far` (grows with every repeat) and `presence_penalty` (a flat amount once the token has appeared) from the log-prob. Never `-inf`. *Primary plan.* Implement as new args of `beam_search_decode`, set `no_repeat_ngram_size=0` to switch the hard ban off; keep the existing `repetition_penalty` either as is or set to 1.0 while tuning (test one setting at a time).
  2. **Cheap partial fix:** keep the n-gram ban but never ban a candidate token that continues a word (vocab entries starting with `##`), so split names can finish; precompute `CONT_IDS = {id for tok,id in tokenizer.get_vocab().items() if tok.startswith("##")}` and `continue` over them in the ban loop.
  3. **Whole-word blocking:** decode the history into words, build word-level 3-grams, ban only when a candidate starts a new word completing a repeated word 3-gram (more code, the "correct" version of the hard rule).
  4. **Coverage mechanism** (See et al. 2017): attacks the cause (attention returning to the same source span) — a *model + loss change* (running attention total per source token + coverage loss), so it needs a retrain and its own medium run; could allow dropping the n-gram ban entirely. Already on the README ideas list.
- **How to evaluate (no retraining needed for options 1–3):** decoding-only change → score an EXISTING checkpoint (e.g. `artifacts/quiet-island-8_90M_best_model.pt`) with the "STEP 2f" checkpoint-evaluation cell, once per decoding setting, on the 771 validation dialogues (tune ONLY on validation; test set stays untouched). Watch: `repeat_trigram_rate` (must stay ~0), `entity_precision` / `entity_recall`, ROUGE-1/2/L, `length_ratio`, `maxlen_rate`, plus manual look at the Nathaniel / True Detective / Warsaw / Jon / Alex-Sam demo cases. Record every decoding setting and its scores in EXPERIMENTS.md (decoding settings are NOT part of the run name; note them in the row).
- **Order note:** independent of Steps 4–7 (no training); keep it one-change-at-a-time (hard ban off + penalty on = ONE change; do not also retune `alpha`/`min_tgt_len` in the same evaluation). Most informative once the best trained model is chosen, but it can be tried on the baseline checkpoint any time.

### After the planned steps (backlog)
- **Re-run the diagnostics** from `p1_verification` on a trained refactored model: shuffled-source loss gap (old 1.37×; target gap > 2.0) and cross-attn/self-attn gradient ratio (old 0.413).
- 50-sample manual error taxonomy: hallucinated entity, role reversal, entity omission, grammatical derailment.
- Final test-set evaluation (once), compare vs. Lead-1; optionally 2+ seeds.
- Data is the bottleneck: consider data augmentation or other regularization (dropout/label-smoothing tuning), or more unlabeled dialogue text (must keep the from-scratch rule).
- Copy operates on WordPiece fragments → long/rare names get stitched wrongly (e.g. `decyla`). Ideas: whole-word/char-level copy, coverage mechanism against repeated copying.
- Beam search without KV cache is slow; add caching before evaluating big models.
- Repetition penalty (1.3) and 3-gram blocking can wrongly penalize legitimately repeated names; one demo needed penalty 2.5 (per-sample tuning is a smell — tune decoding on validation data only).
- Optional polish from the retired brief: `DATASET_CARD.md` (license audit), `requirements.txt`, tests (shape/mask/overfit/generation), pinned versions, README results table with real metrics, `.gitignore` for checkpoints.

### Known problems / traps in the code
- Cell 6 path (above). The first three cells contain `%reset -f`: always run top-down.
- `if TRAIN_MAIN_MODEL : print(stop)` is a deliberate stop; remove/skip it intentionally when you want to train.
- Stale comments: some say "WordPiece 512 // 8" or "4× d_model" for large models (it is 2×). Cosmetic.
- `torch.cuda.memory_allocated()` is logged as VRAM (underestimates peak). The 167.8M run's 0.1 steps/s may be GPU-memory spill into system RAM (hypothesis, unmeasured).
- `Model_Fixes_Combined.md` errors: says baseline = 25,793,664 params (actual 25,789,760); lists several features as both "pending" and "completed"; says `MAX_SRC_LEN=384` (code uses 400); its "Post-LN gradient starvation" explanation is a hypothesis, not proven by the 0.41 ratio alone.
- `README.md` claims the copy head "fixed" hallucination; evidence is training-split examples only.
- Old checkpoints (`p1` era) don't load with the current tokenizer/model; checkpoints in `artifacts/` are 70 MB–2 GB each.

---

## 8. Current status (update this section as work proceeds)

> **Per-run history lives in [`EXPERIMENTS.md`](EXPERIMENTS.md)** (run name → code state → changes → results → verdict). Read it to know which run contains which change (e.g. which run has the attention-dropout fix). **After EVERY training run, update EXPERIMENTS.md before proposing the next change.**

- **2026-12-18:** Steps 0, 1, 2, 3 are DONE and verified: presets (named `"small"` / `"medium"` / `"large"` in the notebook — `small`=0.63M pipeline test, `medium`=8,895,233 params = the former "base"), seeding, Weights & Biases tracking (project `transformer-dialogue-summarization`, no weights/code/console uploaded), 7-metric evaluation suite + Lead-1/Lead-3 baselines, end-of-run full validation evaluation (`RUN_FINAL_EVAL`), checkpoint-evaluation cell, random run names `adjective-noun-<params>M` shared by W&B and local files. **Baseline = `quiet-island-8_90M`** (val loss 2.7816, ROUGE-1 37.85; see EXPERIMENTS.md).
- **Step 4 (attention-dropout fix)** edits A and B are applied in the notebook's `MultiHeadAttention` cell (anchor `avg_attn_weights = attn_probs.mean(dim=1)`). Comparison run `clever-sparrow-8_90M` finished: **neutral** vs baseline `quiet-island-8_90M` (val loss 2.7865 vs 2.7816, ROUGE-1 37.77 vs 37.85; all within noise). The user decided to KEEP the fix. `clever-sparrow-8_90M` is the new accepted reference run. The train-mode sanity check ("Edit C") passed (row sums min = max = 1.0). **Step 5 (label smoothing) code is applied** (new function `compute_smoothed_pointer_loss`, used for the TRAIN loss only; validation stays raw `compute_pointer_nll_loss`; `LABEL_SMOOTHING = 0.1`); the comparison medium run is pending.
- **Notebook layout facts (for giving paste locations):** definitions that the training cell calls live in cells BEFORE it ("EVALUATION HELPERS" cell after `run_model_inference`; "WEIGHTS & BIASES SETUP" cell after the hyperparameter cell); the training cell is anchored by `STEP 3: MAIN TRAINING LOOP`; evaluation calls (baselines, checkpoint evaluation) are under the `# 12) Evaluation` heading. The user cannot see cell numbers — always give Ctrl+F text anchors (check they are unique first), plus the whole code to replace; for a new cell, give the anchor of the cell above it.
- **Step 5 result (2026-12-18):** `misty-forest-8_90M` finished (see EXPERIMENTS.md Section 4): neutral/mixed, no clear gain; user decided to KEEP it. `misty-forest-8_90M` is the accepted reference run (to revert later set `LABEL_SMOOTHING = 0.0`).
- **Step 6 result (2026-12-18):** RoPE run `tiny-quilt-8_90M` is a big win (val loss 2.4828, ROUGE-1/2/L 39.51/17.35/33.04, entity precision 98.70); adopted by the agent at the user's request. Caveats: novel-bigram % 54.6 (more copying), length ratio 0.50. The old "data-limited plateau" conclusion is revised (position encoding was part of the limit). The loader fix is now pasted; demos on the RoPE checkpoint are coherent and the user judges the outputs "much better". `USE_ROPE = True` is now set in the hyperparameter cell (all later runs include RoPE).
- **Next action:** (Step 6 is complete) → Step 7 (SwiGLU), one change + one medium run compared with the last accepted run (now `tiny-quilt-8_90M`); Step 8 (soft repetition penalties, decoding only) can be evaluated on existing checkpoints any time.
