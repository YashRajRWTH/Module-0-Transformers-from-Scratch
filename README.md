# Transformer from Scratch : Abstractive Dialogue Summarization

An encoder-decoder Transformer that has been written, trained, debugged and evaluated from first principles in PyTorch. It reads a multi-speaker chat and writes a short summary. There are no pretrained weights, no pretrained tokenizer and no `nn.Transformer`: attention, rotary embeddings, SwiGLU, the pointer-generator copy head and beam search are all implemented from scratch.

**Skills : Transformers · PyTorch · RoPE · SwiGLU · Pointer-Generator · Beam Search · Multi-GPU Parallel Training (DataParallel, 2× T4) · Comet / W&B Model Tracking**

## Results at a glance

Measured on 771 validation dialogues (that do not appear in the training set).

| | Baseline (8.9M) | **With RoPE, Init Fix, Beam-Search <br>and Point-Generators (8.9M)** | Change |
| :--- | ---: | ---: | ---: |
| Validation perplexity | 16.14 | **11.97** | **−26%** |
| Validation token accuracy | 40.8% | **49.3%** | **+8.5 pts** |
| ROUGE-2 | 14.19 | **17.35** | **+22%** |
| Names in summaries that are not in the chat | 11.8% | **1.3%** | **9× fewer** |

- **An 8.9M-parameter model matched one 33× larger.** It trains in about 22 minutes on a laptop GPU (RTX 4060, 8 GB).
- **It clearly beats the extractive baseline.** ROUGE-2 is 17.35, against 10.17 for copying the first three messages (Lead-3).
- **Trained models from 0.63M to 294M parameters**, on one laptop GPU and on two Kaggle T4s.
- **Parallel processing on 2 GPUs.** The 294M-parameter models were trained with data parallelism (`nn.DataParallel`), splitting every batch across two Tesla T4s.

## What improved the model

On the 8.9M model we changed one thing per run, with a fixed seed and the same evaluation code. Two ideas worked by a wide margin.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/what_helped_dark.png">
  <img alt="Change on the 8.9M model from three steps. RoPE adds 8.6 points of token accuracy, 3.05 ROUGE-2 and 9.5 points of name precision; the attention-dropout fix and label smoothing are within noise." src="assets/what_helped_light.png">
</picture>

**Rotary position embeddings (RoPE)** replaced sinusoidal positions in self-attention and added no parameters. On the 8.9M model, compared with the previous run:

| 8.9M model | Before RoPE | With RoPE |
| :--- | ---: | ---: |
| Validation loss | 2.81 | **2.48** |
| Validation perplexity | 16.54 | **11.97** |
| Validation token accuracy | 40.7% | **49.3%** |
| ROUGE-1 / 2 / L | 38.18 / 14.30 / 31.14 | **39.51 / 17.35 / 33.04** |
| Name precision | 89.2% | **98.7%** |

### Training curves

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/training_curves_dark.png">
  <img alt="Validation perplexity and token accuracy per epoch for 13 runs. The three RoPE runs reach perplexity near 12 and accuracy of 48 to 49 percent; the ten sinusoidal runs stay above perplexity 15 and below 43 percent accuracy." src="assets/training_curves_light.png">
</picture>

<sub>Not plotted: runs that failed or were trained before the initialization fix, short pipeline checks, interrupted runs, and one repeat of the 0.63M model. The 0.63M curve continues to epoch 30 (perplexity 23.6), and the 294M sinusoidal run was logged for 6 epochs only (early stopping due to plateau of val loss).</sub>

### Scaling study

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/scaling_dark.png">
  <img alt="Best validation perplexity against model size. Sinusoidal models flatten near 15 to 16 from 8.9M parameters upward. RoPE models sit near 12 at 8.9M, 168M and 293M." src="assets/scaling_light.png">
</picture>

Beyond about 9M parameters, extra size stopped helping. The larger models overfit after 5 to 6 epochs, which suggests that the 14.7k training dialogues are now the limit. The RoPE recipe improved results by a similar amount at all three sizes where we could compare.

### Final validation scores

Beam search (width 4), using the checkpoint with the lowest validation loss.

| Model | Params | Perplexity | Token acc. | ROUGE-1 / 2 / L | Name precision | Hardware, time per epoch |
| :--- | ---: | ---: | ---: | :---: | ---: | :--- |
| Lead-3 (first 3 messages) | – | – | – | 32.67 / 10.17 / 25.46 | 100%* | – |
| Baseline | 8.9M | 16.14 | 40.8% | 37.85 / 14.19 / 30.76 | 88.2% | RTX 4060, 93 s |
| + Attention-dropout fix | 8.9M | 16.22 | 40.4% | 37.77 / 14.26 / 30.81 | 87.5% | RTX 4060, 94 s |
| + Label smoothing | 8.9M | 16.54 | 40.7% | 38.18 / 14.30 / 31.14 | 89.2% | RTX 4060, 95 s |
| **+ RoPE** | **8.9M** | **11.97** | **49.3%** | **39.51 / 17.35 / 33.04** | **98.7%** | RTX 4060, 100 s |
| + SwiGLU, scaled up | 167.9M | 11.65 | 49.3% | 40.56 / 17.82 / 33.98 | 96.6% | RTX 4060, 17 min |
| + SwiGLU, scaled up | 293.5M | 12.10 | 48.1% | 38.67 / 16.19 / 32.39 | 95.7% | 2× T4 (Kaggle), 25 min |

<sub>Name precision is the share of capitalized names in the summary that occur in the dialogue. *Lead-3 scores 100% by construction because it only copies. Configurations and verdicts for each run are in [EXPERIMENTS.md](EXPERIMENTS.md).</sub>

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture_dark.png">
  <img alt="Vertical diagram of the modified Transformer, with ten numbered changes in blue: speaker tags, shared embedding, no sinusoidal positions, Pre-LN, RoPE on Q and K in self-attention, SwiGLU, six encoder and two decoder layers, attention weights reused for copying, a pointer-generator head, and beam search." src="assets/architecture_light.png">
</picture>

The layer counts shown are for the 8.9M model. At each step, the pointer-generator head uses the attention context, the decoder state and the current input word to decide whether to generate a word or copy one from the chat:

`P(w) = p_gen · P_vocab(w) + (1 − p_gen) · Σ attention on source positions where w appears`

## Model configurations

These settings come from the training code and run logs. Validation numbers are for the best checkpoint.

| | Vanilla 25.8M | 0.63M | **8.9M (best value)** | 33.5M | 168M | 293M |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Architecture** | | | | | | |
| Exact parameters | 25,789,760 | 629,633 | **8,895,233** | 33,539,585 | 167,881,729 | 293,460,993 |
| `D_MODEL` | 384 | 64 | **256** | 512 | 1024 | 1024 |
| Encoder / decoder layers | 4 / 4 | 2 / 1 | **6 / 2** | 8 / 4 | 10 / 6 | 12 / 8 |
| Attention heads (size of each) | 6 (64) | 2 (32) | **4 (64)** | 8 (64) | 8 (128) | 16 (64) |
| `EXPANSION_DIM` | 1536 | 128 | **1024** | 1024 | 2048 | 4096 |
| Feed-forward type | ReLU | ReLU | **ReLU** | ReLU | SwiGLU (hidden 1368) | SwiGLU (hidden 2728) |
| Positions | Sinusoidal | Sinusoidal | **RoPE** | Sinusoidal | RoPE | RoPE |
| Dropout | 0.15 | 0.1 | **0.1** | 0.1 | 0.1 | 0.1 |
| **Training** | | | | | | |
| Batch size × accumulation | 32 × 1 | 64 × 1 | **32 × 1** | 32 × 1 | 8 × 4 | 16 × 2 (8 per GPU) |
| Peak learning rate | 4e-4 | 5e-4 | **5e-4** | 5e-4 | 3e-4 | 3e-4 |
| Label smoothing | 0.1 | 0 | **0.1** | 0 | 0.1 | 0.1 |
| Max epochs / patience | 12 / – | 30 / 6 | **30 / 5** | 30 / 3 | 30 / 3 | 30 / 3 |
| Best epoch / epochs run | 10 / 12 | 30 / 30 | **8 / 13** | 6 / 9 | 6 / 9 | 5 / 8 |
| Hardware | RTX 4060 | RTX 4060 | **RTX 4060** | RTX 4060 | RTX 4060 | 2× Tesla T4 |
| **Result** | | | | | | |
| Validation loss | 4.536* | 3.162 | **2.483** | 2.721 | 2.456 | 2.493 |
| Validation perplexity | 93.3* | 23.6 | **11.97** | 15.2 | 11.65 | 12.10 |
| Run or log name | – | `0_63M_…170303` | **`tiny-quilt`** | `33_54M_…203903` | `mellow-harbor` | `misty-pickle` |

<sub>*Not comparable with the other columns: the vanilla model was scored with label smoothing, an older tokenizer and 128-token inputs.</sub>

**Shared settings** (all models except the vanilla one, unless noted)

| Setting | Value |
| :--- | :--- |
| Data | 14,685 training and 771 validation dialogues |
| Tokenizer | WordPiece, 8,000 tokens, trained on the training split only |
| Maximum length | 400 source tokens, 80 summary tokens (vanilla: 128 and 64) |
| Optimizer | AdamW, betas (0.9, 0.98), eps 1e-8, weight decay 0.01 (not applied to biases or LayerNorm) |
| Learning rate schedule | Linear warmup for the first 5% of steps, then cosine decay to 1% of the peak |
| Gradient clipping | 1.0 |
| Early stopping | On validation loss, minimum improvement 0.001 |
| Precision | FP32 |
| Seed | 42 |
| Beam search | Width 4, length penalty 0.5, repetition penalty 1.3, no repeated 3-grams, 8 to 80 tokens |


## Diagnosing before scaling

The first version, a standard 25.8M-parameter Transformer, wrote fluent summaries about people who were not in the chat. Following are the issues we faced before adding capacity.

| Issues found | Evidence | Architectural changes |
| :--- | :--- | :--- |
| Inputs were cut off | 43% of training dialogues exceeded the 128-token limit | Raised the limit to 400 tokens; about 3.5% are still cut |
| Data leakage | 93 validation and test dialogues were duplicates from other splits | Removed them; validation is 771 and test is 768 |
| The decoder barely used the chat | Swapping in the wrong dialogue raised loss only 1.37× | Deeper encoder, shallower decoder, and a copy head |
| Weak gradients into cross-attention | 0.41× the gradient norm of self-attention | Pre-LN residual blocks |
| Duplicated embedding tables | About 6.1M redundant parameters | Three-way weight tying |
| Copy weights did not sum to 1 in training | They were read after dropout | Copy head now uses the clean attention weights |

**The initialization bug.** Sharing one embedding table with the output layer made PyTorch's default initialization produce huge logits, with a first-epoch loss of 11.8, worse than random guessing (9.0). Switching to `N(0, 1/√d_model)` cut it to 5.3 and raised final token accuracy from 20.9% to 32.3%. This was measured on the 0.63M model, before the 8.9M runs began.

## Sample outputs

Each topic shows the mistake first, then the output after the change.

### 1. Embedding Initialization

```text
Nigel: I've just watched the first four episodes of True Detective, season 3
Brett: I've seen them
Charles: any thoughts?
Nigel: it's pretty good
Nigel: maybe not as good as the first season but still, enjoyable
Brett: I'd wait till all the eps are out, so far so good
Charles: well, seems like I have a new series on my list :D
```

| | Summary | What happened |
| :--- | :--- | :--- |
| **Ground truth** | Nigel and Brett have seen the first four episodes of True Detective's third season and they like them. Charles will watch this series too. | |
| **Before** : default initialization (18.5M) | Charles's new season of the first season of Decttes of the new series, but Bretttes are still on the first four season of four episodes of the series, so Nigeltesive series as well as well, but Nigelcttective as a new seasons are good season of them out of the episodes of four seasons of them as well on the new season | Training stalled, so the text is broken |
| **After** : scaled initialization (168M) | Nigel watched the first four episodes of True Detective season. | Short, readable and on topic |


### 2. Speaker Tags (+ Pointer-Generator) 

```text
Alex: Are you coming to the lab meeting at 3 PM?
Sam: I have a dentist appointment, will be late by 30 mins.
Alex: Okay, I'll update the team and save the slides for you.
```

| | Summary | What happened |
| :--- | :--- | :--- |
| **Ground truth** | Sam will be late for the meeting; Alex will inform the team. | |
|  **Before** : vanilla Transformer (25.8M) | Alex will be late for the meeting at 3:30. Alex will pick Alex up at 3. 30. | Blames the wrong person and repeats itself |
| **After** : pointer-generator | Sam is coming to the lab meeting at 3:30 PM. | Right person; combines "3 PM" and "late by 30 mins" |
| **After** : pointer-generator (168M) | Sam will be late for the lab meeting. | Right person and right event |

### 3. Pointer-generator 

*Same chat as example 1.*

<details>
<summary><b>Read the full dialogue (7 messages)</b></summary>

```text
Nigel: I've just watched the first four episodes of True Detective, season 3
Brett: I've seen them
Charles: any thoughts?
Nigel: it's pretty good
Nigel: maybe not as good as the first season but still, enjoyable
Brett: I'd wait till all the eps are out, so far so good
Charles: well, seems like I have a new series on my list :D
```

</details>

| | Summary | What happened |
| :--- | :--- | :--- |
| **Ground truth** | Nigel and Brett have seen the first four episodes of True Detective's third season and they like them. Charles will watch this series too. | |
| **Before** : vanilla Transformer (25.8M) | Brett has watched the first season of the new season of **Thrones**. | Invents a show nobody mentioned |
|  **After** : pointer-generator (168M) | Nigel watched the first four episodes of **True Detective** season. | Copies the real name from the chat |

### 4. RoPE 

*Same chat as example 1.*

<details>
<summary><b>Read the full dialogue (7 messages)</b></summary>

```text
Nigel: I've just watched the first four episodes of True Detective, season 3
Brett: I've seen them
Charles: any thoughts?
Nigel: it's pretty good
Nigel: maybe not as good as the first season but still, enjoyable
Brett: I'd wait till all the eps are out, so far so good
Charles: well, seems like I have a new series on my list :D
```

</details>

| | Summary | What happened |
| :--- | :--- | :--- |
| **Ground truth** | Nigel and Brett have seen the first four episodes of True Detective's third season and they like them. Charles will watch this series too. | |
| **Before** : sinusoidal positions (168M) | Nigel watched the first four episodes of True Detective season. | Loses the season number |
|  **After** : RoPE (168M) | Nigel has just watched the first four episodes of True Detective' **season 3**. | Keeps the title and the season |

Across the validation set, RoPE raised name precision from 89.2% to 98.7% on the 8.9M model.

### 5. Final Model (with all changes combined) on unseen dialogues

<details>
<summary><b>Read the full dialogue (24 messages)</b></summary>

```text
Jackie: Madison is pregnant
Jackie: but she doesn't wanna talk about it
Iggy: why
Jackie: I don't know why because she doesn't wanna talk about it
Iggy: ok
Jackie: I wanted to prepare you for it because people get super excited and ask lots of questions
Jackie: and she looked way more anxious than excited
Iggy: she's probably worrying about it
Iggy: she's taking every commitment really seriously
Jackie: it could be money problems or relationship problems
Iggy: or maybe she wants an abortion
Jackie: it could be all of the above
Iggy: but you know what?
Iggy: once my friend was pregnant and I couldn't bring myself to be happy about it
Jackie: why?
Iggy: I felt they were immature and I couldn't picture this couple as parents
Jackie: I felt similar way on Patricia's wedding
Iggy: Patricia Stevens?
Jackie: yes
Iggy: so we're talking about the same person
Jackie: what a coincidence
Jackie: so she's pregnant?
Iggy: she thought she was
Jackie: damn...
```

</details>

| | Summary | What happened |
| :--- | :--- | :--- |
| **Ground truth** | Madison is pregnant but she doesn't want to talk about it. Patricia Stevens got married and she thought she was pregnant. | |
|  **RoPE model** (168M) | Madison is pregnant. She doesn't want to talk about it. | Main point is correct; leaves out Patricia |

<sub>These are real model outputs, with only the spacing around punctuation tidied. The models compared under each topic also differ in other ways, such as size, so the examples illustrate each change and the validation scores above measure it. The 168M outputs for the True Detective chat use a repetition penalty of 2.5 instead of the default 1.3.</sub>


## Repository

| Path | Contents |
| :--- | :--- |
| [`model_training_p5.ipynb`](model_training_p5.ipynb) | Main notebook: model, training, evaluation, inference |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | Registry of runs, changes, metrics and decisions |
| [`Others/`](Others) | Earlier stages: data processing, vanilla baseline, audits, multi-GPU Kaggle notebook |
| [`model documentation/`](model%20documentation) | Per-epoch logs for the local training runs |
| [`Kaggle/`](Kaggle) | 2× T4 run logs and the Comet upload script |
| [`data/`](data) | SAMSum splits and the trained tokenizer |

Checkpoints (up to 2 GB each) are not stored in the repository.

**Data:** [SAMSum](https://huggingface.co/datasets/knkarthick/samsum), licensed CC BY-NC-ND 4.0 (non-commercial).
**References:** [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [Pointer-Generator Networks](https://arxiv.org/abs/1704.04368) · [RoPE](https://arxiv.org/abs/2104.09864) · [SwiGLU](https://arxiv.org/abs/2002.05202) · [Weight tying](https://arxiv.org/abs/1608.05859)
