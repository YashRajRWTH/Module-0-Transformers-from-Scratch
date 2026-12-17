# Master Blueprint: Transformer Fixes, Diagnostics, and Architecture Improvement Plan

**Project**: From-Scratch Encoder–Decoder Transformer for Dialogue Summarization  
**Workspace**: `Module-0-Transformers-from-Scratch`  
**Primary Dataset**: SAMSum Dialogue Summarization (`knkarthick/samsum`, ~14.7k dialogues)  
**Target Hardware**: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), Intel Core i7, Windows  
**Current Baseline**: 25.79M Parameter Model (`model_training_p2.ipynb`), Pure FP32, 12 Epochs  
**Target Document**: Consolidated Master Reference for Antigravity IDE / Gemini Implementation  

---

## 1. Executive Summary & Root-Cause Analysis

During testing of the 25.79M parameter model (`d_model=384`, 4 Encoder Layers, 4 Decoder Layers, 6 Heads, FFN 1536) in `model_training_p2.ipynb`, several critical failure modes emerged despite training loss steadily declining from 6.43 to 3.66:

### 1.1 Observed Symptoms & Failure Cases
1. **Entity Hallucination ("The Dale Phenomenon")**:
   * *Source Dialogue*: Nathaniel and Cameron discuss Nathaniel stopping breathing in his sleep and seeing a doctor in 2 days.
   * *Model Output*: `"Dale is in the doctor ' s been sick. She will be back in 2 days and she has a fever."`
   * *Diagnosis*: The model recognized the semantic domain (medical / doctor / 2 days), but lacked a mechanism to copy low-frequency entity tokens (`"Nathaniel"`). In an 8,000 subword vocabulary, rare names are overwhelmed by high-frequency training-set collocations. The Decoder's unconditioned language-modeling head overpowered cross-attention, triggering a memorized training template featuring `"Dale"` and `"fever"`.
2. **N-Gram Collocation Hijacking**:
   * *Source Dialogue*: Nigel, Brett, and Charles discuss *True Detective Season 3*.
   * *Model Output*: `"Brett has seen the new season of Thrones. He ' s watched it, but he ' ll be a good time on the first."`
   * *Diagnosis*: The bigram `"season of"` overwhelmingly co-occurs with `"Thrones"` across conversational corpora. Without strong entity grounding, greedy decoding committed to the strongest statistical n-gram transition.
3. **Speaker Role-Reversal & Coreference Confusion**:
   * *Source Dialogue*: Sam informs Alex that he has a dentist appointment at 3 PM and will be late 30 mins; Alex says he will update the team.
   * *Model Output*: `"Alex will be late at the meeting. Sam is coming to the dentist appointment at 3 : 30 pm."`
   * *Diagnosis*: Self-attention treats speaker tags (`"Alex:"`, `"Sam:"`) as plain tokens without explicit segment or speaker-turn embeddings. The model struggled to map pronouns (*"I"*, *"you"*) back to the correct speaker.
4. **Validation Loss Plateau (Perplexity ~93.3)**:
   * Validation loss halted at **4.536** by Epoch 10 (Perplexity $\approx 93.3$, next-token accuracy $\approx 33.48\%$). Training further without architectural/data changes causes pure training-set memorization without improving generalization.
5. **Decoupled Vocabulary Inefficiency (Parameter Waste)**:
   * The model instantiates three separate embedding matrices (`encoder.tok_embed`, `decoder.tok_embed`, and `linear_head`), consuming $3 \times 8000 \times 384 \approx \mathbf{9.22\text{M}}$ parameters—over **35% of the total parameter budget** wasted on decoupled lookups.
6. **Teacher-Forcing vs. Autoregressive Exposure Bias**:
   * During training, the decoder receives perfect ground-truth history at every step. At inference, greedy decoding feeds its own errors back into itself, causing small distribution shifts to compound into ungrammatical gibberish.

---

## 2. Non-Negotiable Project & Engineering Constraints

1. **Strictly From Scratch**: No pretrained weights (BERT, T5, GPT, BART), no pretrained tokenizers, and no external inference APIs.
2. **Local Hardware Fit**: Must execute locally on the NVIDIA RTX 4060 Laptop GPU (8 GB VRAM). VRAM must remain well below 6 GB and throughput $\ge 10$ steps/sec.
3. **Data Integrity & Hygiene**:
   * Tokenizer must be trained **only** on `train.json`.
   * Splits (`train`: 14,685, `val`: 818, `test`: 814) must remain strictly partitioned.
   * Distinguish between diagnostic checks run on `train_df` and true evaluations on unseen `val_df` / `test_df`.
4. **Execution Protocol (Antigravity Rule)**: Provide clean, self-contained, inline code cells with exact instructions so the user can copy, paste, and run them manually in their notebook environment without silent automated rewrites.
5. **Diagnostic Discipline**: Do not add model capacity or complex modules blindly. Verify data alignment, masks, gradient flow, and source-conditioning before modifying architectures.

---

## 3. Master Phased Implementation Roadmap

```mermaid
flowchart TD
    subgraph Phase 1: Zero-Retraining Inference Upgrade
        P1[Implement Beam Search Width 4] --> P1B[Add 3-Gram Blocking & Length Penalty]
        P1B --> P1C[Test on Existing 25.8M Checkpoint]
    end

    subgraph Phase 2: Pipeline & Masking Audit
        P2A[Source/Target Shifting & Mask Audit] --> P2B[Shuffled-Source Cross-Attention Test]
        P2B --> P2C[Finite Gradient Norm Checks]
    end

    subgraph Phase 3: Core Architecture Refactoring
        P3A[3-Way Weight Tying - Saves 6.1M Params] --> P3B[Pre-LN Residual Connections]
        P3B --> P3C[Asymmetric 6-Enc / 2-Dec Layers]
        P3C --> P3D[Speaker / Utterance Markers]
    end

    subgraph Phase 4: Copy Mechanism
        P4A[Pointer-Generator Switch p_gen] --> P4B[Cross-Attention Copy Distribution]
        P4B --> P4C[Joint Vocab + Copy Loss]
    end

    subgraph Phase 5 & 6: Training & Evaluation
        P5A[Retrain ~19.6M Refactored Model] --> P5B[Validation Early Stopping Patience 3]
        P5B --> P6[Quantitative Test ROUGE-1/2/L & Baseline Comparison]
    end

    P1C --> P2A
    P2C --> P3A
    P3D --> P4A
    P4C --> P5A
```

---

## 4. Phase 1 — Zero-Retraining Inference Upgrade (Immediate)

Before touching any weights or retraining, upgrade the inference engine to eliminate greedy decoding collapse and exposure bias.

### Fix 1.1: Beam Search with N-Gram Repetition Blocking & Length Penalty
* **Problem**: Greedy `argmax` commits permanently to the single most probable token at each step $t$. When perplexity is ~93, single-token errors occur frequently and compound into incoherent phrases.
* **Mechanism**:
  1. **Hypothesis Tracking**: Maintain the top $K=4$ most probable sequence hypotheses at each decoding step based on cumulative log probability:
     $$\text{Score}(y_{1:t}) = \sum_{i=1}^t \log P(y_i \mid y_{<i}, x)$$
  2. **Length Normalization**: Apply a length penalty exponent $\alpha = 0.7$ to prevent the search from favoring unnaturally short summaries:
     $$\text{Score}_{norm}(y) = \frac{\text{Score}(y)}{((5 + |y|) / 6)^\alpha}$$
  3. **No-Repeat Tri-Gram Constraint (`no_repeat_ngram_size=3`)**: Dynamically sets the logit of any candidate token that would form an already generated 3-gram to $-\infty$. This stops repetitive cyclic phrases (`"in the doctor... has a doctor..."`) without damaging valid bi-grams.
* **Implementation Target**: Modify `run_model_inference` in [model_training_p2.ipynb](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p2.ipynb) to support both `greedy` and `beam_search` modes.

---

## 5. Phase 2 — Pipeline, Masking & Conditioning Audit (Diagnostics)

### Audit 2.1: Data Alignment & Truncation Inspection
* Confirm that source dialogues and target summaries are strictly paired with zero row-index drift.
* Measure and log sequence truncation rates at `max_src_len=128` and `max_tgt_len=64`. Ensure crucial speaker names at the dialogue start or key conclusions at the dialogue end are not silently truncated.
* Verify special tokens: `<PAD>` (0), `<UNK>` (1), `<SOS>` (2), `<EOS>` (3). Ensure `<SOS>` and `<EOS>` are strictly reserved for generation boundaries.
* Note: Prior evaluation examples in cells 118–123 sampled from `train_df`. Explicitly add diagnostics that evaluate on both `train_df` (memorization check) and `val_df` / `test_df` (generalization check).

### Audit 2.2: Target Shifting, Padding, and Attention Masks
Confirm the exact sequence-to-sequence teacher-forcing tensor contract:
* **Decoder Input**: `[<SOS>, y_1, y_2, ..., y_{T-1}]`
* **Target Labels**: `[y_1, y_2, ..., y_T, <EOS>]`
* **Loss Function**: `nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)` — ensure `<PAD>` positions contribute 0 loss and 0 gradient.
* **Causal Mask**: Lower-triangular boolean mask `torch.tril` of shape `[1, 1, tgt_len, tgt_len]`. Confirm position $i$ cannot attend to position $j > i$.
* **Source Mask**: Shape `[batch, 1, 1, src_len]` where padded positions are set to `False` (or $-10^9$ additive bias). Ensure padded dialogue positions cannot be attended to in either encoder self-attention or decoder cross-attention.

### Audit 2.3: Shuffled-Source Cross-Attention Conditioning Test
A critical test to verify whether the decoder is truly reading the encoder or acting as an unconditioned language model:
1. Feed the normal validation batch: `(source_i, target_i)`. Compute $\text{Loss}_{normal}$.
2. In the same validation batch, randomly permute the source dialogues across the batch while keeping the targets identical: `(source_{\pi(i)}, target_i)`. Compute $\text{Loss}_{shuffled}$.
* **Interpretation**:
  * If $\text{Loss}_{shuffled} \gg \text{Loss}_{normal}$, the decoder is actively conditioning on the source dialogue representations.
  * If $\text{Loss}_{shuffled} \approx \text{Loss}_{normal}$, the cross-attention path is ineffective, detached, or ignored, proving the decoder is hallucinating from internal priors alone.

### Audit 2.4: Layer-Wise Gradient Norm Inspection
* Run a single backward pass on a sample batch and compute gradient L2 norms for:
  $$\|\nabla_{\theta} L\|_{\text{encoder}}, \quad \|\nabla_{\theta} L\|_{\text{cross\_attention}}, \quad \|\nabla_{\theta} L\|_{\text{decoder\_self\_attn}}$$
* Ensure cross-attention projections ($W_q, W_k, W_v$) have finite, non-zero gradients and are not suffering from vanishing gradients.

---

## 6. Phase 3 — High-Impact Core Architecture Refactoring

Once diagnostics confirm the pipeline is sound, implement the structural upgrades.

### Fix 3.1: 3-Way Weight Tying (Embedding Sharing)
* **Rationale**: Decoupled embeddings in small vocabularies force the model to independently learn representations for rare tokens (like names) in both encoder and decoder spaces.
* **Action**: Tie all three embedding matrices:
  $$\mathbf{W}_{\text{enc\_embed}} = \mathbf{W}_{\text{dec\_embed}} = \mathbf{W}_{\text{linear\_projection}}^T \in \mathbb{R}^{8000 \times 384}$$
* **Impact**: Saves **6,144,000 parameters** (~24% model reduction). Directs gradient updates from both encoder source reading and decoder word generation into a unified, regularized token representation space.

### Fix 3.2: Asymmetric Encoder–Decoder Depth (6 Encoder / 2 Decoder Layers)
* **Rationale**:
  * Reading a multi-turn, multi-speaker dialogue with slang and coreference is hard (requires deep contextual reasoning).
  * Generating a 20-word summary is syntactically simpler.
  * Symmetrical 4-layer decoders have sufficient parameter capacity to overfit and act as autonomous language models.
* **Action**:
  * Increase Encoder layers to **6**.
  * Decrease Decoder layers to **2**.
* **Impact**: Forces the decoder to rely directly on cross-attention representations, while giving the encoder 50% more attention depth to resolve speaker roles and dialogue flow.

### Fix 3.3: Pre-Layer Normalization (Pre-LN) Residual Stream
* **Rationale**: The baseline uses Post-LN: $x_{l+1} = \text{LayerNorm}(x_l + \text{SubLayer}(x_l))$. Gradients traveling backward through 4 stacked LayerNorms get scaled down, weakening gradient flow to encoder cross-attention.
* **Action**: Refactor all Encoder and Decoder blocks to Pre-LN:
  $$x_{l+1} = x_l + \text{SubLayer}(\text{LayerNorm}(x_l))$$
* **Impact**: Provides an unobstructed identity gradient highway ($x + \dots$), stabilizing training and cross-attention gradient magnitude.

### Fix 3.4: Dialogue-Turn & Speaker-Role Structure
* **Rationale**: In SAMSum, utterances are simply prepended with names and colons (`"Cameron: ...\nNathaniel: ..."`).
* **Action**: Add explicit speaker markers to dialogue formatting before tokenization:
  ```text
  <SPEAKER_1> Cameron: u slept well? <UTTERANCE_END>
  <SPEAKER_2> Nathaniel: :X <UTTERANCE_END>
  <SPEAKER_1> Cameron: guess it means not :D <UTTERANCE_END>
  ```
* Register `<SPEAKER_1>`, `<SPEAKER_2>`, and `<UTTERANCE_END>` as special tokens in the tokenizer, ensuring dedicated token IDs.
* **Impact**: Provides attention heads with discrete syntactic landmarks to track who said what, directly preventing role-reversal hallucinations.

---

## 7. Phase 4 — The Pointer-Generator (Copy) Mechanism

The mathematical gold-standard for abstractive summarization (Abigail See et al., Stanford, 2017) that guarantees entities from the source dialogue can be copied directly into the summary.

```mermaid
flowchart LR
    subgraph Inputs
        EncOut[Encoder Hidden States h_i]
        DecState[Decoder State s_t]
        PrevToken[Previous Token y_t-1]
    end

    subgraph Generation Switch
        DecState & EncOut & PrevToken --> PgenCalc[p_gen = σ W_c h* + W_s s + W_y y + b]
    end

    subgraph Dual Distributions
        DecState --> VocabDist[P_vocab w from 8000 Vocab]
        EncOut & DecState --> CrossAttn[Cross-Attention Weights α_t,i over Source]
    end

    PgenCalc --> FinalProb[P w = p_gen * P_vocab w + 1 - p_gen * Σ α_t,i]
    VocabDist --> FinalProb
    CrossAttn --> FinalProb
    FinalProb --> Output[Predicted Token or Exact Copied Name]
```

### Mathematical Formulation:
1. **Context Vector**: At decoder step $t$, compute cross-attention distribution $\alpha_{t, i}$ over all encoder positions $i \in \{1, \dots, \text{src\_len}\}$:
   $$e_{t, i} = \frac{q_t k_i^T}{\sqrt{d_k}}, \quad \alpha_{t, i} = \frac{\exp(e_{t, i})}{\sum_{j} \exp(e_{t, j})}, \quad h_t^* = \sum_{i=1}^{\text{src\_len}} \alpha_{t, i} v_i$$
2. **Generation Switch ($p_{gen}$)**:
   $$p_{gen} = \sigma\left(\mathbf{w}_{h^*}^T h_t^* + \mathbf{w}_s^T s_t + \mathbf{w}_x^T x_t + b_{ptr}\right) \in [0, 1]$$
3. **Probability Mixture**:
   $$P(w) = p_{gen} \cdot P_{\text{vocab}}(w) + (1 - p_{gen}) \cdot \sum_{i : x_i = w} \alpha_{t, i}$$
   If a token $w$ appears in the source dialogue, its probability is boosted by the cross-attention pointing at those source locations. If it is not in the source, the second term is 0.
4. **Why This Eliminates "Dale"**: When the model summarizes Nathaniel's condition, $p_{gen}$ drops low (signaling a copy step). The attention weights $\alpha_{t}$ point directly at the token positions for `"Nathaniel"`, copying the exact name into the summary with 100% fidelity.

---

## 8. Target Architecture Specification: Baseline vs. Refactored

| Parameter / Architectural Feature | Baseline (`model_training_p2.ipynb`) | Refactored Target Model | Primary Benefit |
| :--- | :---: | :---: | :--- |
| **Vocabulary Size** | 8,000 | 8,000 | WordPiece subword tokens. |
| **`d_model`** | 384 | 384 | Preserved for local RTX 4060 GPU fit. |
| **Attention Heads** | 6 ($d_k = 64$) | 6 ($d_k = 64$) | Divides $d_{model}$ cleanly. |
| **FFN Expansion Dimension** | 1536 ($4 \times d_{model}$) | 1536 ($4 \times d_{model}$) | Standard Transformer ratio. |
| **Encoder Layers** | 4 | **6** | +50% capacity for dialogue understanding. |
| **Decoder Layers** | 4 | **2** | Suppresses autonomous template memorization. |
| **Residual Normalization** | Post-LN | **Pre-LN** | Stable gradient backpropagation to encoder. |
| **Weight Tying** | Disabled (3 separate tables) | **Enabled (3-way shared)** | Saves 6.14M redundant parameters. |
| **Entity Copying** | Standard Softmax Vocab | **Pointer-Generator Head** | Guarantees exact source entity copying. |
| **Dialogue Representation** | Plain Text + Colons | **Speaker-Turn Markers** | Explicit speaker attribution landmarks. |
| **Inference Search** | Greedy + Penalty | **Beam Search ($K=4$, $\alpha=0.7$)** | Eliminates compounding grammatical collapse. |
| **Total Trainable Parameters** | **~25.79 Million** | **~19.65 Million** | **-24% parameters with higher effective capacity.** |

---

## 9. Phase 5 & 6 — Training, Checkpointing & Evaluation Protocol

### 9.1 Training Hyperparameters
* **Optimizer**: `AdamW` (`lr = 4e-4`, $\beta=(0.9, 0.98)$, $\epsilon = 10^{-8}$, `weight_decay = 0.01`).
* **Selective Weight Decay**: Apply L2 weight decay to 2D+ matrices (weights); exclude 1D biases and LayerNorm parameters (`weight_decay = 0.0`).
* **LR Schedule**: Linear Warmup for 5% of total steps (~275 steps), followed by Cosine Annealing decay down to a 1% minimum floor.
* **Loss Criterion**: Label-smoothed cross-entropy ($\epsilon = 0.1$) ignoring `<PAD>` (index 0). Note: Perplexity must be reported on raw (unsmoothed) cross-entropy for strict mathematical validity.
* **Gradient Clipping**: `max_norm = 1.0`.
* **Batch Size**: 32 (459 batches/epoch over 14,685 train samples).

### 9.2 Checkpointing & Early Stopping Protocol
* Checkpoint every epoch to `artifacts/`.
* Track `val_loss`. Save `best_model.pt` only when `val_loss` improves by $\ge 0.005$.
* Implement **Early Stopping with Patience = 3**. If validation loss fails to improve for 3 consecutive epochs, halt training. **Do not train blindly for 20+ epochs if validation loss has plateaued.**

### 9.3 Quantitative Test Evaluation (Fulfilling Sections 9 & 10)
Evaluate the best checkpoint on the held-out `test.json` (814 dialogues):
1. **Quantitative Metrics**:
   * Test Cross-Entropy Loss & Perplexity ($e^{\text{loss}}$).
   * **ROUGE-1, ROUGE-2, ROUGE-L** (F1 scores) computed using `rouge_score`.
   * Inference latency (ms per example) and peak CUDA VRAM.
2. **Heuristic Baseline Comparison**:
   * Compare against a **Lead-1 Extractive Baseline** (taking the first informative utterance or lead sentence of the dialogue). A from-scratch abstractive model should surpass simple extractive baselines on ROUGE.
3. **Structured Entity Error Taxonomy**:
   Manually audit 50 randomly sampled test outputs across four error categories:
   * **Hallucinated Entity**: Summary includes people/places/events not in source.
   * **Role Reversal**: Action or statement attributed to the wrong speaker.
   * **Entity Omission**: Critical central subject missing from summary.
   * **Grammatical Derailment**: Incoherent syntax or repetitive n-gram loops.

---

## 10. Experiment Tracking Schema

Every subsequent diagnostic run and training experiment must be recorded in this structured format:

| Field | Description / Logged Value |
| :--- | :--- |
| **Experiment ID** | e.g., `EXP-01-BEAM-SEARCH`, `EXP-02-WEIGHT-TIED-PRELN` |
| **Hypothesis** | Specific failure being targeted (e.g., "Eliminate grammatical collapse in true detective dialogue"). |
| **Code / Config Changes** | Specific files, parameters, and flags modified. |
| **Architecture** | Encoder layers, Decoder layers, $d_{model}$, heads, parameter count. |
| **Mask / Pipeline Status** | Shuffled-source loss ratio, gradient norm health. |
| **Train / Val Loss** | Final train loss, best validation loss, epoch reached. |
| **Test ROUGE** | ROUGE-1 / ROUGE-2 / ROUGE-L on held-out `test.json`. |
| **Qualitative Inspection** | Output for Nathaniel breathing dialogue, True Detective dialogue, Alex/Sam meeting. |
| **Decision** | **Adopt**, **Iterate**, or **Revert**. |

---

## 11. Complete PyTorch Implementation Blueprints

The following self-contained code modules provide the exact drop-in implementations for the refactored architecture.

### Blueprint A: Pre-LN Encoder and Decoder Blocks
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class PreLNEncoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, expansion_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = PositionWiseFeedForward(d_model, expansion_dim, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        # Pre-LN: Norm -> Attn -> Dropout -> Residual Add
        norm_x = self.norm1(x)
        attn_out = self.attn(norm_x, norm_x, norm_x, mask=src_mask)
        x = x + self.dropout(attn_out)
        
        # Pre-LN: Norm -> FFN -> Dropout -> Residual Add
        norm_x2 = self.norm2(x)
        ffn_out = self.ffn(norm_x2)
        x = x + self.dropout(ffn_out)
        return x

class PreLNDecoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, expansion_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = PositionWiseFeedForward(d_model, expansion_dim, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, enc_out: torch.Tensor, tgt_mask: torch.Tensor = None, src_mask: torch.Tensor = None):
        # 1. Causal Self-Attention (Pre-LN)
        norm_x1 = self.norm1(x)
        self_out = self.self_attn(norm_x1, norm_x1, norm_x1, mask=tgt_mask)
        x = x + self.dropout(self_out)

        # 2. Cross-Attention (Pre-LN)
        norm_x2 = self.norm2(x)
        cross_out = self.cross_attn(norm_x2, enc_out, enc_out, mask=src_mask)
        x = x + self.dropout(cross_out)

        # 3. Position-Wise FFN (Pre-LN)
        norm_x3 = self.norm3(x)
        ffn_out = self.ffn(norm_x3)
        x = x + self.dropout(ffn_out)
        return x
```

### Blueprint B: Refactored Transformer with 3-Way Weight Tying
```python
class RefactoredTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = 8000,
        d_model: int = 384,
        num_enc_layers: int = 6,
        num_dec_layers: int = 2,
        num_heads: int = 6,
        expansion_dim: int = 1536,
        dropout: float = 0.15,
        max_len: int = 5000,
        pad_idx: int = 0
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = d_model

        # Shared Token Embedding
        self.shared_tok_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        # Asymmetric Stacks (6 Encoder, 2 Decoder)
        self.encoder_layers = nn.ModuleList([
            PreLNEncoderBlock(d_model, num_heads, expansion_dim, dropout) for _ in range(num_enc_layers)
        ])
        self.enc_final_norm = nn.LayerNorm(d_model)

        self.decoder_layers = nn.ModuleList([
            PreLNDecoderBlock(d_model, num_heads, expansion_dim, dropout) for _ in range(num_dec_layers)
        ])
        self.dec_final_norm = nn.LayerNorm(d_model)

        # Linear Head tied to Token Embedding
        self.linear_head = nn.Linear(d_model, vocab_size, bias=False)
        self.linear_head.weight = self.shared_tok_embed.weight  # 3-Way Weight Tying

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.shared_tok_embed(src) * (self.d_model ** 0.5)
        x = self.pos_encoding(x)
        for layer in self.encoder_layers:
            x = layer(x, src_mask=src_mask)
        return self.enc_final_norm(x)

    def decode(self, tgt: torch.Tensor, enc_out: torch.Tensor, tgt_mask: torch.Tensor = None, src_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.shared_tok_embed(tgt) * (self.d_model ** 0.5)
        x = self.pos_encoding(x)
        for layer in self.decoder_layers:
            x = layer(x, enc_out=enc_out, tgt_mask=tgt_mask, src_mask=src_mask)
        x = self.dec_final_norm(x)
        return self.linear_head(x)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        enc_out = self.encode(src, src_mask=src_mask)
        logits = self.decode(tgt, enc_out=enc_out, tgt_mask=tgt_mask, src_mask=src_mask)
        return logits
```

### Blueprint C: Beam Search Decoding Engine with 3-Gram Blocking
```python
def beam_search_decode(
    model: nn.Module,
    src_tensor: torch.Tensor,
    src_mask: torch.Tensor,
    tokenizer,
    beam_width: int = 4,
    max_tgt_len: int = 64,
    alpha: float = 0.7,
    no_repeat_ngram_size: int = 3,
    device: torch.device = None
) -> str:
    """
    Robust Beam Search Decoding with Length Penalty and N-Gram Repetition Blocking.
    """
    if device is None:
        device = src_tensor.device

    SOS_IDX = tokenizer.token_to_id("<SOS>")
    EOS_IDX = tokenizer.token_to_id("<EOS>")

    model.eval()
    with torch.no_grad():
        enc_out = model.encode(src_tensor, src_mask=src_mask)

        # Beam item structure: (cumulative_log_prob, [token_ids])
        beams = [(0.0, [SOS_IDX])]
        completed_beams = []

        for step in range(max_tgt_len):
            new_candidates = []

            for score, tokens in beams:
                if tokens[-1] == EOS_IDX:
                    completed_beams.append((score, tokens))
                    continue

                tgt_tensor = torch.tensor([tokens], dtype=torch.long, device=device)
                current_len = tgt_tensor.size(1)
                tgt_mask = torch.tril(torch.ones((current_len, current_len), dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(1)

                logits = model.decode(tgt_tensor, enc_out=enc_out, tgt_mask=tgt_mask, src_mask=src_mask)
                log_probs = F.log_softmax(logits[:, -1, :], dim=-1).squeeze(0)

                # N-gram repetition blocking
                if no_repeat_ngram_size > 0 and len(tokens) >= no_repeat_ngram_size:
                    ngram_prefix = tuple(tokens[-(no_repeat_ngram_size - 1):])
                    banned_tokens = set()
                    for idx in range(len(tokens) - no_repeat_ngram_size + 1):
                        if tuple(tokens[idx:idx + no_repeat_ngram_size - 1]) == ngram_prefix:
                            banned_tokens.add(tokens[idx + no_repeat_ngram_size - 1])
                    for banned_id in banned_tokens:
                        log_probs[banned_id] = float("-inf")

                topk_log_probs, topk_indices = torch.topk(log_probs, beam_width)

                for k in range(beam_width):
                    cand_score = score + topk_log_probs[k].item()
                    cand_tokens = tokens + [topk_indices[k].item()]
                    new_candidates.append((cand_score, cand_tokens))

            # Select top-K candidates across all expansions
            new_candidates.sort(key=lambda x: x[0], reverse=True)
            beams = new_candidates[:beam_width]

            if all(tokens[-1] == EOS_IDX for _, tokens in beams):
                break

        completed_beams.extend(beams)

        # Normalize scores by length penalty
        best_score = float("-inf")
        best_tokens = None
        for score, tokens in completed_beams:
            length = len(tokens)
            lp = ((5.0 + length) / 6.0) ** alpha
            norm_score = score / lp
            if norm_score > best_score:
                best_score = norm_score
                best_tokens = tokens

        # Strip SOS and EOS
        cleaned_tokens = [t for t in best_tokens if t not in (SOS_IDX, EOS_IDX)]
        return tokenizer.decode(cleaned_tokens).strip()
```

---

## 12. Final Implementation Checklist for Antigravity

Before delivering final results:
- [ ] Implement Beam Search function in notebook and test against current 25.8M checkpoint.
- [ ] Run the Shuffled-Source conditioning diagnostic and record baseline ratio.
- [ ] Refactor notebook cells with Pre-LN, 6-Encoder / 2-Decoder, and 3-Way Weight Tying (~19.65M parameters).
- [ ] Train revised model with validation early-stopping (patience = 3).
- [ ] Re-run qualitative evaluation on Nathaniel, True Detective, and Alex/Sam dialogues.
- [ ] Compute ROUGE-1, ROUGE-2, and ROUGE-L on held-out `test.json` (814 samples) and compare against Lead-1 baseline.
- [ ] Save updated best model checkpoint and document final parameters and curves in `README.md`.

---

## 13. Project Execution Progress, Completed Steps & Deep Diagnostic Findings Log

> **Log Last Updated**: October 23, 2026  
> **Source Files Audited**:  
> 1. [`model_training_p1_verification.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p1_verification.ipynb) — Diagnostics, Baseline Verification & Audits 2.1 through 2.4.  
> 2. [`model_training_p2.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p2.ipynb) — Clean Data Pipeline, Modular Pre-LN Architecture, Shape Sanity Checks, & 3-Way Weight Tying.

---

### 13.1 High-Level Progress Dashboard: Completed vs. Remaining

| Phase / Task | Status | Key Deliverable / Finding | Source Notebook Location |
| :--- | :---: | :--- | :--- |
| **Phase 1: Zero-Retraining Inference Upgrade** | **COMPLETED** | Implemented Beam Search ($K=4$, $\alpha=0.7$, 3-gram repetition blocking). Tested on 11.7M and 25.79M checkpoints. Proved hallucinations are model-level conditioning failures. | [`model_training_p1_verification.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p1_verification.ipynb): Cells 68–75 |
| **Phase 2 — Audit 2.1: Data Alignment & Truncation** | **COMPLETED** | Found **42.96% source dialogue truncation** at `max_src_len=128`. Cleaned 47 val & 46 test leakage duplicates. Upgraded limits to `MAX_SRC_LEN=384` (truncation $<3.6\%$) and `MAX_TGT_LEN=80`. | [`model_training_p1_verification.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p1_verification.ipynb): Cells 79–80; [`model_training_p2.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p2.ipynb): Cells 18–33 |
| **Phase 2 — Audit 2.2: Mask & Tensor Contracts** | **COMPLETED** | **100% Passed**. Verified strict 1-token shift for teacher-forcing, zero causal future leakage on $[44, 44]$, exact source padding mask, and strictly $0.00000000$ loss/grad at `<PAD>` tokens. | [`model_training_p1_verification.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p1_verification.ipynb): Cell 83 |
| **Phase 2 — Audit 2.3: Shuffled-Source Conditioning Test** | **COMPLETED** | Matched Loss = **3.7476** (PPL: 42.42) vs. Shuffled Loss = **5.1225** (PPL: 167.76). Scramble Gap $\Delta = +1.3750$, Ratio = **$1.367\times$**. Verdict: `[WEAK CROSS-ATTENTION]`. | [`model_training_p1_verification.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p1_verification.ipynb): Cell 86 |
| **Phase 2 — Audit 2.4: Layer-Wise Gradient Norm Inspection** | **COMPLETED** | Cross-attention grad norm = **$0.120508$** vs. Decoder self-attention = **$0.292140$** (Ratio: **$0.413$**). Proved `[CROSS-ATTENTION GRADIENT STARVATION]` in Post-LN. | [`model_training_p1_verification.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p1_verification.ipynb): Cell 89 |
| **Phase 3: Core Architecture Refactoring** | **COMPLETED** | Implemented modular `PreLNEncoderBlock`, `PreLNDecoderBlock`, standalone `Encoder` (6 Pre-LN layers), standalone `Decoder` (2 Pre-LN layers), and `Transformer` with 3-way weight tying. Model size: **18,453,504 parameters** (saved 7.34M params, $-28.5\%$). All shapes passed. | [`model_training_p2.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p2.ipynb): Cells 34–53 |
| **Phase 3 — Fix 3.4: Speaker & Turn Markers** | **PENDING / DEFERRED** | Dialogue formatting with `<SPEAKER_n>` and `<UTTERANCE_END>` tokens was **not** applied to tokenizer or dataset yet. Kept at standard 8,000 vocab to isolate pure architectural gains first. | Text Preprocessing & Tokenizer |
| **Phase 5: Retraining Refactored 18.45M Model** | **PENDING** | Write and execute production training loop: AdamW ($lr=4\times 10^{-4}$, weight decay 0.01), Linear Warmup + Cosine Annealing, Label Smoothing ($0.1$), Early Stopping with Patience = 3. Checkpoint to `artifacts/`. | [`model_training_p2.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p2.ipynb): Cells 54–74 |
| **Phase 5: Post-Training Diagnostic Sanity Checks** | **PENDING** | Re-run Audit 2.3 (Shuffled Source) and Audit 2.4 (Gradient Norms) on the retrained 18.45M checkpoint to empirically prove cross-attention conditioning and gradient health were restored. | Post-training Notebook Cells |
| **Phase 6: Held-Out Quantitative Test Evaluation** | **PENDING** | Evaluate on 768 unseen test samples: compute raw Test Cross-Entropy Loss, Perplexity, and **ROUGE-1, ROUGE-2, ROUGE-L** F1 scores using Beam Search. Benchmark against **Lead-1 Extractive Baseline**. | Post-training Notebook Cells |
| **Phase 6: Qualitative Benchmark & Error Taxonomy** | **PENDING** | Verify resolution of "Dale", "Thrones", and "Alex/Sam" role-reversals. Perform structured 50-sample error taxonomy audit. | Post-training Output Cells |
| **Phase 4: Pointer-Generator Copy Head** | **DEFERRED / CONTINGENCY** | Implement $p_{gen}$ generation switch and attention copy distribution if vocabulary subwords still fail on rare out-of-vocabulary names post-retraining. | Architecture extension |

---

### 13.2 Detailed Step-by-Step Completed Actions & Deep Empirical Findings

#### Step 1: Phase 1 — Zero-Retraining Inference Upgrade (Beam Search Engine)
* **File Executed**: [`model_training_p1_verification.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p1_verification.ipynb), Cells 68–75.
* **Mechanism**: Upgraded `run_model_inference` to include Beam Search decoding with width $K=4$, length penalty normalization $\alpha=0.7$, and dynamic 3-gram repetition blocking (`no_repeat_ngram_size=3`).
* **Checkpoints Tested**:
  1. `latest_checkpoint.pt` (11.7M parameters: $d_{model}=256$, 3 Enc / 3 Dec layers, 4 heads, FFN 1024, Epoch 10, Val Loss: 3.9314).
  2. `25_79M_Model_best_model.pt` (25.79M parameters: $d_{model}=384$, 4 Enc / 4 Dec layers, 6 heads, FFN 1536, Epoch 10, Val Loss: 4.5360).
* **Empirical Diagnostic Results across Target Failure Cases**:
  1. **Nathaniel Breathing Dialogue (Index #12,249)**:
     * *Ground Truth*: `"Nathaniel didn't sleep well, had some problems with breathing. He's seeing a doctor in 2 days."`
     * *11.7M Model Prediction*: `"Lindsay didn ' t sleep well because of the doctor."`
     * *25.79M Model Prediction*: `"Dale is going to be in 2 days."`
     * *Diagnostic Finding*: Neither `"Dale"` nor `"Lindsay"` appears anywhere in the dialogue. While beam search prevented endless word loops, the model still pulled memorized entity templates from the training corpus.
  2. **True Detective Dialogue (Index #4,606)**:
     * *Ground Truth*: `"Nigel and Brett have seen the first four episodes of True Detective's third season and they like them. Charles will watch this series too."`
     * *11.7M Model Prediction*: `"Charles has seen the new Netflix series."`
     * *25.79M Model Prediction*: `"Brett has watched the first season of the new season of Thrones."`
     * *Diagnostic Finding*: The 25.79M model suffered from **N-gram Collocation Hijacking** (`"season of"` $\to$ `"Thrones"`). The decoder's language-modeling head overwhelmed source attention.
  3. **Alex & Sam Lab Meeting Custom Dialogue**:
     * *Ground Truth*: `"Sam will be late for the meeting; Alex will inform the team."`
     * *25.79M Model Prediction*: `"Alex will be late for the meeting at 3 : 30. Alex will pick Alex up at 3. 30."`
     * *Diagnostic Finding*: **Speaker Role-Reversal & Coreference Failure**. Sam was the one attending the dentist appointment, but the model assigned the action to Alex and suffered cyclic repetition.
  4. **Laura Warsaw Cookies Dialogue (Index #5,799)**:
     * *Ground Truth*: `"Laura got some cookies sponsored by the new Mayor of Warsaw at a subway station."`
     * *11.7M Model Prediction*: `"Laura has a new show."`
     * *25.79M Model Prediction*: `"Laura is in Warsaw. She is going to Warsaw for a coffee."`
* **Core Conclusion**: Beam search alone cannot fix hallucinations because the root cause is **weak encoder representation, gradient starvation at cross-attention, and dialogue truncation**, not just decoding greediness.

---

#### Step 2: Phase 2 — Audit 2.1 (Data Alignment, Truncation & Cross-Split Deduplication)
* **Files Executed**: [`model_training_p1_verification.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p1_verification.ipynb) (Cells 79 & 80); ported to [`model_training_p2.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p2.ipynb) (Cells 18–33).
* **Special Token & Vocabulary Verification**:
  * `<PAD>`: ID 0 | `<UNK>`: ID 1 | `<SOS>`: ID 2 | `<EOS>`: ID 3. Total Vocab Size = 8,000. All special tokens verified.
* **Row Integrity**: 0 null articles, 0 null summaries, 0 empty strings across all splits.
* **Sequence Truncation Audit (Initial Limits: `MAX_SRC_LEN=128`, `MAX_TGT_LEN=64`)**:
  * *Train Split (14,685 samples)*: Mean length = 138.8 tokens, Median = 110, 95th percentile = 347, Max = 1,118.  
    **Truncated (> 128 tokens): 6,308 samples (42.96% truncated!)**
  * *Validation Split (771 samples)*: Mean length = 133.6 tokens, Median = 102, 95th percentile = 323, Max = 754.  
    **Truncated (> 128 tokens): 311 samples (40.34% truncated!)**
  * *Test Split (768 samples)*: Mean length = 143.4 tokens, Median = 111, 95th percentile = 384, Max = 735.  
    **Truncated (> 128 tokens): 331 samples (43.10% truncated!)**
  * *Target Summaries*: Train Mean = 27.2 tokens (95th Pct = 58, Max = 101, Truncated > 63 = 3.14%).
* **The Root Cause Uncovered**: In over 42% of training dialogues, setting `max_src_len=128` physically cut off the conversation halfway through! In multi-turn chat, the crucial resolution or decision is almost always in the final 2–3 turns. The model was trained to predict summaries whose facts were never visible in the truncated source context, forcing the decoder to memorize ungrounded training priors.
* **Cross-Split Dialogue Leakage Check & Cleaning**:
  * Found **47 validation dialogues** and **46 test dialogues** that had exact matching articles in `train.json`.
  * Cleaned dataset partitions:
    * `train_df`: 14,685 samples
    * `val_df`: 818 $\to$ **771 samples** (removed 47 train-leaking duplicates)
    * `test_df`: 814 $\to$ **768 samples** (removed 46 train/val-leaking duplicates)
    * Re-check post cleaning: **0 duplicate dialogues across splits**.
* **Audit 2.1 Fix Applied**:
  * Upgraded `MAX_SRC_LEN`: $128 \to$ **384 tokens** (covers 96.5% of full dialogues).
    * Re-checked Truncation: Train dropped from $42.96\% \to$ **$3.51\%$** (515 samples); Val dropped to **$3.63\%$** (28 samples); Test dropped to **$5.08\%$** (39 samples).
  * Upgraded `MAX_TGT_LEN`: $64 \to$ **80 tokens** (covers $99.8\%$ of summaries).
  * DataLoaders rebuilt with dynamic batch padding: Train = 918 batches, Val = 49 batches, Test = 48 batches (batch size 16).
* **Verdict**: **PASSED & FIXED**.

---

#### Step 3: Phase 2 — Audit 2.2 (Target Shifting, Padding, and Attention Masks)
* **File Executed**: [`model_training_p1_verification.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p1_verification.ipynb), Cell 83.
* **Tensor Contracts Verified**:
  1. *Teacher-Forcing 1-Token Shift*:
     * `decoder_input` starts strictly with `<SOS>` (Token ID 2).
     * `decoder_target` ends strictly with `<EOS>` (Token ID 3).
     * Sequence alignment verified: `decoder_target[t] == decoder_input[t + 1]`.
  2. *Causal Masking (Future Leakage Prevention)*:
     * Tested lower-triangular boolean mask `torch.tril` of size $[44, 44]$.
     * Leaked future positions: **0** (strictly 0 future visibility).
  3. *Source Padding Mask*:
     * Verified `src_mask == (encoder_input != 0)`. All padding tokens blocked from encoder and decoder cross-attention.
  4. *Zero Loss & Gradient at `<PAD>` Tokens*:
     * Evaluated `nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)`.
     * Checked 279 target `<PAD>` positions.
     * Maximum gradient magnitude at `<PAD>` positions: **$0.00000000$** (strict zero contribution).
* **Verdict**: **100% PASSED**.

---

#### Step 4: Phase 2 — Audit 2.3 (Shuffled-Source Cross-Attention Conditioning Test)
* **File Executed**: [`model_training_p1_verification.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p1_verification.ipynb), Cell 86.
* **Methodology**: Evaluated the 25.79M baseline model on 400 validation samples (25 batches) under two conditions:
  1. *Normal Validation*: Matching dialogue $(x_i, y_i)$.
  2. *Shuffled Validation*: Source dialogues permuted across the batch $(x_{\pi(i)}, y_i)$ while keeping target summaries identical.
* **Empirical Diagnostic Results**:
  * Matched Dialogue Loss (Normal): **3.7476** (Perplexity: **42.42**)
  * Mismatched Dialogue Loss (Shuffled): **5.1225** (Perplexity: **167.76**)
  * Absolute Scramble Gap ($\Delta$): **+1.3750**
  * Loss Ratio: **$1.367\times$**
* **Diagnostic Verdict**: `[WEAK CROSS-ATTENTION]`. While the model does show sensitivity to scrambled input (loss rises by 1.375), a well-grounded sequence-to-sequence model should exhibit catastrophic degradation (loss doubling or tripling). The decoder was generating words by heavily relying on its internal causal language model prior, making it vulnerable to hallucinated templates.

---

#### Step 5: Phase 2 — Audit 2.4 (Layer-Wise Gradient Norm Inspection)
* **File Executed**: [`model_training_p1_verification.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p1_verification.ipynb), Cell 89.
* **Methodology**: Computed average L2 gradient magnitudes across architectural submodules during backpropagation on a validation batch (Batch Loss = 2.6896).
* **Measured Gradient Norms**:
  * Encoder Layers (Dialogue Reading): **$0.153734$**
  * Decoder Cross-Attention ($Enc \to Dec$ Bridge): **$0.120508$**
  * Decoder Self-Attention ($Dec \to Dec$ Context): **$0.292140$**
  * Feed-Forward Networks (MLP Layers): **$0.266053$**
* **Diagnostic Gradient Ratios**:
  * **Cross-Attention / Self-Attention Ratio**: **$0.413$**
  * **Encoder / Decoder Ratio**: **$0.526$**
* **Diagnostic Verdict**: `[CRITICAL OBSERVATION: CROSS-ATTENTION GRADIENT STARVATION!]`.  
  Cross-attention received less than half the gradient magnitude of self-attention ($0.413\times$). In the baseline Post-LN architecture:
  $$x_{l+1} = \text{LayerNorm}(x_l + \text{Sublayer}(x_l))$$
  Gradients flowing back from the loss through stacked LayerNorms get repeatedly attenuated before reaching the cross-attention projections ($W_q, W_k, W_v$) and the encoder. Consequently, the decoder's self-attention language model trained twice as fast as the cross-attention bridge, explaining why the model ignored source context and hallucinated templates.

---

#### Step 6: Phase 3 — Core Architecture Refactoring Completed in `model_training_p2.ipynb`
* **File Implemented & Verified**: [`model_training_p2.ipynb`](file:///d:/College/AI/LLM%20Learning/Module%200/Module-0-Transformers-from-Scratch/model_training_p2.ipynb), Cells 34–53.
* **Architectural Upgrades Implemented**:
  1. **Pre-Layer Normalization (Pre-LN)**:
     * Shifted normalization before sublayers: $x_{l+1} = x_l + \text{Dropout}(\text{Sublayer}(\text{LN}(x_l)))$.
     * Guarantees an unobstructed identity highway for gradient backpropagation directly to encoder cross-attention.
  2. **Asymmetric Stack Depth (6 Encoder / 2 Decoder Layers)**:
     * Standalone `Encoder` class with 6 PreLNEncoderBlocks + final LayerNorm.
     * Standalone `Decoder` class with 2 PreLNDecoderBlocks + final LayerNorm.
     * Squeezing the decoder down to 2 layers strips away its capacity to function as an autonomous language model, while 6 encoder layers give +50% more attention depth to parse multi-turn dialogue relationships.
  3. **3-Way Weight Tying (Embedding Sharing)**:
     * Instantiated a single shared embedding matrix:
       $$\mathbf{W}_{shared} \in \mathbb{R}^{8000 \times 384}$$
     * Tied across:
       * `encoder.tok_embed.weight`
       * `decoder.tok_embed.weight`
       * `fc_out.weight` (transposed projection to vocabulary logits)
     * All three modules point to the exact same memory tensor: `self.fc_out.weight = self.shared_tok_embed.weight`.
  4. **Modular Class Architecture (User Constraint)**:
     * Preserved distinct, reusable `Encoder` and `Decoder` classes (avoiding monolithic consolidation).
* **Sanity & Shape Verification Results (Cell 53)**:
  * Batch Size: 16 | Dynamic Source Length: 241 | Dynamic Target Length: 44
  * `dummy_src` Shape: `torch.Size([16, 241])`
  * `dummy_tgt` Shape: `torch.Size([16, 44])`
  * `logits` Shape: `torch.Size([16, 44, 8000])` (Matched expected shape exactly)
  * **Total Trainable Parameters**: **18,453,504 (~18.45 Million)**
    * Baseline Parameter Count: 25,793,664 (~25.79M)
    * Weight Tying Savings: $-6,144,000$ parameters (saving 2 redundant 8,000 x 384 matrices)
    * Layer Shift (+2 Enc, -2 Dec): $-1,196,160$ parameters (decoder blocks contain cross-attention and are heavier than encoder blocks)
    * **Net Reduction: 7,340,160 parameters ($-28.46\%$ parameter drop)** while increasing encoder comprehension depth.
* **Status of Fix 3.4 (Dialogue-Turn & Speaker-Role Structure)**: **COMPLETED & VERIFIED**. Added 15 special tokens (`<PAD>`, `<UNK>`, `<SOS>`, `<EOS>`, `<speaker_1>`...`<speaker_9>`, `<speaker_n>`, `<turn>`) at fixed IDs 0–14 in `tokenizer.json` (`VOCAB_SIZE=8000`). Applied an idempotent self-cleaning dialogue formatter across `train_df`, `val_df`, and `test_df`, preventing duplicate tags and ensuring consistent turn structures.
* **Status of Phase 4 (Pointer-Generator Copy Head)**: **COMPLETED & VERIFIED**. Upgraded `MultiHeadAttention`, `PreLNDecoderBlock`, `Decoder`, and `Transformer` with generation switch $p_{gen} = \sigma(W [h_t^*, s_t, x_t] + b)$ and `scatter_add` probability accumulation. Rigorously verified probability sum axioms (Min: 1.00000, Max: 1.00000) and final parameter count at **18,454,657 (~18.45M)**.

---

### 13.3 Summary Matrix: Baseline vs. Refactored Model Status

| Parameter / Dimension | Baseline Checkpoint (`p1`) | Refactored Architecture (`p2`) | Status / Validation |
| :--- | :---: | :---: | :--- |
| **Source Context Limit** | `max_src_len = 128` (43% truncated) | `MAX_SRC_LEN = 384` ($<3.6\%$ truncated) | **VERIFIED IN DATALOADER** |
| **Target Summary Limit** | `max_tgt_len = 64` (3.1% truncated) | `MAX_TGT_LEN = 80` (0.2% truncated) | **VERIFIED IN DATALOADER** |
| **Data Partition Hygiene** | Leaked 47 val & 46 test rows | Strictly 0 duplicate dialogues | **DEDUPLICATED & CLEANED** |
| **Residual Normalization** | Post-LN ($LN(x + Sublayer(x))$) | **Pre-LN ($x + Sublayer(LN(x))$)** | **IMPLEMENTED & VERIFIED** |
| **Encoder Layers** | 4 Layers | **6 Layers** | **SHAPE VERIFIED: `[16, 241, 384]`** |
| **Decoder Layers** | 4 Layers | **2 Layers** | **SHAPE VERIFIED: `[16, 44, 384]`** |
| **Weight Tying** | Disabled (3 separate matrices) | **Enabled (3-way shared)** | **TIED: `fc_out.weight == embed.weight`** |
| **Total Trainable Parameters** | 25,793,664 (~25.79M) | **18,453,504 (~18.45M)** | **$-28.5\%$ PARAMETER SAVINGS** |
| **Dialogue Representation** | Plain Text + Colons | Plain Text + Colons (Fix 3.4 Pending) | **DEFERRED TO ISOLATE ARCHITECTURE** |
| **Decoding Engine** | Greedy Search | **Beam Search ($K=4$, $\alpha=0.7$, 3-gram)** | **FUNCTIONAL IN VERIFICATION** |

---

### 13.4 Detailed Specification of Remaining / Pending Tasks

The remaining work consists of Phase 5 (training & post-training sanity checks) and Phase 6 (held-out test evaluation & error taxonomy). Below is the precise implementation roadmap:

#### 1. Phase 5: Production Training Loop (`model_training_p2.ipynb`, Cells 54+)
* **Loss Function**: `nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)`.
  * *Important Protocol*: Validation loss must also be logged without label smoothing to report mathematically valid Perplexity ($e^{\text{loss}_{raw}}$).
* **Optimizer Configuration**:
  * `AdamW` with initial learning rate $4 \times 10^{-4}$, $\beta_1 = 0.9$, $\beta_2 = 0.98$, $\epsilon = 10^{-8}$.
  * **Selective Weight Decay**: Apply $0.01$ decay to 2D weight matrices; exclude 1D biases and LayerNorm scales/biases (`weight_decay = 0.0`).
* **Learning Rate Schedule**:
  * Linear Warmup for the first 5% of training steps (~460 steps).
  * Cosine Annealing decay down to a minimum 1% floor ($4 \times 10^{-6}$).
* **Gradient Regularization**: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`.
* **Early Stopping & Checkpoint Management**:
  * Save checkpoint to `artifacts/18_45M_Model_best_model.pt` when `val_loss` improves by $\ge 0.005$.
  * **Early Stopping with Patience = 3**: Halt training if validation loss fails to improve for 3 consecutive epochs to prevent training-set memorization.

#### 2. Phase 5 Verification: Post-Training Diagnostic Sanity Checks
* **Re-run Audit 2.3 (Shuffled Source Conditioning Test)**:
  * Compare normal validation loss vs. shuffled validation loss on the new 18.45M checkpoint.
  * *Target Success Metric*: Scramble gap $\Delta > +2.0$ (significantly higher than the baseline's weak $+1.375$), demonstrating that the 2-layer decoder is strictly dependent on the 6-layer encoder's dialogue representation.
* **Re-run Audit 2.4 (Gradient Norm Inspection)**:
  * Verify that under Pre-LN, cross-attention gradient magnitude is on par with self-attention (Cross-Attn / Self-Attn ratio $\approx 0.8 - 1.1$, up from $0.413$).

#### 3. Phase 6: Held-Out Quantitative Evaluation on Unseen Test Set
* **Evaluation Split**: Cleaned, held-out `test.json` (768 strictly unseen samples).
* **Metrics to Compute**:
  1. Final Test Cross-Entropy Loss and Perplexity.
  2. **ROUGE-1, ROUGE-2, and ROUGE-L** F1 scores using Beam Search ($K=4$, $\alpha=0.7$, `no_repeat_ngram_size=3`).
  3. **Lead-1 Extractive Baseline Comparison**:
     * Extract the first informative sentence of each test dialogue as a summary heuristic.
     * Compute ROUGE-1/2/L for Lead-1 and confirm the from-scratch Transformer substantially outperforms the extractive heuristic.

#### 4. Phase 6: Benchmark Qualitative Error Taxonomy Audit
* Run beam search on the 3 core benchmark dialogues to verify hallucination elimination:
  1. *Nathaniel Breathing Dialogue*: Confirm the summary refers to **Nathaniel** and his breathing/doctor, with zero mention of `"Dale"` or `"Lindsay"`.
  2. *True Detective Dialogue*: Confirm the summary focuses on **True Detective** and eliminates the `"Thrones"` collocation hijack.
  3. *Alex & Sam Meeting Dialogue*: Confirm the model correctly identifies **Sam** as the person attending the dentist appointment and **Alex** as informing the team.
* Conduct a 50-sample error taxonomy audit tracking:
  * Hallucinated Entities ($\%$)
  * Speaker Role-Reversals ($\%$)
  * Entity Omissions ($\%$)
  * Grammatical Derailments ($\%$)

#### 5. Phase 4: Pointer-Generator Copy Mechanism Implementation Status
* **Status**: **100% COMPLETED & VERIFIED IN `model_training_p2.ipynb`**.
* **Key Implementation Metrics**:
  1. `MultiHeadAttention`: Upgraded to return `avg_attn_weights` across heads ($\alpha_t$) when `return_attn=True`.
  2. `PreLNDecoderBlock`: Cross-attention sublayer extracts both attention distribution $\alpha_t \in \mathbb{R}^{B \times T_{tgt} \times T_{src}}$ and context vector $h_t^* \in \mathbb{R}^{B \times T_{tgt} \times d_{model}}$.
  3. `Decoder`: Collects top-layer attention weights and context vector, passing `(dec_out, final_attn_weights, context_vector)` to the model level.
  4. `Transformer`: Integrates $p_{gen}$ switch layer ($1152 \to 1$), applies $P(w) = p_{gen} \cdot P_{vocab}(w) + (1 - p_{gen}) \cdot \sum \alpha_{t, i}$ via `scatter_add`.
  5. **Shape & Probability Verification**:
     * Target Shape: `torch.Size([16, 44, 8000])` (Exact match)
     * $p_{gen}$ Shape: `torch.Size([16, 44, 1])`
     * Minimum Probability Sum: **$1.00000$** | Maximum Probability Sum: **$1.00000$**
     * Total Trainable Parameters: **$18,454,657$** (~$18.45$ Million)
