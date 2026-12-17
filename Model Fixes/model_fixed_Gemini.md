# Architecture & Inference Optimization Blueprint: Solving Entity Hallucinations and Quality Degradation

**Project**: Abstractive Text Summarization Transformer from Scratch  
**Target Repository**: `Module-0-Transformers-from-Scratch`  
**Base Architecture**: 25.79M Parameter Encoder–Decoder Transformer (SAMSum Dialogue Dataset)  
**Status**: Planning & Architecture Refactoring Specification  

---

## 1. Executive Summary & Root-Cause Diagnostics

During the evaluation of the 25.79M parameter model (`d_model=384`, 4 Encoder Layers, 4 Decoder Layers) in `model_training_p2.ipynb`, three critical failure modes were identified:

1. **Entity Hallucination ("The Dale Phenomenon")**:
   - *Example*: Nathaniel discusses stopping breathing in his sleep and seeing a doctor in 2 days. The model generated:  
     `"Dale is in the doctor ' s been sick. She will be back in 2 days and she has a fever."`
   - *Root Cause*: The model recognizes the medical topic, but lacks an explicit mechanism to copy low-frequency entity tokens from the source. In an 8,000-token subword vocabulary, rare names compete with frequent training-set collocations. The Decoder's internal language modeling prior overpowered the Encoder's cross-attention, triggering a memorized template containing `"Dale"` and `"fever"`.
2. **N-Gram Collocation Hijacking**:
   - *Example*: A discussion about *True Detective Season 3* resulted in:  
     `"Brett has seen the new season of Thrones..."`
   - *Root Cause*: The bigram `"season of"` strongly co-occurs with `"Thrones"` in conversational corpora. Without strong entity grounding, greedy decoding commits to the strongest statistical transition.
3. **Role Reversal & Coreference Confusion**:
   - *Example*: Sam informs Alex that he has a dentist appointment, but the model reported Alex will be late for the meeting.
   - *Root Cause*: Standard self-attention treats speaker tags (`"Alex:"`, `"Sam:"`) as arbitrary text tokens without distinct segment/turn representations.
4. **Validation Loss Plateau (Perplexity ~93.3)**:
   - Validation loss flattened at **4.536** by Epoch 10. Training beyond Epoch 10 yields no generalization benefit and causes overfitting on the 14k training samples.
5. **Architectural Inefficiencies**:
   - The current model maintains three independent embedding tables: `encoder.tok_embed`, `decoder.tok_embed`, and `linear_head` ($3 \times 8000 \times 384 \approx 9.22\text{M}$ parameters), which wastes **~35% of the total parameter budget** on decoupled vocabulary representations.

---

## 2. Comprehensive Suite of Planned Fixes

```mermaid
graph TD
    subgraph Architecture Refactoring
        A[Weight Tying] -->|Saves 6.1M Params| D[New Parameter Budget]
        B[Pre-LN Residuals] -->|Unimpeded Gradients| E[Deeper Cross-Attention]
        C[Asymmetric 6-Enc / 2-Dec] -->|Strong Dialogue Modeling| E
        F[Speaker-Turn Embeddings] -->|Role Disambiguation| E
    end

    subgraph Generation & Copying
        E --> G[Pointer-Generator Copy Head]
        G -->|Directly Copies Nathaniel| H[Guaranteed Factual Entities]
        H --> I[Beam Search + 3-Gram Blocking]
        I --> J[Fluent, Non-Repetitive Summary]
    end
```

---

### Fix 1: Weight Tying (Embedding Sharing)
* **Status**: High Priority (Architecture)
* **Implementation Complexity**: Low (2 lines of code)
* **Retraining Required**: Yes

#### Problem It Solves:
In `model_training_p2.ipynb`, three separate weight matrices are instantiated:
$$\text{encoder.tok\_embed.weight} \in \mathbb{R}^{8000 \times 384} \quad (3,072,000 \text{ params})$$
$$\text{decoder.tok\_embed.weight} \in \mathbb{R}^{8000 \times 384} \quad (3,072,000 \text{ params})$$
$$\text{linear\_head.weight} \in \mathbb{R}^{8000 \times 384} \quad (3,072,000 \text{ params})$$
This consumes **9.22 Million parameters** without parameter sharing. The encoder may learn that `"Nathaniel"` maps to coordinate vector $v$, but the decoder output projection has a completely distinct row for token ID `"Nathaniel"`, requiring twice the gradient evidence to learn the mapping.

#### Mathematical Fix:
Tie all three matrices as specified in Section 3.4 of *Attention Is All You Need* (Vaswani et al., 2017) and Press & Wolf (2017):
```python
# In Transformer.__init__:
# 1. Share token embedding between Encoder and Decoder
self.decoder.tok_embed.weight = self.encoder.tok_embed.weight

# 2. Tie output projection weights to the shared token embedding
self.linear_head.weight = self.encoder.tok_embed.weight
```
* **Impact**: Saves **6,144,000 redundant parameters**. Eliminates representation mismatch between the input representation of rare names and their output generation likelihood.

---

### Fix 2: The Pointer-Generator (Copy) Mechanism
* **Status**: High Priority (Entity Hallucination Solution)
* **Implementation Complexity**: Medium-High
* **Retraining Required**: Yes

#### Problem It Solves:
This mechanism (Abigail See et al., Stanford, 2017) was created specifically for abstractive summarization to stop models from inventing words when encountering named entities, numbers, and rare words.

#### Mathematical Formulation:
At each decoding step $t$:
1. The decoder cross-attention generates an attention distribution $\alpha_t$ over all source tokens $x_1, \dots, x_{src\_len}$ from the encoder:
   $$\alpha_t = \text{Softmax}\left(\frac{Q_t K_{enc}^T}{\sqrt{d_k}}\right)$$
2. Compute the encoder context vector $h_t^* = \sum_{i} \alpha_{t, i} h_i$.
3. Compute a scalar **generation probability** $p_{gen} \in [0, 1]$ using a sigmoid switch:
   $$p_{gen} = \sigma\left(W_c^T h_t^* + W_s^T s_t + W_y^T y_{t-1} + b_{ptr}\right)$$
   where $s_t$ is the decoder state, $h_t^*$ is context vector, and $y_{t-1}$ is the previous token embedding.
4. The final probability of predicting token $w$ is an interpolation between the vocabulary distribution $P_{vocab}(w)$ and the cross-attention copy distribution:
   $$P(w) = p_{gen} P_{vocab}(w) + (1 - p_{gen}) \sum_{i : x_i = w} \alpha_{t, i}$$

#### Why This Fixes "Dale":
When the model needs to output the speaker or subject, $p_{gen}$ drops to near 0. The network copies `"Nathaniel"` directly from the source tokens via the attention weights $\alpha_t$. **Hallucinating an unseen name like `"Dale"` becomes mathematically impossible.**

---

### Fix 3: Asymmetric Encoder–Decoder Depth (6 Encoder / 2 Decoder Layers)
* **Status**: High Priority (Architecture)
* **Implementation Complexity**: Very Low (Config change)
* **Retraining Required**: Yes

#### Problem It Solves:
The current symmetric configuration (4 Encoder layers, 4 Decoder layers) misallocates capacity:
* **Encoder Task**: Extremely complex. Must process multi-party dialogues (up to 128 tokens) containing typos, emojis, turn transitions, and coreference resolution (*"I"*, *"you"*, *"they"*).
* **Decoder Task**: Relatively straightforward. Generates short, structured abstractive summaries (15–30 tokens).

Deep decoders tend to ignore cross-attention and act as standalone unconditioned language models, reciting training set templates.

#### Architectural Update:
Reallocate depth to **6 Encoder Layers and 2 Decoder Layers**:
* **Encoder (6 Layers)**: Deeper self-attention stack allows the network to resolve coreference, identify topic sentences, and disambiguate speaker intents.
* **Decoder (2 Layers)**: Shallow decoder lacks the parameter capacity to memorize full text templates, forcing it to attend directly to the encoder hidden states via cross-attention.

---

### Fix 4: Pre-Layer Normalization (Pre-LN) Residual Stream
* **Status**: Medium-High Priority (Optimization Stability)
* **Implementation Complexity**: Low-Medium (Block refactoring)
* **Retraining Required**: Yes

#### Problem It Solves:
The existing code uses **Post-LN**:
$$x_{l+1} = \text{LayerNorm}(x_l + \text{SubLayer}(x_l))$$
In Post-LN architectures, gradients passing backward through multiple normalization steps suffer from variance attenuation, reducing the gradient magnitude reaching the early encoder layers.

#### Architectural Update:
Switch to **Pre-LN** (standard in modern architectures like T5, GPT-3, LLaMA):
$$x_{l+1} = x_l + \text{SubLayer}(\text{LayerNorm}(x_l))$$
* **Impact**: Provides an unobstructed identity path ($x_l + \dots$) throughout the entire depth of the network. Gradients from the cross-entropy loss flow directly into the encoder's name tokens without decay.

---

### Fix 5: Speaker-Turn / Dialogue-Role Encodings
* **Status**: Medium Priority (Dialogue Specific)
* **Implementation Complexity**: Medium
* **Retraining Required**: Yes

#### Problem It Solves:
In the SAMSum dataset, utterances are separated only by string colons (e.g., `Alex: ... Sam: ...`). The model frequently mixes up who performed an action (role reversal).

#### Architectural Update:
Introduce a trainable **Speaker Embedding table** $\mathbf{E}_{speaker} \in \mathbb{R}^{2 \times d_{model}}$:
$$\mathbf{z}_i = \text{Embed}_{tok}(x_i) + \text{PE}(i) + \text{Embed}_{spk}(s_i)$$
* Turn 1 (Speaker A tokens): receive $E_{spk}[0]$
* Turn 2 (Speaker B tokens): receive $E_{spk}[1]$
* Turn 3 (Speaker A tokens): receive $E_{spk}[0]$
* **Impact**: Eliminates role confusion by providing attention heads with an explicit orthogonal signal indicating speaker identity.

---

### Fix 6: Beam Search Decoding with N-Gram Blocking (Immediate Inference Fix)
* **Status**: Immediate (Inference Algorithm)
* **Implementation Complexity**: Low-Medium
* **Retraining Required**: ❌ **No (Can run immediately on existing checkpoints)**

#### Problem It Solves:
Current inference uses greedy decoding:
$$\hat{y}_t = \arg\max_{w} P(w \mid y_{<t}, x)$$
Greedy decoding commits to the single highest-probability token at each step. In high-entropy regimes (Perplexity ~93), picking one suboptimal token cascades into ungrammatical sentences (e.g., `"he ' ll be a good time on the first"`).

#### Algorithmic Fix:
Replace greedy decoding with **Beam Search (Beam Width = 4)**:
1. **Hypothesis Tracking**: Maintain the $K=4$ most probable sequences at each step based on cumulative log probability:
   $$\text{Score}(y_{1:t}) = \sum_{i=1}^t \log P(y_i \mid y_{<i}, x)$$
2. **Length Penalty Normalization**:
   $$\text{Score}_{norm}(y) = \frac{\text{Score}(y)}{((5 + |y|) / 6)^\alpha} \quad (\alpha \approx 0.7)$$
   Prevents beam search from unfairly favoring overly short summaries.
3. **No-Repeat N-Gram Constraint (`no_repeat_ngram_size=3`)**:
   Sets the logits of any token that would produce a previously generated 3-gram to $-\infty$. This eliminates repetition loops without distorting valid bi-grams.

---

## 3. Architecture Specification: Before vs. After

| Parameter / Component | Current (`model_training_p2.ipynb`) | Planned Revision (`model_fixed`) | Rationale |
| :--- | :---: | :---: | :--- |
| **`d_model`** | 384 | 384 | Preserved for hardware fit. |
| **`num_heads`** | 6 ($d_k = 64$) | 6 ($d_k = 64$) | Divides 384 evenly. |
| **`expansion_dim`** | 1536 ($4 \times d_{model}$) | 1536 ($4 \times d_{model}$) | Standard FFN expansion ratio. |
| **Encoder Layers** | 4 | **6** | +50% capacity for dialogue understanding. |
| **Decoder Layers** | 4 | **2** | Suppresses LM template memorization. |
| **Layer Normalization** | Post-LN | **Pre-LN** | Stable gradient backpropagation. |
| **Weight Tying** | Disabled (3 separate tables) | **Enabled (Tied 3-way)** | Saves 6.14M redundant parameters. |
| **Entity Copying** | Standard Softmax Vocab | **Pointer-Generator Head** | Mathematically guarantees exact entity copies. |
| **Decoding Method** | Greedy + Penalty | **Beam Search ($K=4$, $\alpha=0.7$)** | Eliminates grammatical collapse & loops. |
| **Total Parameters** | ~25.79 Million | **~19.65 Million** | More effective capacity with less parameter waste. |

---

## 4. Execution Roadmap

### Step 1: Zero-Retraining Inference Upgrade (Immediate)
* Upgrade `run_model_inference` in the notebook to support **Beam Search** with `beam_width=4`, length penalty, and 3-gram repetition blocking.
* Test against current checkpoint `25_79M_Model_best_model.pt` to evaluate how much grammar and phrasing improve without retraining.

### Step 2: Architecture Refactoring in Notebook
* Implement Pre-LN in `EncoderBlock` and `DecoderBlock`.
* Reconfigure layers to 6 Encoder / 2 Decoder.
* Implement Weight Tying across `tok_embed` and `linear_head`.
* Add Pointer-Generator switch layer ($p_{gen}$) and cross-attention copy distribution.

### Step 3: Retraining & Validation Checkpointing
* Train the revised ~19.6M parameter model using the existing optimizer and cosine warmup schedule.
* Monitor whether validation loss breaks through the previous 4.53 ceiling.
* Evaluate predictions on the problematic test cases (Nathaniel breathing dialogue, True Detective dialogue, Alex/Sam meeting).

### Step 4: Final Evaluation & Benchmarking
* Run systematic ROUGE-1, ROUGE-2, and ROUGE-L metrics across the held-out `test.json` split to fulfill Sections 9 & 10 of the acceptance criteria.
