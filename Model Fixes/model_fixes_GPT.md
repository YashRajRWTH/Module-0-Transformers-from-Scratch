# Model Fixes and Improvement Plan

## From-scratch encoder--decoder Transformer for dialogue summarization

**Purpose:** This document is an implementation brief for Antigravity
IDE / Gemini. Use it to inspect the existing notebooks and project
files, implement the first set of fixes, and document later experiments.
The aim is to improve source-grounded dialogue summarization---not
merely to make the model larger.

## 1. Context and current symptoms

The current project trains a Transformer encoder--decoder from random
initialization on a relatively small summarization dataset. The larger
experiment was reported as approximately 25.8 million parameters, with
roughly 14.7k training examples, and 12 training epochs. The recorded
training loss fell over training, while validation loss improved more
slowly and was approximately flat near the final epochs.

Generated examples have included major source-grounding errors:
unrelated names, events, or facts that do not appear in the input
conversation. For example, a dialogue about Nathaniel's breathing and an
upcoming doctor visit produced a summary about a different person,
illness, and fever.

These symptoms do **not** by themselves prove that the model
architecture is fundamentally wrong. Possible causes include: -
Incorrect source/target alignment, special-token handling, or loss
masking. - A bug or ineffective path in encoder--decoder cross-attention
or attention masks. - Training that uses teacher forcing successfully
but inference that fails during autoregressive decoding. - Weak source
conditioning: the decoder may learn common target-summary patterns
without reliably using the source. - Too little diverse training data
for the task, target summaries that omit important entities, or
noisy/misaligned examples. - Overfitting, weak generalization, or
unsuitable optimization/decoding settings.

The falling training loss is evidence that the training objective is
being optimized, but it is not sufficient proof that every component is
correct or that generated summaries are grounded. Diagnose in the order
below before committing to a larger model.

## 2. Non-negotiable project constraints

1.  Keep this as a **from-scratch PyTorch encoder--decoder
    Transformer**. Do not add pretrained Transformer weights, a
    pretrained summarization pipeline, hosted inference, or paid
    services.
2.  Keep the existing dataset split and tokenizer reproducible. Do not
    train on validation or test examples.
3.  Do not silently replace the dataset, reference summaries, or
    evaluation examples.
4.  Preserve the existing project structure and notebook workflow unless
    a change is needed and explained. Prefer small, isolated changes.
5.  Do not claim a test passed unless it was actually run. If Gemini
    cannot execute code, write the code and exact commands and mark
    execution as "not run".
6.  Save a copy of the current configuration/checkpoint and record the
    baseline before making architecture changes.
7.  Run comparisons with fixed seeds and the same data splits wherever
    possible. Report uncertainty and limitations; a small test subset is
    diagnostic, not proof of generalization.

## 3. Step 1 --- Required changes and diagnostics

Complete this section before increasing model size or adding multiple
new mechanisms. Implement the checks in order and save their outputs to
a clearly named report, such as `outputs/model_diagnostics.md`, plus
machine-readable logs where useful.

### 3.1 Audit the data and examples first

Inspect the actual dataset columns, preprocessing code, tokenization,
and notebook examples. Confirm: - Each source conversation is paired
with its intended reference summary. - Empty, malformed, duplicated, or
mismatched pairs are removed or reported. - Train/validation/test splits
are deterministic and do not contain duplicate source--summary pairs
across splits. - The tokenizer is trained on training data only. -
Source and target truncation are measured and reported. Important names
or the final part of a conversation must not be silently truncated
without being visible in the logs. - Speaker names, punctuation,
apostrophes, and dialogue boundaries survive preprocessing as
intended. - A sample of source text, reference text, token IDs, and
decoded token IDs is printed for manual inspection. - Special token IDs
(`PAD`, `BOS`, `EOS`, `UNK`, and any newly introduced speaker markers)
are distinct and consistent across training and inference. - The
inference examples are correctly identified as train, validation, or
test examples. Do not label a training example as an unseen test
example.

**Important existing clue to verify:** prior notebook inspection
suggested that some manual generation examples were selected from
`train_df`. Check this in the actual code. If true, label those examples
as training-set diagnostics, not held-out evaluation. Test both
memorization/fit on training examples and generalization on held-out
examples.

Create a compact dataset audit containing counts, split sizes, duplicate
counts, source/target length statistics, truncation rates, and at least
10 randomly selected source/reference pairs.

### 3.2 Audit target shifting, padding, and masks

Review the model forward pass and training loss carefully. Confirm the
intended teacher-forcing alignment: - Decoder input:
`BOS, y1, y2, ..., y(n-1)` - Labels: `y1, y2, ..., y(n-1), EOS` - The
model predicts the next target token at each decoder position. - Loss
ignores `PAD` label positions. - The decoder causal mask prevents every
position from attending to future target positions. - Target padding
masks prevent attention to padded target positions. - Encoder source
padding masks are passed into encoder self-attention and decoder
cross-attention with the correct polarity and shape for the specific
PyTorch operation. - Boolean mask semantics are checked explicitly; APIs
can interpret `True` differently depending on the operation. - No valid
source tokens are accidentally masked, and no padded source positions
are exposed as valid context. - The model returns logits shaped
`[batch, target_length, target_vocab_size]`.

Add or update automated tests for: 1. Tensor shapes at every major
stage. 2. Causal masking: changing future target tokens must not affect
earlier-position logits in evaluation mode. 3. Source padding masks:
adding extra right-padding must not materially change outputs for valid
positions. 4. Target padding is excluded from loss. 5. A backward pass
produces finite, nonzero gradients for both encoder and decoder
parameters, including the cross-attention projections. 6. Generation
begins with `BOS`, stops at `EOS` or the length limit, and decodes
special tokens correctly.

Do not infer that gradients are healthy merely because the loss
decreases. Log gradient norms for encoder, decoder self-attention, and
cross-attention during a diagnostic step.

### 3.3 Verify that cross-attention is actually conditioning on the source

Inspect every decoder layer. Confirm that cross-attention uses: -
**Queries** from the decoder hidden states. - **Keys and values** from
encoder outputs. - The source padding mask. - The expected residual
connection and normalization path.

Check tensor shapes and ensure encoder outputs are not detached from the
computation graph. Verify that the cross-attention output is
incorporated into the decoder state used for token prediction.

Add a diagnostic that compares evaluation loss for correctly paired
sources against loss with sources randomly shuffled across examples,
while keeping each target unchanged. Use the same examples and target
tokens for both runs.

Interpretation: - If shuffled-source loss is consistently much higher,
the model is using source information to some degree. - If
shuffled-source loss barely changes, investigate whether the
encoder/cross-attention path is ineffective, incorrectly masked,
detached, or simply ignored by the learned model. - This is a
diagnostic, not a standalone proof. Similar losses can also occur
because the dataset has weak source--target dependence or the model has
not learned the task.

Also compare generated summaries for the correct source versus a
deliberately unrelated source. Record both inputs, outputs, and losses.
Do not treat attention heatmaps alone as proof of factual grounding.

### 3.4 Run a small-batch overfit test

Create a repeatable diagnostic that trains on a **tiny fixed subset of
32--128 training examples** (start with 32 if feasible). This test is
designed to check whether the model and training pipeline can learn
specific mappings; it is not an evaluation of generalization.

Requirements: - Use only examples from the training split. - Fix and
record the random seed. - Temporarily disable dropout for this
diagnostic, or set it to zero in a separate diagnostic configuration. -
Use the normal training loss and correct target shifting/masks. - Train
repeatedly on the same tiny subset for enough updates to see whether
loss becomes very low and outputs begin to reproduce the reference
summaries. - Log train loss, update count, and decoded predictions for
several of the exact training examples at regular intervals. - Do not
use validation/test data to select examples or optimize the
diagnostic. - Restore the normal dropout/configuration after the test;
do not accidentally save this diagnostic configuration as the production
configuration.

Interpret the result: - **Loss will not fall substantially:** check data
alignment, labels, optimizer updates, learning rate, gradient flow,
masks, and loss calculation before changing architecture. -
**Teacher-forced loss becomes low, but autoregressive generations remain
bad on those same examples:** prioritize inference, target shifting,
`BOS`/`EOS`, stopping criteria, decoding, and train/inference
preprocessing consistency. - **It memorizes the tiny set and generates
those summaries correctly, but held-out results remain poor:** the basic
pipeline can fit mappings; focus next on data quality/quantity,
regularization, source grounding, and generalization. - **It memorizes
text but changes names at inference:** investigate tokenizer
round-tripping, name segmentation, decoding, and whether the target
references those names consistently.

The success criterion is not a universal numeric threshold. Report the
actual loss trajectory and predictions; choose a practical threshold
based on the current baseline and clearly label it as diagnostic.

### 3.5 Compare teacher-forced predictions with true autoregressive generation

Teacher-forced training feeds the correct previous target tokens to the
decoder. During inference, the decoder consumes its own previous
predictions. These modes can behave very differently.

For a fixed set of examples, report: - Teacher-forced token loss. -
Greedy autoregressive output. - Reference summary. - Whether EOS was
produced. - Generated token count and whether the output hit the maximum
length. - A few token-level examples of where generated output diverges
from the reference.

Audit: - The same tokenizer and normalization are used in training and
inference. - Inference starts with `BOS`, appends exactly one generated
token per step, and stops at `EOS` or max length. - The model is in
`eval()` mode and generation is under `no_grad()` / inference mode. - No
labels or reference-summary tokens leak into generation. - Special
tokens are removed from the final displayed text, but not prematurely
from the decoder input. - The correct checkpoint and matching
tokenizer/configuration are loaded. - Greedy decoding works before
adding beam search or sampling.

Do not tune decoding to hide training or conditioning bugs.

### 3.6 Establish a baseline evaluation report

Before architectural changes, save a baseline with: - Model
configuration and parameter count. - Data split sizes and tokenizer
vocabulary size. - Training/validation loss curves, epoch/step, learning
rate, elapsed time, and best checkpoint. - Test loss and appropriate
perplexity calculation, if used. - ROUGE-1, ROUGE-2, and ROUGE-L with
the implementation documented. - Several examples with source,
reference, and generated summary. - Separate examples of correct
behavior and failures, especially wrong names, invented facts,
omissions, and incoherent text. - Inference latency and peak GPU memory
when available.

If label smoothing is used, clearly explain that exponentiating a
smoothed cross-entropy loss is not directly comparable to ordinary
unsmoothed language-model perplexity. Do not present it as standard
perplexity without qualification. ROUGE is not a complete factuality
metric.

## 4. Step 1 --- Architecture and input-representation changes

Implement these only after the baseline and diagnostics above are in
place. Keep them behind configuration flags where practical so they can
be ablated.

### 4.1 Add explicit dialogue and speaker structure

Dialogue summarization differs from summarizing a single continuous
document. Preserve utterance boundaries and speaker identity rather than
flattening all messages into indistinguishable text.

Implement a consistent source format such as:

`<SPEAKER_1> Cameron: u slept well? <UTTERANCE_END>`
`<SPEAKER_2> Nathaniel: :X <UTTERANCE_END>`
`<SPEAKER_1> Cameron: guess it means not :D <UTTERANCE_END>`

This is illustrative; adapt the actual format to the data schema and do
not invent speaker identities. Use stable speaker markers such as
`<SPEAKER_1>`, `<SPEAKER_2>`, etc. where appropriate, while retaining
actual names in the text if the task/reference requires names. Add a
marker such as `<UTTERANCE_END>` only if the tokenizer and model
consistently support it.

Requirements: - Define the mapping from conversation speaker IDs to
markers deterministically for each conversation. - Avoid accidentally
assigning one global speaker ID to different people across unrelated
conversations. - Preserve utterance order and punctuation. - Add all
markers to the tokenizer's special-token inventory and verify each has a
stable token ID. - Apply exactly the same transformation at training and
inference. - Compare against the existing flattened input format using
the same split, training budget, and evaluation setup.

Do not assume speaker markers automatically improve performance. Keep
this as a measured experiment.

### 4.2 Make entity/name preservation a measured objective

The immediate failure mode includes substituting unrelated names or
inventing facts. First inspect the data to determine whether reference
summaries normally preserve names, use pronouns, or omit names. Do not
force a name into every summary when the reference style does not do so.

Add evaluation diagnostics for: - Names appearing in the source versus
names in the generated summary. - Whether generated names are supported
by the source. - Whether key entities are omitted or substituted. -
Whether the summary invents events, symptoms, people, or dates. - Exact
name-copy accuracy on a manually reviewed sample.

Use a conservative heuristic or an available local NLP method only as an
auxiliary diagnostic, and manually review examples because automatic
name detection is imperfect. Save the source, reference, output, and
flagged entities. Do not treat a heuristic score as a definitive
factuality metric.

### 4.3 Inspect attention patterns, but do not hard-code a "name attention head"

Review encoder self-attention and decoder cross-attention on examples
containing names and important facts. If practical, log or visualize
cross-attention from generated target positions to source tokens.

Use these plots to help diagnose whether the model attends to relevant
source regions. However: - Attention heads are not predefined
specialists; adding heads does not guarantee a head dedicated to
names. - Attention weights are not proof that a generated fact is
supported. - Do not impose arbitrary attention constraints or add an
"entity head" without evidence and a clear training objective. - The
first priority is correct masks, valid cross-attention, and
source-conditioning diagnostics.

### 4.4 Add a pointer-generator / copy mechanism as a later Step 1 experiment, not as an unconditional rewrite

If source-grounding tests pass but name/entity substitutions remain
common, prototype a pointer-generator mechanism. It combines the
vocabulary distribution with a copy distribution over source tokens:

`P_final(w) = p_gen * P_vocab(w) + (1 - p_gen) * P_copy(w)`

Here `p_gen` is a learned gate, `P_vocab` is the normal decoder
vocabulary distribution, and `P_copy` assigns probability to source
token IDs using an attention-derived distribution. The final
distribution must correctly accumulate probability when the same source
token appears multiple times.

Implementation requirements: - First document the current tokenizer and
whether source and target share a vocabulary. A copy mechanism is
simplest with a shared token-ID space. - Correctly map source token IDs
into the final vocabulary distribution. - Handle repeated source tokens
by summing copy probability for identical token IDs. - Handle `PAD` and
invalid source positions so they receive no copy probability. - Make
tensor dimensions, normalization, and numerical stability explicit. -
Train the gate jointly using the summarization loss and verify gradients
flow through both vocabulary and copy paths. - Add unit tests for output
shape, probability normalization, padding behavior, repeated tokens, and
backward gradients. - Compare with the non-copy baseline using the same
split and training budget.

A pointer-generator can make copying names easier, but it does not
guarantee factual summaries and cannot fix misaligned data or broken
cross-attention. It may also copy irrelevant source content. Do not add
it before the baseline diagnostics.

## 5. Step 1 training and inference hygiene

These are supporting fixes, not substitutes for architecture/data
debugging: - Use gradient clipping and log the pre/post clipping norm if
useful. - Confirm `optimizer.zero_grad()`, `loss.backward()`, and
`optimizer.step()` happen in the correct order. - Check that optimizer
parameters include all intended trainable model parameters. - Log finite
loss and check gradients/parameters for NaN or infinity. - Record
learning rate, training and validation loss, and best checkpoint. - Save
model configuration, tokenizer assets, optimizer/scheduler states, and
random seed with checkpoints. - Use validation loss for checkpoint
selection and early stopping; do not use test metrics for tuning. - Use
a learning-rate schedule only as a controlled experiment, not as a
simultaneous unexplained change. - Keep greedy decoding as the primary
diagnostic. Only test beam search after greedy decoding is known to
work. - Do not increase the number of epochs blindly. The previously
reported curve showed training loss continuing to fall while validation
loss was nearly flat late in training; first establish whether the issue
is implementation, inference, or generalization.

## 6. Step 1 acceptance criteria

Do not move to larger architecture experiments until the following have
been addressed and documented:

-   [ ] Dataset/source-summary alignment audit completed.
-   [ ] Train/validation/test leakage and duplicate checks completed.
-   [ ] Tokenizer and special-token round-trip checks completed.
-   [ ] Target shifting and all attention/padding masks reviewed and
    tested.
-   [ ] Encoder and decoder gradients are finite; cross-attention
    gradients are verified.
-   [ ] Shuffled-source diagnostic run and interpreted.
-   [ ] Tiny-batch overfit diagnostic run with logged predictions.
-   [ ] Teacher-forced loss compared with autoregressive outputs on the
    same examples.
-   [ ] Baseline metrics and qualitative examples saved.
-   [ ] Dialogue/speaker markers implemented as a separate, comparable
    experiment, or a specific reason for deferring them documented.
-   [ ] Each change is recorded with its motivation, configuration,
    result, and decision.

If any critical test fails, fix that failure before adding model
capacity.

## 7. Later plan --- controlled architecture experiments

Do these one at a time after Step 1. Change one major factor per
experiment, preserve a baseline, and use comparable training/evaluation
conditions.

### Phase 2A --- Improve encoder capacity (later, not first)

The current larger model was described as having 4 encoder and 4 decoder
layers, `d_model=384`, and 6 attention heads. Do not immediately
increase the entire model. Once the source-conditioning path is
verified, test whether the encoder is the bottleneck.

Suggested controlled comparison: 1. Baseline: current verified
configuration. 2. Encoder-depth experiment: increase encoder layers by
one or two (for example, 4 → 5 or 6), holding decoder depth, hidden
size, head count, tokenizer, data, and other settings fixed. 3. Only if
evidence supports it, test a larger encoder change separately.

Track parameter count, throughput, peak VRAM, train/validation loss,
held-out metrics, and qualitative entity/factuality errors. A deeper
encoder is a hypothesis, not a guaranteed fix; it can increase
overfitting and compute without improving grounding. Given the laptop
GPU's limited memory, start with one extra layer and measure.

### Phase 2B --- Hierarchical dialogue encoder

If flat token-level input still struggles to represent who said what and
how turns relate, evaluate a hierarchical encoder: 1. Encode each
utterance (including its speaker marker) into an utterance
representation. 2. Run a second-level Transformer over utterance
representations in dialogue order. 3. Provide the resulting
contextualized representations to the decoder through cross-attention.

Benefits to test: preserving utterance boundaries, speaker attribution,
and relationships across turns. Costs: more implementation complexity,
batching/masking complexity, and potential memory/latency increase.

Do not implement this until the flat model's data pipeline and
cross-attention pass the diagnostics. Compare it to the speaker-marker
baseline, not just to a broken baseline.

### Phase 2C --- Entity-aware auxiliary objective (optional)

If entity preservation remains poor after source conditioning and copy
experiments, consider a small auxiliary training objective that
encourages correct handling of entities. Only implement it if the
dataset supports reliable entity labels or a carefully validated
extraction procedure.

Possible approaches include: - Measuring and reporting entity-copy
behavior without changing training. - A source-supported entity-copy
objective. - A controlled auxiliary loss on entities that are present in
the reference and source.

Avoid arbitrary penalties for every generated name or a rule that forces
all source names into the summary. That would reward incorrect summaries
when a name is irrelevant. Define the objective, data assumptions,
weighting, and ablation before implementing it.

### Phase 2D --- Optimization and regularization experiments

After architecture and pipeline correctness are established, separately
test: - Learning-rate and scheduler settings. - Dropout / weight
decay. - Batch size and gradient accumulation. - Maximum source and
target length. - Label smoothing versus ordinary cross-entropy. -
Training duration with best-checkpoint selection and early stopping.

Use validation trends to decide whether more training is justified. Do
not select settings based on the test set. Because the dataset is small
for training a Transformer from random initialization, additional epochs
alone may not create robust language or factual grounding.

### Phase 2E --- Decoding experiments

Only after greedy generation is correct, compare: - Greedy decoding. -
Beam search with a small beam and documented length penalty, if
appropriate. - Repetition controls only if repeated phrases are a
demonstrated issue.

Do not use decoding tricks to disguise hallucination. Keep
source-grounding examples and held-out metrics in the report.

## 8. Experiment tracking template

For every experiment, add one row to a CSV or Markdown table with:

  -----------------------------------------------------------------------
  Field                               What to record
  ----------------------------------- -----------------------------------
  Experiment ID                       Unique short name

  Hypothesis                          The specific failure this change is
                                      intended to address

  Code/config change                  Exact files and parameters changed

  Data/tokenizer                      Split version, tokenizer version,
                                      special-token changes

  Seed                                Random seed

  Training budget                     Epochs and optimizer updates

  Parameter count                     Total and trainable parameters

  Train/validation/test               Report separately; never tune on
                                      test

  Source-conditioning diagnostic      Correct-source versus
                                      shuffled-source loss

  Tiny-batch overfit                  Final loss and qualitative
                                      memorization result, if run

  Entity/factuality review            Number of reviewed examples and
                                      error categories

  Resource use                        Runtime, throughput, peak VRAM

  Decision                            Keep, revert, or investigate
                                      further

  Caveats                             What the experiment does not prove
  -----------------------------------------------------------------------

## 9. Suggested order of implementation

**Do this first:** 1. Read the existing notebook/model/data/inference
code and identify the exact implementation points; do not guess
filenames or silently rewrite unrelated components. 2. Save the current
baseline configuration and predictions. 3. Audit source/summary pairing,
split leakage, tokenization, special tokens, and truncation. 4. Test
target shifting, loss masking, causal mask, source mask, and
cross-attention wiring. 5. Run the tiny-batch overfit test. 6. Run the
shuffled-source diagnostic. 7. Compare teacher-forced loss and
autoregressive generation on the same training examples and on held-out
examples. 8. Add explicit speaker/utterance markers as an isolated
experiment. 9. Add entity/name error analysis and report. 10. Only if
indicated, prototype pointer-generator copying.

**Do later:** 11. Test encoder depth (one or two extra layers) as a
controlled experiment. 12. Test a hierarchical dialogue encoder if turn
structure remains a bottleneck. 13. Consider an entity-aware auxiliary
objective only with defensible labels/objective. 14. Tune optimization,
regularization, and decoding independently.

## 10. Instructions for Antigravity / Gemini

-   Inspect the existing notebooks and project files before editing.
    Identify the exact cells/functions that implement preprocessing,
    tokenization, model forward pass, masks, loss, training,
    checkpointing, and inference.
-   Produce a short implementation plan listing the files/cells to
    change before making edits.
-   Implement **Step 1 first**. Do not implement all later phases in one
    large rewrite.
-   Prefer small modular edits and configuration flags. Preserve a
    known-good baseline.
-   Add or update tests for each changed behavior.
-   Do not change the dataset, tokenizer vocabulary, or special-token
    IDs without regenerating all dependent artifacts and explaining that
    the old checkpoint is incompatible.
-   If the tokenizer or model architecture changes dimensions or
    token-ID meanings, do not load an old checkpoint as if it were
    compatible. Start a fresh run and record why.
-   Do not invent training results. If execution is unavailable or the
    project instructions require manual execution, provide exact
    commands and mark them "not run".
-   Return a concise change log: files/cells changed, rationale, tests
    added, commands to run, expected diagnostic interpretations, known
    limitations, and which later phases remain unimplemented.
-   Preserve the project requirement to avoid pretrained model weights
    and keep the workflow suitable for the existing local GPU.

## Final principle

**Debug correctness and source conditioning before increasing
capacity.** A larger encoder may help later, and a pointer-generator may
help preserve names, but neither is a substitute for verified data
alignment, correct masks, effective cross-attention, successful
tiny-batch overfitting, and reliable autoregressive decoding.
