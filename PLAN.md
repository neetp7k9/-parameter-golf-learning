# OpenAI Parameter Golf - Comprehensive Project Plan

## Challenge Summary

**Goal:** Train the best language model that fits in a **16MB artifact** (code + compressed weights) and trains in **under 10 minutes on 8xH100 SXM GPUs**, evaluated by compression on the FineWeb validation set (tokenizer-agnostic, **bits per byte / bpb** — lower is better).

**Key framing:** This is **L(N) optimization** — minimize loss given a fixed parameter budget (N), unconstrained by data or compute within the time limit.

- **Baseline:** 1.2244 bpb (9-layer, 512-dim, 1024 vocab, int8+zlib, ~13,780 steps in 600s)
- **Current SOTA:** 1.1194 bpb (LeakyReLU² + Legal TTT + Parallel Muon, 2026-03-23)
- **Deadline:** April 30, 2026
- **Challenge started:** March 18, 2026

---

## Baseline Architecture Deep-Dive

Understanding the baseline (`train_gpt.py`) is critical — every top submission builds on it.

### Model Architecture
- **Transformer:** 9 layers, 512 model dim, 8 attention heads, 4 KV heads (GQA)
- **MLP:** 2x expansion (hidden=1024), relu² activation (`torch.relu(fc(x)).square()`)
- **Embeddings:** Tied input/output, vocab_size=1024 (SentencePiece BPE), init std=0.005
- **Position encoding:** RoPE (base=10000), full head_dim=64
- **Normalization:** RMSNorm (no learnable scale/bias)
- **U-Net skip connections:** encoder_layers=4, decoder_layers=5, with learned skip_weights
- **Logit softcap:** tanh(logits/30) * 30
- **Sequence length:** 1024

### Training Setup
- **Batch:** 524,288 tokens/step, grad_accum_steps = 8/world_size
- **Optimizer split:**
  - Token embedding: Adam (lr=0.05 tied, betas=0.9/0.95)
  - Matrix params (2D weights in blocks): Muon (lr=0.04, momentum=0.95, 5 Newton-Schulz steps)
  - Scalar params (1D / control tensors): Adam (lr=0.04)
- **Schedule:** Warmdown last 1200 iters, 20 warmup steps (compilation only)
- **Wallclock cap:** 600 seconds
- **No weight decay** in baseline

### Quantization & Export
- **Post-training int8:** Per-row quantization for 2D tensors, per-tensor for 1D
- **Clip percentile:** 99.99984% for outlier clipping
- **Small tensors (<=65536 elements):** Kept as fp16 passthrough
- **Compression:** zlib level 9
- **Artifact = code_bytes + compressed_model_bytes** must be < 16,000,000

### Evaluation
- Non-overlapping chunks of seq_len tokens
- BPB = (cross_entropy / ln(2)) * (tokens / bytes)
- Byte counting is tokenizer-aware via SentencePiece LUTs

---

## Complete Leaderboard Analysis (as of 2026-03-28)

### Technique Progression (chronological, each builds on prior)

| Date | Entry | BPB | Key Delta from Previous |
|------|-------|-----|------------------------|
| 03-17 | Naive Baseline | 1.2244 | — |
| 03-18 | FP16 Embed + WD3600 | 1.2197 | FP16 embed passthrough, warmdown=3600, matrix_lr=0.06 |
| 03-18 | Long Context 2048 | 1.2058 | seq_len=2048, higher LR (tied=0.04, matrix=0.032) |
| 03-18 | int6 Mixed Precision | 1.2147 | 10L, mixed int8/int6 (layers 3-6 use int6) |
| 03-19 | Sliding Window Eval | 1.1925 | stride=64 sliding eval (-0.032 BPB free) |
| 03-19 | LoRA TTT | 1.1929 | Rank-8 LoRA test-time training per document |
| 03-19 | Muon WD + 10L | 1.1748 | 10L, Muon WD=0.02, spectral embed init, FP16 embed |
| 03-19 | Mixed Quant + Sliding | 1.1630 | int6 blocks + int8 embed + 3x MLP + sliding eval |
| 03-19 | SmearGate + OrthoInit | 1.1556 | SmearGate, BigramHash(4096), OrthoInit, Muon WD=0.01 |
| 03-19 | Int6 QAT + Zstd | 1.1586 | 10L, STE int6 QAT, zstd-22, MLP 2.6x |
| 03-19 | 11L MLP3x + Int6 QAT | 1.1502 | 11L, 3x MLP, int6 QAT, zstd-22, WD=0.04 |
| 03-20 | Int6 MLP3x + SmearGate | 1.1458 | 9L, 3x MLP, SmearGate, BigramHash, Muon WD, SWA |
| 03-20 | 10L Int5-MLP + BigramHash | 1.1428 | int5 MLP / int6 attn, BigramHash(10240), SWA |
| 03-20 | 11L Efficient Partial XSA | 1.1307 | XSA on last 3 layers (memory-efficient), FA3 |
| 03-20 | 11L XSA4 + EMA + Int6 | 1.1271 | XSA last 4 layers, EMA(0.997) replacing SWA |
| 03-21 | Partial RoPE + LN Scale | 1.1248 | Partial RoPE (16/64 dims), LN Scale 1/sqrt(L+1) |
| 03-22 | GPTQ-lite + warmdown3500 | 1.1233 | GPTQ-lite clip search, EMA+SWA, warmdown=3500 |
| 03-23 | **LeakyReLU² + TTT** | **1.1194** | LeakyReLU(0.5)², Legal Score-First TTT, Parallel Muon |
| 03-24 | Ternary Quantization | 1.1570 | 74M params, {-1,0,+1}, 768d, 10L, 8192 vocab |

### Unlimited Compute Track
| Entry | BPB | Notes |
|-------|-----|-------|
| 1-Bit Quantization | 1.1239 | 106M params, binary {-1,+1}, 15L, 2hr training |
| 4-Hour Baseline | 1.2074 | Same 9x512 arch, 329K steps, 173B tokens |

---

## Detailed Technique Encyclopedia

### A. Evaluation Techniques

#### A1. Sliding Window Eval (stride=64)
- **Impact:** -0.032 BPB (free, no training changes)
- **How:** Instead of non-overlapping 1024-token chunks, use overlapping windows advancing by 64 tokens. Only score the rightmost 64 tokens per window (which have near-maximum context of 960+ tokens).
- **Implementation:** Add `EVAL_STRIDE` parameter, modify `eval_val()` to iterate with stride instead of full seq_len chunks
- **Cost:** ~70-90s eval time (vs ~5s for non-overlapping)
- **Used by:** Every entry from 1.1925 onward

#### A2. Document-Isolated Evaluation
- **Impact:** -0.011 BPB
- **How:** Find document boundaries using BOS tokens, evaluate documents independently (don't let context bleed across documents)
- **Used by:** LoRA TTT submission

#### A3. Test-Time Training (TTT)
- **Impact:** -0.003 to -0.004 BPB on top of pre-TTT score
- **Legal Score-First TTT (used in SOTA):**
  1. Split validation set into 1,893 non-overlapping 32K-token chunks
  2. For chunk N: SCORE the chunk first (inference only, no gradients), then TRAIN on the now-already-scored tokens (3 epochs SGD)
  3. Next chunk is evaluated by the model adapted on chunks 0..N-1
  4. SGD: lr=0.002, momentum=0.9, cosine decay, grad clip=1.0, all blocks unfrozen
  5. TTT takes ~410s, total eval ~530s (fits in 10-min eval budget)
- **LoRA TTT (simpler, less effective):**
  - Rank-8 LoRAs on lm_head, c_q, c_v
  - Per-document: score, then 1 gradient step with Adam (lr=0.01)
  - Reset LoRAs between documents

### B. Architecture Techniques

#### B1. Layer Count: 10-11 Layers
- **Impact:** More layers = better representation, funded by aggressive quantization
- **Why 11:** With int6 QAT + zstd-22, a 11-layer model fits in 16MB
  - Baseline 9L with int8+zlib: ~15.8MB
  - 11L with int6+zstd-22: ~15.5MB (more params, better compression)
- **U-Net split:** 11L = 5 encoder + 6 decoder with skip connections

#### B2. MLP 3x Expansion (hidden=1536)
- **Impact:** Better expressivity, ~0.005-0.01 BPB improvement
- **How:** Change `mlp_mult` from 2 to 3, hidden goes from 1024 to 1536
- **Budget:** More parameters, but int6 quantization offsets the size increase

#### B3. Cross-Layer Self-Attention (XSA)
- **Impact:** -0.002 to -0.005 BPB
- **How:** After standard attention output, subtract the component aligned with each token's own value vector. Encourages attention to capture only context-orthogonal information.
- **Efficient implementation (GQA-aware):** Free reshape into KV head groups + broadcasting (avoids `repeat_interleave` which doubles memory). Overhead: ~2ms/step.
- **Partial application:** Only on deepest 3-4 layers (where self-attention bias is highest per XSA paper arXiv:2603.09078)
- **Used by:** All entries from 1.1307 onward (top 5)

#### B4. Partial RoPE (16/64 dims)
- **Impact:** -0.002 BPB
- **How:** Only 16 of 64 head dimensions get rotary embeddings; remaining 48 dims learn position-invariant patterns
- **Why:** Small models may not have enough capacity to fully utilize all positional dims

#### B5. LN Scale: 1/sqrt(layer+1)
- **Impact:** -0.001 BPB (stacks with Partial RoPE)
- **How:** Scale RMSNorm outputs by `1/sqrt(layer_index + 1)`, damping deeper layer contributions
- **Cost:** Zero new parameters

#### B6. SmearGate
- **Impact:** Improves embedding quality
- **How:** Per-dim gate blending current token embedding with previous token embedding (init ~0.95 on current). Captures bigram-level context in the embedding layer.
- **Implementation:** ~512 params, causal cumulative mean blending with learned tanh gate

#### B7. BigramHash
- **Impact:** Better tokenizer-agnostic compression
- **Variants:** 1536-10240 buckets, dim=128
- **How:** Hash function `(prev_token * 92821 + cur_token) % n_buckets` maps to an embedding added to the token representation
- **Cost:** ~n_buckets * 128 params (e.g., 2048 * 128 = 262K params)
- **Used by:** Most entries from 1.1556 onward

#### B8. LeakyReLU(0.5)²
- **Impact:** -0.003 BPB (used in SOTA)
- **How:** Replace `relu(x)²` with `leaky_relu(x, 0.5)²`. Preserves negative gradient flow to prevent dead neurons while maintaining non-negative outputs.
- **Why:** Standard relu² kills all negative activations permanently; leaky variant keeps them alive

#### B9. Shared Value Embedding (VE128)
- **Impact:** Small improvement, used in SOTA stack
- **How:** Layers 9-10 share a dim=128 value embedding with per-layer learned scales
- **Used by:** PR #414 (SOTA), PR #374

#### B10. Larger Vocab / Custom Tokenizers
- **Ternary submission:** 8192 vocab with factored embedding (8192x254 bottleneck)
- **Caution:** Tokenizer changes are scrutinized more heavily; bugs can unjustly improve scores

### C. Quantization Techniques

#### C1. Int6 QAT (Straight-Through Estimator)
- **Impact:** Enables fitting 11 layers in 16MB; ~0.001-0.003 BPB gap vs fp16
- **How:** During training, fake-quantize weights to 6-bit [-32, 31] with STE gradients. Model learns to be robust to quantization noise.
- **Late QAT:** Only activate QAT when LR scale < 0.1-0.15 (during warmdown). This lets the model train freely first, then adapt to quantization near the end.
- **Per-row scales:** Each row of a weight matrix gets its own scale factor (stored as fp16)

#### C2. Int5 Quantization (MLP only)
- **Impact:** Better compression ratio (1.88x zstd vs 1.51x for int6)
- **How:** [-16, 15] range for MLP weights; attention weights stay int6
- **Trade-off:** Slightly more quantization error, but better zstd compressibility

#### C3. GPTQ-lite Clip Search
- **Impact:** -0.0006 BPB on top of standard int6
- **How:** For each weight matrix row, test 5 clip percentiles (0.999, 0.9995, 0.9999, 0.99999, 1.0), pick the one with minimum MSE reconstruction error
- **Cost:** Zero training cost, only during post-training quantization

#### C4. Ternary / Binary Quantization
- **Ternary {-1, 0, +1}:** BitNet b1.58, per-group(128) absmean scaling, ~1.6 bits/param
  - 74M params fit in 16MB, 10L 768d — score: 1.1570
- **Binary {-1, +1}:** 1 bit/param, per-group(128) absmean scaling
  - 106M params in 16MB, 15L 768d — score: 1.1239 (non-record, 2hr training)
- **Compression:** Base-3 LZMA (ternary) or bit-packing + LZMA (binary)

#### C5. Mixed Precision Strategy (Recommended)
- **Block weights (attention + MLP):** Int6 per-row with STE QAT
- **Embeddings:** FP16 passthrough (critical — int8 embedding hurts a lot)
- **Control tensors (attn_scale, mlp_scale, resid_mix, skip_weights):** fp32 passthrough
- **Compression:** zstd level 22 (much better than zlib level 9)

#### C6. FP8 QAT
- **Used by:** Ternary/binary submissions for non-ternary params
- **Format:** e4m3 FP8

### D. Training Techniques

#### D1. Muon Optimizer with Weight Decay
- **Impact:** Significant improvement (WD=0.04 is standard across top entries)
- **How:** Add decoupled weight decay to Muon: `p.add_(p, alpha=-lr * wd)` before the Muon update
- **Hyperparameters (consensus across top entries):**
  - matrix_lr: 0.02-0.025
  - momentum: 0.99 (warmup from 0.92 over 1500 steps)
  - weight_decay: 0.04
  - backend_steps: 5 Newton-Schulz iterations

#### D2. Parameter Banking + Parallel Muon
- **Impact:** Speed improvement (83.3ms/step vs 85ms), no BPB change
- **How:** Pack 66 separate `nn.Linear` weights into 4 contiguous 3D `nn.Parameter` banks. Use batched Newton-Schulz via `torch.bmm`. Replace DDP with async reduce-scatter + local NS + async all-gather.
- **Complexity:** High — mainly useful for squeezing more steps into 600s

#### D3. EMA Weight Averaging
- **Impact:** Better generalization, smoother than SWA
- **How:** `ema_param = 0.997 * ema_param + 0.003 * current_param` every step
- **Applied:** Before quantization and evaluation
- **Used by:** All entries from 1.1271 onward

#### D4. Stochastic Weight Averaging (SWA)
- **Impact:** Improves generalization
- **Variants:**
  - SWA every 50 steps during last 50% of training (~24-30 checkpoints)
  - Tight SWA: every 50 steps when LR scale < 0.2 (~13 checkpoints)
- **Can stack with EMA:** EMA provides continuous smoothing, SWA provides discrete averaging

#### D5. Orthogonal Initialization (OrthoInit)
- **Impact:** Better convergence
- **How:** Initialize all CastedLinear matrices with orthogonal init (gain=1.0)
- **Combined with:** muP-scaled output projections (proj layers)

#### D6. Gradient Clipping
- **Baseline:** No clipping (grad_clip_norm=0.0)
- **Top entries:** grad_clip=0.3 or 1.0

#### D7. Warmdown Schedule
- **Baseline:** 1200 iters
- **Top entries:** 3000-3500 iters (longer warmdown helps with ~7000 total steps)

#### D8. Higher Learning Rates
- **Baseline:** matrix_lr=0.04, scalar_lr=0.04, tied_embed_lr=0.05
- **Top entries:** matrix_lr=0.025, scalar_lr=0.025, tied_embed_lr=0.035
  (Note: actually lower, because WD=0.04 changes the dynamics)

#### D9. Longer Sequence Length
- **Impact:** -0.02 BPB (from 1024 to 2048)
- **How:** Set `TRAIN_SEQ_LEN=2048`, doubles context window
- **Cost:** Roughly halves steps per second, but each step is more informative
- **Standard:** 2048 is used by all top entries

#### D10. FlashAttention 3
- **Impact:** Speed improvement (faster attention kernel)
- **How:** Import from kernels package (already in requirements.txt)
- **Used by:** All entries from 1.1307 onward

---

## Phase 1: Setup & Understand the Baseline (Day 1-2)

### 1.1 Local Environment (Mac Apple Silicon)
- [x] Clone repo
- [ ] Create venv and install dependencies:
  ```bash
  cd parameter-golf
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  pip install mlx numpy sentencepiece huggingface-hub datasets tqdm
  ```
- [ ] Download dataset (small subset for local testing):
  ```bash
  python3 data/cached_challenge_fineweb.py --variant sp1024 --train-shards 1
  ```
  This creates `./data/datasets/fineweb10B_sp1024/` and `./data/tokenizers/`
- [ ] Run baseline MLX smoke test:
  ```bash
  RUN_ID=mlx_smoke \
  ITERATIONS=200 \
  TRAIN_BATCH_TOKENS=8192 \
  VAL_LOSS_EVERY=0 \
  VAL_BATCH_SIZE=8192 \
  python3 train_gpt_mlx.py
  ```
  Expected: prints `val_loss` and `val_bpb` at the end (~1.2+ bpb after 200 iters)

### 1.2 Deep Code Study
Read and understand every component of `train_gpt.py` (1127 lines):

| Section | Lines | Key Concepts |
|---------|-------|--------------|
| Hyperparameters | 39-88 | All env-var configurable defaults |
| Muon Optimizer | 92-168 | Newton-Schulz orthogonalization, momentum buffer |
| BPB Evaluation | 171-278 | SentencePiece LUTs, byte counting, val_bpb formula |
| Int8 Quantization | 280-422 | Per-row/per-tensor int8, clip percentile, fp16 passthrough |
| Data Loading | 425-494 | Shard-based streaming, distributed rank slicing |
| Transformer | 498-724 | RMSNorm, CastedLinear, RoPE, GQA, relu² MLP, U-Net skips, logit softcap |
| Training Loop | 727-1127 | Optimizer split, LR schedule, warmdown, wallclock cap, serialization |

### 1.3 Study All Leaderboard Submissions
Read every README in `records/track_10min_16mb/` (see Technique Encyclopedia above for extracted details).

**Key insight: The SOTA is a "stack" — each record adds 1-2 techniques on top of the previous record's PR.**

The lineage of the current SOTA (1.1194):
```
Baseline (1.2244)
  → Sliding Window Eval (1.1925)
  → 10L + FP16 Embed + Muon WD (1.1748)
  → 3x MLP + Int6 QAT + SmearGate + BigramHash (1.1556)
  → 11L + QAT + zstd-22 (1.1502)
  → XSA on last 3-4 layers + EMA (1.1271-1.1307)
  → Partial RoPE + LN Scale (1.1248)
  → GPTQ-lite + warmdown3500 + Late QAT (1.1233)
  → LeakyReLU(0.5)² + Legal TTT + Parallel Muon (1.1194)
```

---

## Phase 2: Reproduce the Current SOTA Stack (Day 3-7)

The fastest path to competitiveness is to reproduce the known winning stack, then try to improve it.

### 2.1 Step 1: Evaluation Improvements (Free BPB)
Implement sliding window evaluation:
- Add `EVAL_STRIDE=64` parameter
- Modify `eval_val()`: iterate with stride, only score rightmost `stride` tokens per window
- **Expected:** ~1.1925 bpb (from 1.2244 baseline)

### 2.2 Step 2: Architecture + Training Basics
Apply all proven architecture/training changes together:
- [ ] Increase to 11 layers (`NUM_LAYERS=11`)
- [ ] MLP 3x expansion (`MLP_MULT=3`, hidden=1536)
- [ ] Sequence length 2048 (`TRAIN_SEQ_LEN=2048`)
- [ ] FP16 tied embedding passthrough in quantization
- [ ] Add Muon weight decay (0.04, decoupled)
- [ ] Gradient clipping (0.3)
- [ ] Orthogonal initialization for all linear layers
- [ ] Warmdown 3000 iters
- [ ] Updated LR: matrix=0.025, scalar=0.025, tied_embed=0.035
- [ ] Muon momentum 0.99 (warmup from 0.92 over 1500 steps)

### 2.3 Step 3: Quantization
- [ ] Implement STE int6 QAT (fake quantization during training)
- [ ] Late QAT: only activate when LR scale < 0.15
- [ ] Replace zlib with zstd level 22 compression
- [ ] Int6 for block weights, FP16 for embeddings, fp32 for control tensors
- [ ] Implement GPTQ-lite clip search for post-training optimization

### 2.4 Step 4: Advanced Architecture
- [ ] SmearGate (per-dim gate blending current + previous embedding)
- [ ] BigramHash (2048-3072 buckets, dim=128)
- [ ] XSA on last 4 layers (GQA-aware, memory-efficient implementation)
- [ ] Partial RoPE (16/64 dims)
- [ ] LN Scale: 1/sqrt(layer+1)
- [ ] EMA weight averaging (decay=0.997, every step)
- [ ] Tight SWA (every 50 steps when LR scale < 0.2)
- [ ] FlashAttention 3

### 2.5 Step 5: LeakyReLU² + TTT
- [ ] Replace relu² with LeakyReLU(0.5)² in MLP
- [ ] Implement Legal Score-First TTT for evaluation

**Expected result after full stack:** ~1.12 bpb (matching SOTA)

---

## Phase 3: Beat the SOTA — Novel Improvements (Day 8-14)

To make the leaderboard, we need to beat 1.1194 by >= 0.005 nats. Here are research directions:

### 3.1 Architecture Explorations
- [ ] **Deeper partial XSA:** Test XSA on layers 5-10 (6 layers) instead of just last 4
- [ ] **Variable head dimensions:** Different head_dim for different layers
- [ ] **Mixture of Experts (MoE):** Sparse gating with 2-4 experts in MLP, only 1-2 active
- [ ] **Depth recurrence:** Share weights across groups of layers (e.g., layers 3-5 share params with 6-8)
- [ ] **State-space layers:** Replace some attention layers with Mamba-like SSM blocks (cheaper, longer context)
- [ ] **Group query attention tuning:** Experiment with num_kv_heads (2, 4, 8)

### 3.2 Quantization Explorations
- [ ] **Int4 MLP + Int6 attention:** Push MLP quantization more aggressively
- [ ] **Mixed bit-width per layer:** Deeper layers might tolerate less precision
- [ ] **2-bit quantization with learned codebooks:** Vector quantization
- [ ] **Better compression algorithms:** LZMA preset=9, or custom entropy coding
- [ ] **Quantization-aware architecture search:** Which layers benefit most from higher precision?

### 3.3 Training Explorations
- [ ] **Curriculum learning:** Start with shorter sequences, increase during training
- [ ] **Data ordering:** Find if certain shard orderings improve final loss
- [ ] **Multiple learning rate restarts:** Cyclic cosine schedule
- [ ] **Knowledge distillation:** Train a larger teacher model, distill into 16MB student
- [ ] **Muon hyperparameter sweep:** momentum, backend_steps, LR ratios
- [ ] **Gradient accumulation tuning:** More micro-steps might help

### 3.4 Evaluation Explorations
- [ ] **Smaller eval stride:** stride=32 or stride=16 (more compute but potentially better)
- [ ] **Adaptive TTT learning rate:** Per-chunk tuning
- [ ] **TTT with more epochs:** Test 5-10 epochs (if within 10-min eval budget)
- [ ] **TTT on subsets of parameters:** Only adapt attention layers, or only adapt last N layers
- [ ] **Ensemble TTT:** Average predictions from multiple TTT adaptation strategies

### 3.5 Tokenizer Explorations (High Risk, High Reward)
- [ ] **Larger vocab:** 2048, 4096, or 8192 with factored embeddings
- [ ] **BigramHash optimization:** Optimal bucket count and hash function
- [ ] **H-net tokenization:** Requested by organizers, not yet implemented
- [ ] **Byte-level model:** No tokenizer overhead, but very long sequences

---

## Phase 4: Cloud GPU Workflow (Day 8-14)

### 4.1 Apply for Compute Grant
- [ ] Apply at https://openai.com/index/parameter-golf/#credit-form
- [ ] Use email tied to OpenAI/ChatGPT account
- [ ] Write justification explaining your approach and why compute is needed

### 4.2 Runpod Setup
1. Create account at https://console.runpod.io/deploy
2. Set up SSH key in Settings
3. **For iteration:** Deploy 1xH100 pod (~$2-3/hr) with official template:
   https://console.runpod.io/deploy?template=y5cejece4j&ref=nl2r56th
4. **For final validation:** Deploy 8xH100 SXM pod (~$20/hr)

### 4.3 Development Workflow on Runpod
```bash
# SSH into pod
ssh root@<pod-ip> -p <port> -i ~/.ssh/id_rsa

# Clone and setup
cd /workspace
git clone https://github.com/openai/parameter-golf.git
cd parameter-golf

# Download full dataset
python3 data/cached_challenge_fineweb.py --variant sp1024

# Train on 1xH100 (iteration)
RUN_ID=my_experiment_v1 \
DATA_PATH=./data/datasets/fineweb10B_sp1024/ \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
torchrun --standalone --nproc_per_node=1 train_gpt.py

# Train on 8xH100 (final validation)
RUN_ID=my_final_run \
DATA_PATH=./data/datasets/fineweb10B_sp1024/ \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

### 4.4 Cost Estimation
| GPU Config | $/hr | 10-min run cost | Recommended for |
|-----------|------|----------------|-----------------|
| 1xH100 | ~$3 | ~$0.50 | Rapid iteration |
| 1xA100 | ~$1.5 | ~$0.25 | Budget iteration |
| 8xH100 SXM | ~$20 | ~$3.50 | Final validation only |

**Budget strategy:** Do 50-100 runs on 1xH100, then 3-5 final runs on 8xH100.

### 4.5 Verification Checklist
- [ ] Artifact size: `code_bytes + compressed_model_bytes < 16,000,000`
- [ ] Training time: < 600 seconds on 8xH100 SXM
- [ ] Evaluation time: < 600 seconds on 8xH100 SXM
- [ ] Statistical significance: 3+ seeds, p < 0.01, beat SOTA by >= 0.005 nats
- [ ] Reproducibility: Fresh clone, run script, get same result

---

## Phase 5: Submission (Day 14-16)

### 5.1 Prepare Submission Files
Create folder: `records/track_10min_16mb/YYYY-MM-DD_YourDescriptiveName/`

Required files:
1. **`README.md`** — Detailed explanation including:
   - Approach description
   - Ablation table showing contribution of each technique
   - Hyperparameter table
   - Multiple seed results with mean and std
   - How to reproduce
2. **`submission.json`** — Example:
   ```json
   {
     "name": "Your Name",
     "github_id": "your_github_username",
     "val_bpb": 1.XXXX,
     "artifact_bytes": NNNNNNN,
     "seeds_tested": [1337, 42, 2025],
     "mean_bpb": 1.XXXX,
     "std_bpb": 0.000X
   }
   ```
3. **`train_gpt.py`** — Self-contained, must compile and run from the records folder
4. **`requirements.txt`** — Any additional dependencies
5. **Train logs** — From 3+ seeds showing statistical significance

### 5.2 Statistical Significance Requirements
- Beat SOTA by >= 0.005 nats (not bpb — 1 nat = ln(2) bits)
- Demonstrate with multiple seeds (typically 3)
- p < 0.01 via t-test or equivalent
- Example: if SOTA is 1.1194 bpb, you need ~1.1151 bpb or better
  (0.005 nats / ln(2) ~= 0.0072 bits, times tokens/bytes ratio...)

### 5.3 Submit PR
- Fork `openai/parameter-golf`
- Add only your new folder to `/records/track_10min_16mb/`
- Open PR with clear title and description

### 5.4 Participant Form
- [ ] Fill out: https://jobs.ashbyhq.com/openai/form/open-ai-challenge-parameter-golf
- Optional but recommended (helps with attribution + OpenAI recruitment)

---

## Phase 6: Iterate & Experiment (Ongoing through April 30)

### 6.1 Organizer Wish List (Non-Record Track)
These haven't been implemented yet and would be interesting submissions:
- [ ] JEPA (Joint-Embedding Predictive Architecture)
- [ ] Text diffusion
- [ ] H-net tokenization
- [ ] Universal transformer (4-hour depth recurrence)
- [ ] Megakernels (custom CUDA)
- [ ] State-space models
- [ ] E2E TTT with super long context
- [ ] Learning adapters on random linear maps

### 6.2 Community Monitoring
- [ ] Watch Discord: #parameter-golf-discussions, #parameter-golf-announcements
- [ ] Monitor GitHub PRs for new submissions
- [ ] Track leaderboard changes
- [ ] Adopt proven new techniques quickly

---

## Key Technical Constraints Reference

| Constraint | Value | Notes |
|---|---|---|
| Artifact size | 16,000,000 bytes | Code + compressed model (decimal MB, not MiB) |
| Training time | 600 seconds | On 8xH100 SXM GPUs |
| Eval time | 600 seconds | Additional, separate budget |
| Dataset | FineWeb validation | Fixed first 50k docs, tokenizer-agnostic |
| Network | None allowed | During training or evaluation |
| Val data access | Forbidden during training | TTT only on already-evaluated tokens |
| External libraries | Allowed | Don't count toward code size; can't sneak in compute |
| Stat significance | p < 0.01 | Beat SOTA by >= 0.005 nats, multiple seeds |
| Reproducibility | Required | Top entries verified by OpenAI |

---

## Current SOTA Architecture Summary (for quick reference)

```
Model: 11L, 512d, 8H, 4KVH (GQA)
Activation: LeakyReLU(0.5)²
MLP: 3x expansion (hidden=1536)
Position: Partial RoPE (16/64 dims) + NTK-aware scaling
Normalization: RMSNorm with LN Scale 1/sqrt(L+1)
Attention: XSA on last 4 layers (GQA-aware)
Embeddings: Tied, SmearGate + BigramHash(3072, dim=128)
Value Embedding: Shared dim=128, layers 9-10

Training:
  Optimizer: Muon (matrix lr=0.025, momentum 0.99, WD=0.04) + AdamW (scalars/embeds)
  Batch: 786,432 tokens/step, seq_len=2048
  Schedule: warmdown=3500 iters, warmup momentum 0.92→0.99 over 1500 steps
  Averaging: EMA(0.997) + Tight SWA(every 50 steps)
  Init: Orthogonal + muP-scaled projections
  Grad clip: 1.0 (TTT), 0.3 (training)
  QAT: STE int6 when LR scale < 0.15
  FlashAttention 3
  Steps: ~7,185 in 600s (~83ms/step)

Quantization:
  Block weights: GPTQ-lite int6 per-row (5 clip percentile search)
  Embeddings: FP16 passthrough
  Control tensors: fp32
  Compression: lzma

Evaluation:
  Sliding window (stride=64)
  Legal Score-First TTT: 3 epochs SGD on already-scored chunks
  Total eval: ~530s
```

---

## Key Resources

- **Repo:** https://github.com/openai/parameter-golf
- **Discord:** https://discord.com/invite/openai (#parameter-golf-discussions)
- **Compute grants:** https://openai.com/index/parameter-golf/#credit-form
- **Participant form:** https://jobs.ashbyhq.com/openai/form/open-ai-challenge-parameter-golf
- **Challenge page:** https://openai.com/index/parameter-golf/
- **Terms:** https://cdn.openai.com/pdf/d5caec5a-ee81-419d-b0d7-39f1424d819c/OpenAI%20Model%20Craft_%20Parameter%20Golf%20Challenge%20Terms%20and%20Conditions.pdf
- **XSA paper:** arXiv:2603.09078
- **Muon background:** https://kellerjordan.github.io/posts/muon/
- **NanoGPT Speedrun:** https://github.com/KellerJordan/modded-nanogpt
