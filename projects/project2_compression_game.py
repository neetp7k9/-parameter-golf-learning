"""
PROJECT 2: The Compression Game
================================
Learn: Quantization (int8, int6, int5), why FP16 embedding matters

In the competition, your model + code must fit in 16MB.
The model has millions of numbers (weights). How do you make them smaller?
Answer: QUANTIZATION - reduce the precision of each number.

This project shows you:
  1. What quantization does to weights (rounds them)
  2. How int8 / int6 / int5 differ in quality vs size
  3. Why the EMBEDDING is the most sensitive weight to compress
  4. How compression (zlib/zstd) further reduces size

Run: python3 projects/project2_compression_game.py
"""

import io
import math
import time
import zlib
import torch
import torch.nn as nn
import torch.nn.functional as F

print("=" * 60)
print("PROJECT 2: The Compression Game")
print("=" * 60)

# =============================================================================
# STEP 1: Train a small model (same as Project 1, but slightly bigger)
# =============================================================================

TEXT = """
To be or not to be that is the question whether tis nobler in the mind to suffer
the slings and arrows of outrageous fortune or to take arms against a sea of troubles
and by opposing end them to die to sleep no more and by a sleep to say we end the
heartache and the thousand natural shocks that flesh is heir to tis a consummation
devoutly to be wished to die to sleep to sleep perchance to dream ay theres the rub
for in that sleep of death what dreams may come when we have shuffled off this mortal
coil must give us pause theres the respect that makes calamity of so long life for who
would bear the whips and scorns of time the oppressors wrong the proud mans contumely
the pangs of despised love the laws delay the insolence of office and the spurns that
patient merit of the unworthy takes when he himself might his quietus make with a bare
bodkin who would fardels bear to grunt and sweat under a weary life but that the dread
of something after death the undiscovered country from whose bourn no traveller returns
puzzles the will and makes us rather bear those ills we have than fly to others that we
know not of thus conscience does make cowards of us all and thus the native hue of
resolution is sicklied over with the pale cast of thought and enterprises of great pitch
""".strip()

chars = sorted(set(TEXT))
vocab_size = len(chars)
char_to_id = {ch: i for i, ch in enumerate(chars)}
tokens = torch.tensor([char_to_id[ch] for ch in TEXT], dtype=torch.long)

class TinyModel(nn.Module):
    def __init__(self, vocab_size, dim=64, num_layers=2, seq_len=64):
        super().__init__()
        self.seq_len = seq_len
        self.embedding = nn.Embedding(vocab_size, dim)
        self.pos_embedding = nn.Embedding(seq_len, dim)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim*2, batch_first=True,
            dropout=0.0, norm_first=True
        ) for _ in range(num_layers)])
        self.ln = nn.LayerNorm(dim)

    def forward(self, x):
        B, T = x.shape
        h = self.embedding(x) + self.pos_embedding(torch.arange(T, device=x.device))
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        for block in self.blocks:
            h = block(h, src_mask=mask, is_causal=True)
        h = self.ln(h)
        return F.linear(h, self.embedding.weight)

print("\n--- Training a small model (same as Project 1) ---")
model = TinyModel(vocab_size, dim=64, num_layers=2, seq_len=64)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
model.train()
for step in range(300):
    idx = torch.randint(0, len(tokens) - 65, (16,))
    x = torch.stack([tokens[i:i+64] for i in idx])
    y = torch.stack([tokens[i+1:i+65] for i in idx])
    loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    if step % 100 == 0:
        print(f"  Step {step}/300  loss: {loss.item():.4f}")

model.eval()

# Evaluate original model
def evaluate(mdl):
    total_loss = 0; count = 0
    with torch.no_grad():
        for start in range(0, len(tokens) - 65, 64):
            x = tokens[start:start+64].unsqueeze(0)
            y = tokens[start+1:start+65].unsqueeze(0)
            loss = F.cross_entropy(mdl(x).reshape(-1, vocab_size), y.reshape(-1))
            total_loss += loss.item(); count += 1
    return total_loss / count

original_loss = evaluate(model)
original_bpb = original_loss / math.log(2)
print(f"\nOriginal model: loss={original_loss:.4f}, BPB={original_bpb:.4f}")

# =============================================================================
# STEP 2: What is Quantization?
# =============================================================================

print("\n" + "=" * 60)
print("WHAT IS QUANTIZATION?")
print("=" * 60)
print("""
Model weights are stored as float32 (32 bits per number).
Each float32 can represent ~4 billion different values.

But do we NEED that much precision?

  float32:  4 bytes per weight  (4,294,967,296 possible values)
  float16:  2 bytes per weight  (65,536 possible values)
  int8:     1 byte per weight   (256 possible values)
  int6:     0.75 bytes/weight   (64 possible values)
  int5:     0.625 bytes/weight  (32 possible values)

Quantization = round each weight to fewer possible values.
Like rounding 3.14159 to 3.1 (loses precision, saves space).
""")

# =============================================================================
# STEP 3: Quantize to int8 and measure quality loss
# =============================================================================

print("--- Experiment 1: Int8 Quantization ---")

def quantize_tensor_intN(t, bits=8):
    """Quantize a float tensor to N-bit integer, return quantized + scale."""
    max_val = 2**(bits-1) - 1  # e.g., 127 for int8, 31 for int6
    t32 = t.float()
    # Per-row scale (same as competition baseline)
    if t32.ndim == 2:
        row_max = t32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = row_max / max_val
        q = torch.clamp(torch.round(t32 / scale), -max_val, max_val).to(torch.int8)
        return q, scale.squeeze(1)
    else:
        amax = t32.abs().max().clamp(min=1e-8)
        scale = amax / max_val
        q = torch.clamp(torch.round(t32 / scale), -max_val, max_val).to(torch.int8)
        return q, scale

def dequantize_tensor(q, scale):
    """Restore float tensor from quantized values."""
    if scale.ndim == 1 and q.ndim == 2:
        return q.float() * scale.float().unsqueeze(1)
    return q.float() * scale.float()

def quantize_model(mdl, bits=8, skip_embedding=False):
    """Quantize all weights in a model and return roundtripped state dict."""
    sd = mdl.state_dict()
    total_orig_bytes = 0
    total_quant_bytes = 0
    new_sd = {}

    for name, tensor in sd.items():
        orig_bytes = tensor.numel() * tensor.element_size()
        total_orig_bytes += orig_bytes

        if skip_embedding and 'embedding' in name and tensor.ndim == 2:
            # Keep embedding in fp16 (the PR #1 discovery!)
            new_sd[name] = tensor.half().float()
            total_quant_bytes += tensor.numel() * 2  # fp16 = 2 bytes
            continue

        if tensor.is_floating_point() and tensor.numel() > 100:
            q, scale = quantize_tensor_intN(tensor, bits=bits)
            new_sd[name] = dequantize_tensor(q, scale)
            total_quant_bytes += q.numel() * 1 + scale.numel() * 2  # int8 + fp16 scale
        else:
            new_sd[name] = tensor.clone()
            total_quant_bytes += orig_bytes

    return new_sd, total_orig_bytes, total_quant_bytes

def evaluate_quantized(mdl, state_dict):
    """Load quantized weights and evaluate."""
    mdl_copy = TinyModel(vocab_size, dim=64, num_layers=2, seq_len=64)
    mdl_copy.load_state_dict(state_dict, strict=True)
    mdl_copy.eval()
    return evaluate(mdl_copy)

# Int8 quantization
sd_int8, orig_bytes, q8_bytes = quantize_model(model, bits=8)
loss_int8 = evaluate_quantized(model, sd_int8)
bpb_int8 = loss_int8 / math.log(2)

print(f"  Original:  {orig_bytes:>8,} bytes  loss={original_loss:.4f}  BPB={original_bpb:.4f}")
print(f"  Int8:      {q8_bytes:>8,} bytes  loss={loss_int8:.4f}  BPB={bpb_int8:.4f}")
print(f"  Size reduction: {orig_bytes/q8_bytes:.1f}x smaller")
print(f"  Quality loss:   {bpb_int8 - original_bpb:+.4f} BPB")

# =============================================================================
# STEP 4: Compare int8 vs int6 vs int5
# =============================================================================

print("\n--- Experiment 2: Int8 vs Int6 vs Int5 ---")

results = []
for bits in [8, 6, 5, 4]:
    max_val = 2**(bits-1) - 1
    sd_q, _, q_bytes = quantize_model(model, bits=bits)
    loss_q = evaluate_quantized(model, sd_q)
    bpb_q = loss_q / math.log(2)
    delta = bpb_q - original_bpb
    results.append((bits, max_val, q_bytes, bpb_q, delta))
    print(f"  int{bits}: {2*max_val+1:>3} values/weight  BPB={bpb_q:.4f}  delta={delta:+.4f}  size={q_bytes:,} bytes")

print(f"""
LESSON: As precision decreases, quality gets worse.
  int8 (256 values): barely any quality loss
  int6 (64 values):  small quality loss, but saves a lot of space
  int5 (32 values):  noticeable quality loss
  int4 (16 values):  significant quality loss

In the competition, int6 is the sweet spot:
  - Saves enough bytes to fit 11 layers + 3x MLP in 16MB
  - Quality loss is small, especially with QAT (Project 8)
""")

# =============================================================================
# STEP 5: Why FP16 Embedding Matters
# =============================================================================

print("--- Experiment 3: FP16 Embedding (the PR #1 Discovery) ---")

# Quantize everything to int8
sd_all_int8, _, _ = quantize_model(model, bits=8, skip_embedding=False)
loss_all_int8 = evaluate_quantized(model, sd_all_int8)
bpb_all_int8 = loss_all_int8 / math.log(2)

# Quantize everything EXCEPT embedding (keep fp16)
sd_fp16_emb, _, _ = quantize_model(model, bits=8, skip_embedding=True)
loss_fp16_emb = evaluate_quantized(model, sd_fp16_emb)
bpb_fp16_emb = loss_fp16_emb / math.log(2)

print(f"  All int8:               BPB={bpb_all_int8:.4f}  (delta={bpb_all_int8-original_bpb:+.4f})")
print(f"  Int8 + FP16 embedding:  BPB={bpb_fp16_emb:.4f}  (delta={bpb_fp16_emb-original_bpb:+.4f})")
print(f"  Improvement from FP16 embed: {bpb_all_int8 - bpb_fp16_emb:+.4f} BPB")
print(f"""
WHY? The embedding weight matrix is used TWICE:
  1. INPUT:  token ID -> vector  (encoding)
  2. OUTPUT: vector -> token prediction  (decoding, via tied weights)

Quantization errors compound through BOTH paths.
Keeping it in FP16 (65,536 values instead of 256) drastically
reduces these compounding errors.

THIS is the #1 discovery from the competition (PR #1).
Every subsequent submission keeps embeddings in FP16.
""")

# =============================================================================
# STEP 6: Compression (zlib)
# =============================================================================

print("--- Experiment 4: Compression with zlib ---")

def get_compressed_size(state_dict, compression='zlib'):
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    raw = buf.getvalue()
    if compression == 'zlib':
        compressed = zlib.compress(raw, level=9)
    else:
        compressed = raw
    return len(raw), len(compressed)

raw_size, zlib_size = get_compressed_size(model.state_dict())
_, zlib_int8_size = get_compressed_size(sd_all_int8)

print(f"  Original (fp32):     raw={raw_size:>8,} bytes")
print(f"  Original + zlib:     {zlib_size:>8,} bytes  ({raw_size/zlib_size:.1f}x compression)")
print(f"  Int8 + zlib:         {zlib_int8_size:>8,} bytes  ({raw_size/zlib_int8_size:.1f}x compression)")
print(f"""
In the competition:
  - Baseline uses int8 + zlib level 9
  - Top entries use int6 + zstd level 22 (even better compression)
  - zstd-22 saves ~1.5MB over zlib on int6 data
  - That 1.5MB is enough to add an extra transformer layer!
""")

# =============================================================================
# STEP 7: Key Takeaways
# =============================================================================

print("=" * 60)
print("KEY TAKEAWAYS")
print("=" * 60)
print("""
1. QUANTIZATION reduces precision to save space.
   float32 (4 bytes) -> int8 (1 byte) -> int6 (0.75 bytes) -> int5 (0.625 bytes)

2. There's a TRADEOFF: lower precision = smaller size but worse quality.
   Int6 is the competition sweet spot (saves enough for 11L+3xMLP).

3. EMBEDDING weights are the MOST SENSITIVE to quantization.
   Keep them in FP16 always. This is the single most important
   quantization decision.

4. COMPRESSION (zlib, zstd) further reduces size after quantization.
   zstd-22 is better than zlib-9, saving ~1.5MB.

5. In the competition, quantization ENABLES architecture:
   Better compression -> more budget -> bigger model -> better BPB.
   Every architectural advance was first enabled by a quantization advance.

NEXT: Project 3 shows SLIDING WINDOW EVALUATION -
      the single largest "free" improvement (-0.032 BPB).
""")
