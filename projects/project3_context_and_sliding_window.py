"""
PROJECT 3: Seeing More Context + Sliding Window Evaluation
============================================================
Learn: How sequence length and evaluation method affect BPB

This project teaches:
  1. Longer sequences = better predictions (the model sees more context)
  2. Sliding window eval = score every token with maximum context (free BPB gain!)
  3. Why "how you measure" matters as much as "how you train"

Run: python3 projects/project3_context_and_sliding_window.py
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

print("=" * 60)
print("PROJECT 3: Seeing More Context + Sliding Window")
print("=" * 60)

# --- Shared setup (same as previous projects) ---
TEXT = (
    "To be or not to be that is the question whether tis nobler in the mind to suffer "
    "the slings and arrows of outrageous fortune or to take arms against a sea of troubles "
    "and by opposing end them to die to sleep no more and by a sleep to say we end the "
    "heartache and the thousand natural shocks that flesh is heir to tis a consummation "
    "devoutly to be wished to die to sleep to sleep perchance to dream ay theres the rub "
    "for in that sleep of death what dreams may come when we have shuffled off this mortal "
    "coil must give us pause theres the respect that makes calamity of so long life for who "
    "would bear the whips and scorns of time the oppressors wrong the proud mans contumely "
    "the pangs of despised love the laws delay the insolence of office and the spurns that "
    "patient merit of the unworthy takes when he himself might his quietus make with a bare "
    "bodkin who would fardels bear to grunt and sweat under a weary life but that the dread "
    "of something after death the undiscovered country from whose bourn no traveller returns "
    "puzzles the will and makes us rather bear those ills we have than fly to others that we "
    "know not of thus conscience does make cowards of us all and thus the native hue of "
    "resolution is sicklied over with the pale cast of thought and enterprises of great pitch "
    "the quick brown fox jumps over the lazy dog she sells sea shells by the sea shore "
) * 3  # Repeat 3x for more training data

chars = sorted(set(TEXT))
vocab_size = len(chars)
char_to_id = {ch: i for i, ch in enumerate(chars)}
tokens = torch.tensor([char_to_id[ch] for ch in TEXT], dtype=torch.long)

class SmallModel(nn.Module):
    def __init__(self, vocab_size, dim=64, num_layers=2, seq_len=128):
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
        return F.linear(self.ln(h), self.embedding.weight)

def train_model(seq_len, steps=400):
    model = SmallModel(vocab_size, dim=64, num_layers=2, seq_len=seq_len)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    model.train()
    for step in range(steps):
        idx = torch.randint(0, len(tokens) - seq_len - 1, (16,))
        x = torch.stack([tokens[i:i+seq_len] for i in idx])
        y = torch.stack([tokens[i+1:i+seq_len+1] for i in idx])
        loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model

# =============================================================================
# EXPERIMENT 1: How Sequence Length Affects Quality
# =============================================================================

print("\n--- Experiment 1: Sequence Length Matters ---")
print("Training 3 identical models with different sequence lengths...\n")

for seq_len in [32, 64, 128]:
    t0 = time.time()
    model = train_model(seq_len, steps=400)
    elapsed = time.time() - t0

    # Evaluate with non-overlapping chunks
    total_loss = 0; count = 0
    with torch.no_grad():
        for start in range(0, len(tokens) - seq_len - 1, seq_len):
            x = tokens[start:start+seq_len].unsqueeze(0)
            y = tokens[start+1:start+seq_len+1].unsqueeze(0)
            loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
            total_loss += loss.item(); count += 1

    avg_loss = total_loss / count
    bpb = avg_loss / math.log(2)
    print(f"  seq_len={seq_len:>3}:  BPB={bpb:.4f}  loss={avg_loss:.4f}  ({elapsed:.1f}s)")

print("""
  RESULT: Longer sequences = better BPB!

  Why? With seq_len=32, the model only sees 32 characters of context.
  With seq_len=128, it sees 128 characters - much more information
  to predict the next character.

  In the competition: seq_len went from 1024 to 2048 (-0.019 BPB).
""")

# =============================================================================
# EXPERIMENT 2: Sliding Window Evaluation
# =============================================================================

print("--- Experiment 2: Sliding Window Evaluation ---")
print("This is the SINGLE LARGEST free improvement in the competition!\n")

# Train one model with seq_len=64
model = train_model(seq_len=64, steps=500)
SEQ_LEN = 64

# METHOD 1: Non-overlapping evaluation (baseline method)
print("  Method 1: Non-overlapping chunks (baseline)")
print("  " + "-" * 50)
total_loss_naive = 0; total_tokens_naive = 0
with torch.no_grad():
    for start in range(0, len(tokens) - SEQ_LEN - 1, SEQ_LEN):
        x = tokens[start:start+SEQ_LEN].unsqueeze(0)
        y = tokens[start+1:start+SEQ_LEN+1].unsqueeze(0)
        logits = model(x)
        per_token_loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1), reduction='none')
        total_loss_naive += per_token_loss.sum().item()
        total_tokens_naive += per_token_loss.numel()

bpb_naive = (total_loss_naive / total_tokens_naive) / math.log(2)
print(f"  BPB (non-overlapping): {bpb_naive:.4f}")
print(f"  Total tokens scored: {total_tokens_naive}")

# Show what's wrong with non-overlapping
print(f"""
  Problem: In each chunk of {SEQ_LEN} tokens:
    Token #0 has 0 characters of context   -> bad prediction
    Token #1 has 1 character of context     -> bad prediction
    Token #2 has 2 characters of context    -> still bad
    ...
    Token #{SEQ_LEN-1} has {SEQ_LEN-1} characters of context  -> good prediction!

  Average context: ~{SEQ_LEN//2} characters. Many tokens are scored
  with almost no context, making the model look worse than it is.
""")

# METHOD 2: Sliding window evaluation
print("  Method 2: Sliding Window (stride=8)")
print("  " + "-" * 50)

STRIDE = 8  # Score 8 tokens per window (each with 56+ context)
total_loss_slide = 0; total_tokens_slide = 0

with torch.no_grad():
    for start in range(0, len(tokens) - SEQ_LEN - 1, STRIDE):
        end = min(start + SEQ_LEN, len(tokens) - 1)
        actual_len = end - start
        if actual_len < STRIDE:
            break

        x = tokens[start:start+actual_len].unsqueeze(0)
        y = tokens[start+1:start+actual_len+1].unsqueeze(0)
        logits = model(x)
        per_token_loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1), reduction='none')

        # Only score the LAST 'stride' tokens (they have maximum context)
        if start == 0:
            scored = per_token_loss  # First window: score everything
        else:
            scored = per_token_loss[-STRIDE:]  # Later: only score last 8

        total_loss_slide += scored.sum().item()
        total_tokens_slide += scored.numel()

bpb_slide = (total_loss_slide / total_tokens_slide) / math.log(2)
improvement = bpb_naive - bpb_slide

print(f"  BPB (sliding window):  {bpb_slide:.4f}")
print(f"  Total tokens scored: {total_tokens_slide}")
print(f"\n  ** IMPROVEMENT: {improvement:.4f} BPB — from ZERO training changes! **")

print(f"""
  HOW SLIDING WINDOW WORKS:

  Non-overlapping (old):
    [token 0 ............ token {SEQ_LEN-1}] score ALL  (avg context: ~{SEQ_LEN//2})
    [token {SEQ_LEN} ......... token {2*SEQ_LEN-1}] score ALL  (avg context: ~{SEQ_LEN//2})

  Sliding window (new, stride={STRIDE}):
    [token 0 ............ token {SEQ_LEN-1}] score last {STRIDE} (context: {SEQ_LEN-STRIDE}+)
    [token {STRIDE} ........... token {SEQ_LEN+STRIDE-1}] score last {STRIDE} (context: {SEQ_LEN-STRIDE}+)
    [token {STRIDE*2} .......... token {SEQ_LEN+STRIDE*2-1}] score last {STRIDE} (context: {SEQ_LEN-STRIDE}+)

  Every scored token gets {SEQ_LEN-STRIDE}+ tokens of context!
  The model didn't get smarter — we just measured it more fairly.

  In the competition, this technique alone gives -0.032 BPB.
  It's the BIGGEST single improvement of any technique.
""")

# =============================================================================
# EXPERIMENT 3: Varying the stride
# =============================================================================

print("--- Experiment 3: How Stride Size Affects BPB ---\n")

for stride in [64, 32, 16, 8, 4]:
    total_loss = 0; total_tokens = 0
    with torch.no_grad():
        for start in range(0, len(tokens) - SEQ_LEN - 1, stride):
            end = min(start + SEQ_LEN, len(tokens) - 1)
            actual_len = end - start
            if actual_len < stride:
                break
            x = tokens[start:start+actual_len].unsqueeze(0)
            y = tokens[start+1:start+actual_len+1].unsqueeze(0)
            logits = model(x)
            per_token_loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1), reduction='none')
            if start == 0:
                scored = per_token_loss
            else:
                scored = per_token_loss[-stride:]
            total_loss += scored.sum().item()
            total_tokens += scored.numel()

    bpb = (total_loss / total_tokens) / math.log(2)
    min_context = SEQ_LEN - stride
    label = "(= non-overlapping)" if stride == SEQ_LEN else ""
    print(f"  stride={stride:>3}:  BPB={bpb:.4f}  min_context={min_context:>3} tokens  {label}")

print("""
  Smaller stride = better BPB (more context per token)
  But smaller stride = slower evaluation (more windows to process)

  stride=64 (= non-overlapping) is the worst
  stride=8 or stride=4 gives near-optimal results

  In the competition, stride=64 is standard (good tradeoff of
  quality vs eval speed, must stay under 10-min eval budget).
""")

# =============================================================================
# KEY TAKEAWAYS
# =============================================================================

print("=" * 60)
print("KEY TAKEAWAYS")
print("=" * 60)
print("""
1. LONGER SEQUENCES improve training quality.
   More context = better predictions. seq_len 1024->2048 gave -0.019 BPB.

2. SLIDING WINDOW EVALUATION is the biggest "free" improvement.
   Score every token with near-maximum context.
   -0.032 BPB in the competition with ZERO training changes.

3. The STRIDE controls the quality/speed tradeoff.
   Smaller stride = better BPB but slower evaluation.
   stride=64 is the competition standard.

4. "How you measure" matters as much as "how you train."
   The model's true ability is only revealed when every token
   gets fair context for its predictions.

NEXT: Project 4 shows how MAKING THE MODEL BIGGER
      (more layers, wider MLP) improves predictions.
""")
