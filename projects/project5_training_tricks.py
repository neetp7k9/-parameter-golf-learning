"""
PROJECT 5: Training Tricks
===========================
Learn: Weight decay, EMA, SWA, warmdown learning rate schedule

These techniques don't change the model architecture — they change
HOW the model is trained, producing better final weights.

Run: python3 projects/project5_training_tricks.py
"""

import math, time, copy, torch, torch.nn as nn, torch.nn.functional as F

print("=" * 60)
print("PROJECT 5: Training Tricks")
print("=" * 60)

# --- Shared setup ---
TEXT = (
    "To be or not to be that is the question whether tis nobler in the mind to suffer "
    "the slings and arrows of outrageous fortune or to take arms against a sea of troubles "
    "and by opposing end them to die to sleep no more and by a sleep to say we end the "
    "heartache and the thousand natural shocks that flesh is heir to tis a consummation "
    "devoutly to be wished to die to sleep to sleep perchance to dream ay theres the rub "
    "for in that sleep of death what dreams may come when we have shuffled off this mortal "
    "coil must give us pause the quick brown fox jumps over the lazy dog "
    "she sells sea shells by the sea shore peter piper picked a peck of pickled peppers "
) * 5
chars = sorted(set(TEXT))
vocab_size = len(chars)
c2i = {ch: i for i, ch in enumerate(chars)}
tokens = torch.tensor([c2i[ch] for ch in TEXT], dtype=torch.long)
SEQ = 64

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 64)
        self.pos = nn.Embedding(SEQ, 64)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, batch_first=True, dropout=0.0, norm_first=True
        ) for _ in range(3)])
        self.ln = nn.LayerNorm(64)
    def forward(self, x):
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device))
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        for b in self.blocks: h = b(h, src_mask=mask, is_causal=True)
        return F.linear(self.ln(h), self.emb.weight)

def evaluate(model):
    model.eval()
    total = 0; count = 0
    with torch.no_grad():
        for s in range(0, len(tokens)-SEQ-1, SEQ):
            x = tokens[s:s+SEQ].unsqueeze(0)
            y = tokens[s+1:s+SEQ+1].unsqueeze(0)
            total += F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1)).item()
            count += 1
    return total / count

def get_batch():
    idx = torch.randint(0, len(tokens)-SEQ-1, (16,))
    x = torch.stack([tokens[i:i+SEQ] for i in idx])
    y = torch.stack([tokens[i+1:i+SEQ+1] for i in idx])
    return x, y

STEPS = 600

# =============================================================================
# EXPERIMENT 1: Weight Decay
# =============================================================================
print("\n--- Experiment 1: Weight Decay ---")
print("""
  Weight decay adds a penalty for large weights:
    new_weight = weight - lr * gradient - lr * wd * weight

  This keeps weights SMALL. Why does that help?
  1. Prevents overfitting (model doesn't memorize training data)
  2. IMPROVES QUANTIZATION (small weights round better to int6)
""")

results_wd = {}
for wd in [0.0, 0.01, 0.04, 0.1]:
    model = Model()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=wd)
    model.train()
    for step in range(STEPS):
        x, y = get_batch()
        loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()

    # Measure weight statistics
    all_weights = torch.cat([p.data.flatten() for p in model.parameters() if p.ndim >= 2])
    w_mean = all_weights.abs().mean().item()
    w_max = all_weights.abs().max().item()

    val_loss = evaluate(model)
    bpb = val_loss / math.log(2)
    results_wd[wd] = bpb
    print(f"  WD={wd:.2f}:  BPB={bpb:.4f}  weight_mean={w_mean:.4f}  weight_max={w_max:.4f}")

print("""
  RESULT: Weight decay keeps weights smaller (lower mean/max).
  Smaller weights quantize better (less rounding error in int6).
  WD=0.04 is the competition consensus.

  Think of it like packing a suitcase: neatly folded clothes
  (small weights) fit better than bulky items (large weights).
""")

# =============================================================================
# EXPERIMENT 2: EMA (Exponential Moving Average)
# =============================================================================
print("--- Experiment 2: EMA (Exponential Moving Average) ---")
print("""
  EMA keeps a "shadow copy" of weights that updates slowly:
    ema_weight = 0.997 * ema_weight + 0.003 * current_weight

  It's like a smooth moving average of the stock market —
  less noisy than any single day's price.
""")

# Train with EMA
model = Model()
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.04)
ema_state = {name: t.clone() for name, t in model.state_dict().items()}
EMA_DECAY = 0.997

model.train()
for step in range(STEPS):
    x, y = get_batch()
    loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()

    # Update EMA shadow weights
    with torch.no_grad():
        for name, t in model.state_dict().items():
            ema_state[name].mul_(EMA_DECAY).add_(t, alpha=1 - EMA_DECAY)

# Evaluate raw weights vs EMA weights
bpb_raw = evaluate(model) / math.log(2)
model_ema = Model()
model_ema.load_state_dict(ema_state)
bpb_ema = evaluate(model_ema) / math.log(2)

print(f"  Raw weights:  BPB={bpb_raw:.4f}")
print(f"  EMA weights:  BPB={bpb_ema:.4f}")
print(f"  Improvement:  {bpb_raw - bpb_ema:+.4f} BPB")
print("""
  EMA smooths out the noisy training trajectory.
  The smoothed weights often generalize better than
  the final raw weights (which might be at a noisy local point).
""")

# =============================================================================
# EXPERIMENT 3: SWA (Stochastic Weight Averaging)
# =============================================================================
print("--- Experiment 3: SWA (Stochastic Weight Averaging) ---")
print("""
  SWA saves model snapshots every N steps during the final
  phase of training, then averages them all at the end.

  EMA = smooth continuous average (every step)
  SWA = discrete snapshots averaged at the end
""")

model = Model()
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.04)
swa_snapshots = []

model.train()
for step in range(STEPS):
    x, y = get_batch()
    loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()

    # Save snapshot every 50 steps in the last 40% of training
    if step >= STEPS * 0.6 and step % 50 == 0:
        swa_snapshots.append({k: v.clone() for k, v in model.state_dict().items()})

# Average all snapshots
swa_state = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
for snap in swa_snapshots:
    for k in swa_state:
        swa_state[k] += snap[k]
for k in swa_state:
    swa_state[k] /= len(swa_snapshots)

bpb_raw = evaluate(model) / math.log(2)
model_swa = Model()
model_swa.load_state_dict(swa_state)
bpb_swa = evaluate(model_swa) / math.log(2)

print(f"  Raw weights:  BPB={bpb_raw:.4f}")
print(f"  SWA weights:  BPB={bpb_swa:.4f}  ({len(swa_snapshots)} snapshots averaged)")
print(f"  Improvement:  {bpb_raw - bpb_swa:+.4f} BPB")
print("""
  In the competition, the SOTA uses BOTH EMA and SWA together:
  - EMA provides continuous smoothing (every step)
  - SWA provides discrete averaging (every 50 steps in warmdown)
  - They complement each other.
""")

# =============================================================================
# EXPERIMENT 4: Learning Rate Warmdown Schedule
# =============================================================================
print("--- Experiment 4: Learning Rate Warmdown ---")
print("""
  Instead of a fixed learning rate, gradually DECREASE it
  toward the end of training. This lets the model:
  1. Explore broadly early on (high LR)
  2. Fine-tune precisely at the end (low LR)
""")

for warmdown_desc, warmdown_frac in [("No warmdown", 0.0), ("30% warmdown", 0.3), ("50% warmdown", 0.5)]:
    model = Model()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.04)
    model.train()

    for step in range(STEPS):
        # Calculate learning rate with warmdown
        if warmdown_frac > 0:
            warmdown_start = int(STEPS * (1 - warmdown_frac))
            if step >= warmdown_start:
                scale = max((STEPS - step) / (STEPS - warmdown_start), 0.0)
            else:
                scale = 1.0
        else:
            scale = 1.0

        for pg in opt.param_groups:
            pg['lr'] = 3e-4 * scale

        x, y = get_batch()
        loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()

    bpb = evaluate(model) / math.log(2)
    print(f"  {warmdown_desc:20s}:  BPB={bpb:.4f}")

print("""
  Warmdown helps the model converge to a better minimum.
  In the competition, warmdown=3500 iters out of ~7000 total
  (50% of training is warmdown). This is very aggressive but
  works well with the wallclock-based training cap.
""")

# =============================================================================
# KEY TAKEAWAYS
# =============================================================================
print("=" * 60)
print("KEY TAKEAWAYS")
print("=" * 60)
print("""
1. WEIGHT DECAY keeps weights small:
   - Better generalization (less overfitting)
   - Better quantization (small weights round better)
   - WD=0.04 is the competition standard

2. EMA (Exponential Moving Average):
   - Maintains a smooth shadow copy: ema = 0.997*ema + 0.003*current
   - Smoothed weights often generalize better than raw final weights

3. SWA (Stochastic Weight Averaging):
   - Save snapshots every N steps, average at the end
   - Captures different "good" points along the training path
   - EMA + SWA together work better than either alone

4. WARMDOWN (Learning Rate Schedule):
   - Decrease LR toward end of training
   - Explore broadly first, fine-tune precisely at the end
   - Competition uses 50% warmdown (3500 out of ~7000 steps)

NEXT: Project 6 shows SMART ACTIVATIONS — relu² vs LeakyReLU²,
      SmearGate, and BigramHash.
""")
