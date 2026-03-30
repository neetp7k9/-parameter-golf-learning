"""
PROJECT 4: Making It Bigger
============================
Learn: More layers, wider MLP, U-Net skip connections

Bigger models make better predictions — but must fit in 16MB.
This project shows how each dimension of "bigger" helps.

Run: python3 projects/project4_making_it_bigger.py
"""

import math, time, torch, torch.nn as nn, torch.nn.functional as F

print("=" * 60)
print("PROJECT 4: Making It Bigger")
print("=" * 60)

# --- Shared data setup ---
TEXT = (
    "To be or not to be that is the question whether tis nobler in the mind to suffer "
    "the slings and arrows of outrageous fortune or to take arms against a sea of troubles "
    "and by opposing end them to die to sleep no more and by a sleep to say we end the "
    "heartache and the thousand natural shocks that flesh is heir to tis a consummation "
    "devoutly to be wished to die to sleep to sleep perchance to dream ay theres the rub "
    "for in that sleep of death what dreams may come when we have shuffled off this mortal "
    "coil must give us pause theres the respect that makes calamity of so long life "
    "the quick brown fox jumps over the lazy dog she sells sea shells by the sea shore "
    "peter piper picked a peck of pickled peppers a peck of pickled peppers peter piper "
) * 5
chars = sorted(set(TEXT))
vocab_size = len(chars)
c2i = {ch: i for i, ch in enumerate(chars)}
tokens = torch.tensor([c2i[ch] for ch in TEXT], dtype=torch.long)
SEQ = 64

class FlexModel(nn.Module):
    """Flexible transformer with configurable depth, width, and MLP expansion."""
    def __init__(self, vocab_size, dim=64, num_layers=2, mlp_mult=2, seq_len=64, use_skip=False):
        super().__init__()
        self.seq_len = seq_len
        self.use_skip = use_skip
        self.embedding = nn.Embedding(vocab_size, dim)
        self.pos_embedding = nn.Embedding(seq_len, dim)
        self.blocks = nn.ModuleList()
        for _ in range(num_layers):
            self.blocks.append(nn.ModuleDict({
                'ln1': nn.LayerNorm(dim),
                'ln2': nn.LayerNorm(dim),
                'attn': nn.MultiheadAttention(dim, 4, batch_first=True, dropout=0.0),
                'mlp': nn.Sequential(
                    nn.Linear(dim, int(dim * mlp_mult)),
                    nn.ReLU(),
                    nn.Linear(int(dim * mlp_mult), dim),
                ),
            }))
        self.ln_final = nn.LayerNorm(dim)
        # U-Net skip weights
        if use_skip:
            n_enc = num_layers // 2
            n_skip = min(n_enc, num_layers - n_enc)
            self.skip_weights = nn.Parameter(torch.ones(n_skip, dim))
        self.num_layers = num_layers

    def forward(self, x):
        B, T = x.shape
        h = self.embedding(x) + self.pos_embedding(torch.arange(T, device=x.device))
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)

        if self.use_skip:
            n_enc = self.num_layers // 2
            skips = []
            for i, block in enumerate(self.blocks):
                a, _ = block['attn'](block['ln1'](h), block['ln1'](h), block['ln1'](h), attn_mask=mask, is_causal=True)
                h = h + a
                h = h + block['mlp'](block['ln2'](h))
                if i < n_enc:
                    skips.append(h)
                elif skips:
                    skip = skips.pop()
                    si = i - n_enc
                    if si < self.skip_weights.size(0):
                        h = h + self.skip_weights[si] * skip
        else:
            for block in self.blocks:
                a, _ = block['attn'](block['ln1'](h), block['ln1'](h), block['ln1'](h), attn_mask=mask, is_causal=True)
                h = h + a
                h = h + block['mlp'](block['ln2'](h))

        return F.linear(self.ln_final(h), self.embedding.weight)

def train_and_eval(model, steps=500):
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    model.train()
    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, len(tokens) - SEQ - 1, (16,))
        x = torch.stack([tokens[i:i+SEQ] for i in idx])
        y = torch.stack([tokens[i+1:i+SEQ+1] for i in idx])
        loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    elapsed = time.time() - t0
    model.eval()
    total_loss = 0; count = 0
    with torch.no_grad():
        for start in range(0, len(tokens) - SEQ - 1, SEQ):
            x = tokens[start:start+SEQ].unsqueeze(0)
            y = tokens[start+1:start+SEQ+1].unsqueeze(0)
            loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
            total_loss += loss.item(); count += 1
    avg_loss = total_loss / count
    return avg_loss, avg_loss / math.log(2), elapsed

# =============================================================================
# EXPERIMENT 1: More Layers
# =============================================================================
print("\n--- Experiment 1: More Layers (Depth) ---")
print("All models: dim=64, mlp_mult=2, seq=64\n")

for n_layers in [1, 2, 3, 4, 6]:
    model = FlexModel(vocab_size, dim=64, num_layers=n_layers, mlp_mult=2, seq_len=SEQ)
    n_params = sum(p.numel() for p in model.parameters())
    loss, bpb, elapsed = train_and_eval(model, steps=500)
    print(f"  {n_layers} layers:  BPB={bpb:.4f}  params={n_params:>8,}  ({elapsed:.1f}s)")

print("""
  More layers = better BPB (up to a point).
  Each layer adds a "thinking step" for the model.
  In the competition: 9 layers (baseline) -> 11 layers (SOTA).
  But more layers = more parameters = needs better compression.
""")

# =============================================================================
# EXPERIMENT 2: Wider MLP
# =============================================================================
print("--- Experiment 2: Wider MLP (Width) ---")
print("All models: dim=64, 2 layers, seq=64\n")

for mlp_mult in [1, 2, 3, 4]:
    model = FlexModel(vocab_size, dim=64, num_layers=2, mlp_mult=mlp_mult, seq_len=SEQ)
    n_params = sum(p.numel() for p in model.parameters())
    loss, bpb, elapsed = train_and_eval(model, steps=500)
    print(f"  MLP {mlp_mult}x (hidden={64*mlp_mult:>3}):  BPB={bpb:.4f}  params={n_params:>8,}  ({elapsed:.1f}s)")

print("""
  Wider MLP = better BPB!
  The MLP is the "thinking" part of each transformer block.
  Wider MLP = more neurons to process information.

  Competition: 2x MLP (baseline) -> 3x MLP (SOTA).
  3x MLP was the single largest capacity contributor.
  Going from 2x to 3x was enabled by int6 quantization saving bytes.
""")

# =============================================================================
# EXPERIMENT 3: U-Net Skip Connections
# =============================================================================
print("--- Experiment 3: U-Net Skip Connections ---")
print("4-layer model with vs without skip connections\n")

model_no_skip = FlexModel(vocab_size, dim=64, num_layers=4, mlp_mult=2, seq_len=SEQ, use_skip=False)
loss1, bpb1, t1 = train_and_eval(model_no_skip, steps=500)
print(f"  Without skips:  BPB={bpb1:.4f}")

model_skip = FlexModel(vocab_size, dim=64, num_layers=4, mlp_mult=2, seq_len=SEQ, use_skip=True)
loss2, bpb2, t2 = train_and_eval(model_skip, steps=500)
print(f"  With U-Net skips:  BPB={bpb2:.4f}")
print(f"  Improvement: {bpb1 - bpb2:+.4f} BPB")

print("""
  U-NET SKIP CONNECTIONS:
  Split the layers into an "encoder" and "decoder" half.
  Skip connections connect encoder layer i to decoder layer (N-i).

  Layer 0 (encoder) ----skip----> Layer 3 (decoder)
  Layer 1 (encoder) ----skip----> Layer 2 (decoder)

  Why? Deeper layers can directly access early representations,
  preventing information loss through many layers.
  The competition baseline uses this architecture.
""")

# =============================================================================
# EXPERIMENT 4: Size vs Quality Tradeoff
# =============================================================================
print("--- Experiment 4: The Size vs Quality Tradeoff ---\n")

configs = [
    ("Small (2L, 2x MLP)", 2, 2),
    ("Medium (3L, 3x MLP)", 3, 3),
    ("Large (4L, 3x MLP)", 4, 3),
    ("XL (6L, 3x MLP)", 6, 3),
]

for name, layers, mlp in configs:
    model = FlexModel(vocab_size, dim=64, num_layers=layers, mlp_mult=mlp, seq_len=SEQ)
    n_params = sum(p.numel() for p in model.parameters())
    size_fp32 = n_params * 4
    size_int8 = n_params * 1
    size_int6 = int(n_params * 0.75)
    _, bpb, _ = train_and_eval(model, steps=500)
    print(f"  {name:25s}  BPB={bpb:.4f}  params={n_params:>8,}  fp32={size_fp32//1024:>4}KB  int6={size_int6//1024:>4}KB")

print("""
  THE CORE TRADEOFF:
  Bigger model = better BPB, but more bytes needed.

  In the competition (16MB limit):
  - Baseline: 9 layers, 2x MLP, int8+zlib = ~15.8MB  -> BPB 1.2244
  - SOTA:     11 layers, 3x MLP, int6+zstd = ~15.9MB -> BPB 1.1194

  Same budget, but clever quantization (int6 instead of int8)
  freed enough bytes to upgrade both depth AND width.
  This is why quantization enables architecture!

NEXT: Project 5 shows TRAINING TRICKS — weight decay, EMA, SWA.
""")
