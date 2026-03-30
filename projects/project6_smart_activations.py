"""
PROJECT 6: Smart Activations & Embeddings
==========================================
Learn: relu² vs LeakyReLU², SmearGate, BigramHash

Small architectural changes that make the model smarter
without adding much size.

Run: python3 projects/project6_smart_activations.py
"""

import math, time, torch, torch.nn as nn, torch.nn.functional as F

print("=" * 60)
print("PROJECT 6: Smart Activations & Embeddings")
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

def get_batch():
    idx = torch.randint(0, len(tokens)-SEQ-1, (16,))
    x = torch.stack([tokens[i:i+SEQ] for i in idx])
    y = torch.stack([tokens[i+1:i+SEQ+1] for i in idx])
    return x, y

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

# =============================================================================
# EXPERIMENT 1: Activation Functions - relu vs relu² vs leaky_relu²
# =============================================================================
print("\n--- Experiment 1: Activation Functions ---")
print("""
  The MLP in each transformer block has an "activation function"
  that introduces non-linearity (otherwise the model is just
  matrix multiplication and can't learn complex patterns).

  relu(x)         = max(0, x)           -- kills all negatives
  relu(x)²        = max(0, x)²          -- kills negatives, then squares
  leaky_relu(x)²  = leaky(x, 0.5)²     -- keeps negatives (scaled), then squares
""")

class ModelWithActivation(nn.Module):
    def __init__(self, activation='relu'):
        super().__init__()
        self.activation = activation
        self.emb = nn.Embedding(vocab_size, 64)
        self.pos = nn.Embedding(SEQ, 64)
        self.blocks = nn.ModuleList()
        for _ in range(3):
            self.blocks.append(nn.ModuleDict({
                'ln1': nn.LayerNorm(64), 'ln2': nn.LayerNorm(64),
                'attn': nn.MultiheadAttention(64, 4, batch_first=True, dropout=0.0),
                'fc_up': nn.Linear(64, 192),   # 3x MLP
                'fc_down': nn.Linear(192, 64),
            }))
        self.ln = nn.LayerNorm(64)

    def _activate(self, x):
        if self.activation == 'relu':
            return F.relu(x)
        elif self.activation == 'relu_sq':
            return F.relu(x).square()
        elif self.activation == 'leaky_relu_sq':
            return F.leaky_relu(x, negative_slope=0.5).square()
        elif self.activation == 'gelu':
            return F.gelu(x)

    def forward(self, x):
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device))
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        for b in self.blocks:
            a, _ = b['attn'](b['ln1'](h), b['ln1'](h), b['ln1'](h), attn_mask=mask, is_causal=True)
            h = h + a
            mlp_out = b['fc_down'](self._activate(b['fc_up'](b['ln2'](h))))
            h = h + mlp_out
        return F.linear(self.ln(h), self.emb.weight)

for act_name in ['relu', 'relu_sq', 'leaky_relu_sq', 'gelu']:
    model = ModelWithActivation(activation=act_name)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.04)
    model.train()

    # Count dead neurons during training
    dead_count = 0; total_count = 0
    for step in range(500):
        x, y = get_batch()
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()

        # Check for dead neurons on last 50 steps
        if step >= 450:
            with torch.no_grad():
                for b in model.blocks:
                    activations = model._activate(b['fc_up'](b['ln2'](model.emb(x) + model.pos(torch.arange(SEQ)))))
                    dead_count += (activations.abs().sum(dim=(0,1)) < 1e-6).sum().item()
                    total_count += activations.size(-1)

    bpb = evaluate(model) / math.log(2)
    dead_pct = dead_count / max(total_count, 1) * 100
    label = {
        'relu': 'ReLU          max(0, x)',
        'relu_sq': 'ReLU²         max(0, x)²',
        'leaky_relu_sq': 'LeakyReLU²    leaky(x,0.5)²',
        'gelu': 'GELU          smooth approx',
    }[act_name]
    print(f"  {label:35s}  BPB={bpb:.4f}  dead_neurons={dead_pct:.1f}%")

print("""
  KEY FINDING: LeakyReLU(0.5)² prevents dead neurons!

  relu:           If input < 0, output = 0. Gradient = 0.
                  The neuron is PERMANENTLY DEAD. Never learns again.

  relu²:          Same problem. Dead neurons squared are still dead.

  leaky_relu(0.5)²: If input < 0, output = (0.5 * input)².
                    Still non-negative (because of squaring).
                    But gradient flows! Neuron can RECOVER.

  In the competition, this one-line change gave -0.003 BPB.
  In a small model (1536 MLP neurons), every neuron counts!
""")

# =============================================================================
# EXPERIMENT 2: SmearGate
# =============================================================================
print("--- Experiment 2: SmearGate ---")
print("""
  SmearGate blends each token's embedding with the PREVIOUS token.
  This gives the model free "bigram" (word pair) information
  without needing attention to discover it.

  output = (1 - gate) * current_token + gate * previous_token
  gate is learned per-dimension (512 learnable parameters)
""")

class SmearGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(dim))  # Init: sigmoid(0) = 0.5

    def forward(self, x):
        g = torch.sigmoid(self.gate)[None, None, :]  # (1, 1, dim)
        x_prev = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
        return (1 - g) * x + g * x_prev

class ModelWithSmearGate(nn.Module):
    def __init__(self, use_smear=False):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 64)
        self.pos = nn.Embedding(SEQ, 64)
        self.smear = SmearGate(64) if use_smear else nn.Identity()
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=192, batch_first=True, dropout=0.0, norm_first=True
        ) for _ in range(3)])
        self.ln = nn.LayerNorm(64)
    def forward(self, x):
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device))
        h = self.smear(h)  # <-- SmearGate applied here, before transformer blocks
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        for b in self.blocks: h = b(h, src_mask=mask, is_causal=True)
        return F.linear(self.ln(h), self.emb.weight)

for use_smear, label in [(False, "Without SmearGate"), (True, "With SmearGate   ")]:
    model = ModelWithSmearGate(use_smear=use_smear)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.04)
    model.train()
    for step in range(500):
        x, y = get_batch()
        loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    bpb = evaluate(model) / math.log(2)
    extra = sum(p.numel() for p in model.smear.parameters()) if use_smear else 0
    print(f"  {label}:  BPB={bpb:.4f}  (extra params: {extra})")

print("""
  SmearGate gives the model "free" previous-token information
  at the embedding layer — before attention even starts.
  Cost: only 64 extra parameters (the gate values).
""")

# =============================================================================
# EXPERIMENT 3: BigramHash
# =============================================================================
print("--- Experiment 3: BigramHash ---")
print("""
  BigramHash maps PAIRS of consecutive tokens to learned embeddings.
  ("t","h") -> embedding #1234, ("h","e") -> embedding #567, etc.

  Uses a hash function: hash(prev_token, curr_token) -> bucket
  Then looks up a learned embedding for that bucket.
""")

class BigramHash(nn.Module):
    def __init__(self, num_buckets, dim, out_dim):
        super().__init__()
        self.num_buckets = num_buckets
        self.embed = nn.Embedding(num_buckets, dim)
        self.proj = nn.Linear(dim, out_dim, bias=False) if dim != out_dim else nn.Identity()
        self.scale = nn.Parameter(torch.tensor(0.05))
        nn.init.zeros_(self.embed.weight)

    def forward(self, token_ids):
        t = token_ids.int()
        hashes = torch.zeros_like(t)
        hashes[:, 1:] = (36313 * t[:, 1:] ^ 27191 * t[:, :-1]) % (self.num_buckets - 1)
        hashes[:, 0] = self.num_buckets - 1  # No previous token for position 0
        h = self.embed(hashes.long())
        return self.proj(h) * self.scale

class ModelWithBigram(nn.Module):
    def __init__(self, use_bigram=False, num_buckets=256):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 64)
        self.pos = nn.Embedding(SEQ, 64)
        self.bigram = BigramHash(num_buckets, 32, 64) if use_bigram else None
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=192, batch_first=True, dropout=0.0, norm_first=True
        ) for _ in range(3)])
        self.ln = nn.LayerNorm(64)
    def forward(self, x):
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device))
        if self.bigram is not None:
            h = h + self.bigram(x)  # Add bigram embedding
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        for b in self.blocks: h = b(h, src_mask=mask, is_causal=True)
        return F.linear(self.ln(h), self.emb.weight)

for buckets_desc in [(0, "No BigramHash"), (128, "BigramHash(128)"), (512, "BigramHash(512)")]:
    n_buckets, label = buckets_desc
    model = ModelWithBigram(use_bigram=(n_buckets > 0), num_buckets=max(n_buckets, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.04)
    model.train()
    for step in range(500):
        x, y = get_batch()
        loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    bpb = evaluate(model) / math.log(2)
    extra = sum(p.numel() for p in model.bigram.parameters()) if model.bigram else 0
    print(f"  {label:20s}:  BPB={bpb:.4f}  (extra params: {extra:,})")

print("""
  BigramHash captures "which pairs of characters often appear together."
  More buckets = fewer hash collisions = cleaner signal.

  Competition: BigramHash(2048-10240, dim=128) is standard.
  Combined with SmearGate, they provide dual bigram context.
""")

# =============================================================================
# KEY TAKEAWAYS
# =============================================================================
print("=" * 60)
print("KEY TAKEAWAYS")
print("=" * 60)
print("""
1. LeakyReLU(0.5)² PREVENTS DEAD NEURONS.
   relu² permanently kills neurons with negative inputs.
   leaky_relu(0.5)² keeps them alive via squaring of scaled negatives.
   One-line change, -0.003 BPB in the competition.

2. SmearGate gives FREE BIGRAM CONTEXT.
   Blends current token embedding with previous token.
   Only ~512 extra parameters. Applied before transformer blocks.

3. BigramHash CAPTURES WORD PAIRS.
   Hash function maps (prev, current) to learned embedding.
   More buckets = fewer collisions = better signal.
   Combined with SmearGate for dual bigram pathways.

NEXT: Project 7 shows ATTENTION INNOVATIONS — RoPE, Partial RoPE,
      XSA, and GQA.
""")
