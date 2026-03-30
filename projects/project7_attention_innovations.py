"""
PROJECT 7: Attention Innovations
=================================
Learn: RoPE, Partial RoPE, XSA, GQA

These are the attention-specific tricks that make the model's
"look at other tokens" mechanism more efficient and effective.

Run: python3 projects/project7_attention_innovations.py
"""

import math, time, torch, torch.nn as nn, torch.nn.functional as F

print("=" * 60)
print("PROJECT 7: Attention Innovations")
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
SEQ = 64; DIM = 64; HEADS = 4; HEAD_DIM = DIM // HEADS

def get_batch():
    idx = torch.randint(0, len(tokens)-SEQ-1, (16,))
    return (torch.stack([tokens[i:i+SEQ] for i in idx]),
            torch.stack([tokens[i+1:i+SEQ+1] for i in idx]))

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
# CONCEPT: How Attention Works (Quick Review)
# =============================================================================
print("""
--- Quick Review: How Attention Works ---

  For each token, attention asks: "Which other tokens should I pay
  attention to in order to predict what comes next?"

  1. Each token creates a QUERY (Q): "What am I looking for?"
  2. Each token creates a KEY (K):   "What do I contain?"
  3. Each token creates a VALUE (V): "What information do I provide?"

  Score = Q @ K^T  (how well does my query match each key?)
  Output = softmax(Score) @ V  (weighted sum of values)

  Multi-head attention: run this process multiple times in parallel
  with different Q/K/V projections (different "perspectives").
""")

# =============================================================================
# EXPERIMENT 1: RoPE vs Learned Position Embeddings
# =============================================================================
print("--- Experiment 1: Position Encoding ---")
print("""
  The model needs to know WHERE each token is in the sequence.
  Two approaches:

  LEARNED POSITIONS: Add a learnable vector for each position.
    Position 0 -> vector A, Position 1 -> vector B, etc.
    Simple but can't generalize to unseen lengths.

  RoPE (Rotary Position Embeddings): ROTATE the Q and K vectors
    based on position. Nearby tokens have similar rotations.
    More elegant, better generalization.
""")

def apply_rope(x, seq_len, head_dim, rope_dims=None):
    """Apply Rotary Position Embeddings to Q or K."""
    if rope_dims is None:
        rope_dims = head_dim
    dim_to_rotate = min(rope_dims, head_dim)
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim_to_rotate, 2, dtype=torch.float32) / dim_to_rotate))
    t = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (seq_len, dim/2)
    cos = freqs.cos()[None, None, :, :]  # (1, 1, seq_len, dim/2)
    sin = freqs.sin()[None, None, :, :]

    # Split into dimensions to rotate and dimensions to keep
    x_rot = x[..., :dim_to_rotate]
    x_pass = x[..., dim_to_rotate:]

    # Apply rotation
    half = dim_to_rotate // 2
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    x_rotated = torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], dim=-1)

    return torch.cat([x_rotated, x_pass], dim=-1)


class CustomAttention(nn.Module):
    """Attention with configurable position encoding, GQA, and XSA."""
    def __init__(self, dim, num_heads, num_kv_heads=None, pos_type='learned',
                 rope_dims=None, use_xsa=False):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = dim // num_heads
        self.pos_type = pos_type
        self.rope_dims = rope_dims
        self.use_xsa = use_xsa

        self.q_proj = nn.Linear(dim, dim, bias=False)
        kv_dim = self.num_kv_heads * self.head_dim
        self.k_proj = nn.Linear(dim, kv_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q = self.q_proj(x).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Apply position encoding
        if self.pos_type == 'rope':
            q = apply_rope(q, T, self.head_dim)
            k = apply_rope(k, T, self.head_dim)
        elif self.pos_type == 'partial_rope':
            q = apply_rope(q, T, self.head_dim, rope_dims=self.rope_dims)
            k = apply_rope(k, T, self.head_dim, rope_dims=self.rope_dims)

        # GQA: repeat KV heads if needed
        if self.num_kv_heads < self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        # Standard causal attention
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # XSA: subtract self-value projection
        if self.use_xsa:
            # For each token, remove the component aligned with its own value
            v_for_xsa = v  # (B, H, T, D)
            y_t = y.transpose(1, 2)  # (B, T, H, D)
            v_t = v_for_xsa.transpose(1, 2)  # (B, T, H, D)
            vn = F.normalize(v_t, dim=-1)
            proj = (y_t * vn).sum(dim=-1, keepdim=True) * vn
            y = (y_t - proj).transpose(1, 2)

        y = y.transpose(1, 2).contiguous().reshape(B, T, D)
        return self.out_proj(y)


class FlexAttnModel(nn.Module):
    def __init__(self, pos_type='learned', num_kv_heads=4, rope_dims=None, use_xsa=False):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, DIM)
        self.pos = nn.Embedding(SEQ, DIM) if pos_type == 'learned' else None
        self.blocks = nn.ModuleList()
        for i in range(3):
            block_xsa = use_xsa and (i >= 1)  # XSA on last 2 layers only
            self.blocks.append(nn.ModuleDict({
                'ln1': nn.LayerNorm(DIM), 'ln2': nn.LayerNorm(DIM),
                'attn': CustomAttention(DIM, HEADS, num_kv_heads, pos_type, rope_dims, block_xsa),
                'mlp': nn.Sequential(nn.Linear(DIM, DIM*3), nn.ReLU(), nn.Linear(DIM*3, DIM)),
            }))
        self.ln = nn.LayerNorm(DIM)

    def forward(self, x):
        B, T = x.shape
        h = self.emb(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(T, device=x.device))
        for b in self.blocks:
            h = h + b['attn'](b['ln1'](h))
            h = h + b['mlp'](b['ln2'](h))
        return F.linear(self.ln(h), self.emb.weight)

def train_and_eval(model, steps=500):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.04)
    model.train()
    for step in range(steps):
        x, y = get_batch()
        loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    return evaluate(model) / math.log(2)

# Learned vs RoPE
for pos_type, label in [('learned', 'Learned positions'), ('rope', 'RoPE (full)')]:
    bpb = train_and_eval(FlexAttnModel(pos_type=pos_type))
    print(f"  {label:25s}  BPB={bpb:.4f}")

print("""
  RoPE encodes position through ROTATION of Q and K vectors.
  Nearby positions have similar rotations, distant ones are different.
  This gives the model a natural sense of "distance" between tokens.
""")

# =============================================================================
# EXPERIMENT 2: Partial RoPE
# =============================================================================
print("\n--- Experiment 2: Partial RoPE ---")
print("""
  Partial RoPE: only apply rotation to SOME dimensions.
  The rest attend WITHOUT position information.

  Why? Small models may not have enough capacity to use
  positional encoding in all dimensions effectively.
  Freeing some dims for position-invariant patterns helps.
""")

for rope_dims, label in [(16, 'RoPE 16/16 (full)'), (8, 'Partial RoPE 8/16'), (4, 'Partial RoPE 4/16')]:
    bpb = train_and_eval(FlexAttnModel(pos_type='partial_rope', rope_dims=rope_dims))
    print(f"  {label:25s}  BPB={bpb:.4f}")

print("""
  With partial RoPE, some attention dimensions track position
  while others are free to learn position-INDEPENDENT patterns:
  - "cat" and "kitten" are similar regardless of position
  - Syntax patterns that don't depend on exact position

  Competition: 16 of 64 dims get RoPE (only 25%).
""")

# =============================================================================
# EXPERIMENT 3: GQA (Grouped Query Attention)
# =============================================================================
print("\n--- Experiment 3: GQA (Grouped Query Attention) ---")
print("""
  Standard attention: each head has its own Q, K, and V projections.
  GQA: multiple Q heads SHARE the same K and V projections.

  4 Q heads with 4 KV heads = standard (no sharing)
  4 Q heads with 2 KV heads = GQA (2 Q heads share each KV pair)
  4 Q heads with 1 KV head  = MQA (all Q heads share one KV pair)

  Why? K and V take a lot of parameters. Sharing saves space
  without much quality loss. The saved bytes can fund a wider MLP.
""")

for kv_heads, label in [(4, '4 KV heads (standard)'), (2, '2 KV heads (GQA)  '), (1, '1 KV head  (MQA)  ')]:
    model = FlexAttnModel(pos_type='rope', num_kv_heads=kv_heads)
    n_params = sum(p.numel() for p in model.parameters())
    bpb = train_and_eval(model)
    print(f"  {label}  BPB={bpb:.4f}  params={n_params:,}")

print("""
  GQA with 2 KV heads saves parameters with minimal quality loss.
  Competition baseline uses 8 Q heads + 4 KV heads (GQA).
  The saved parameters go toward wider MLPs.
""")

# =============================================================================
# EXPERIMENT 4: XSA (eXclusive Self-Attention)
# =============================================================================
print("\n--- Experiment 4: XSA (eXclusive Self-Attention) ---")
print("""
  Standard attention lets each token attend to ITSELF.
  But this is redundant — the token already knows its own value!

  XSA removes this self-reference:
    output = attention_output - projection_onto_self_value

  This forces attention to learn from OTHER tokens only.
  Applied only to the DEEPEST layers (where self-bias is highest).
""")

for use_xsa, label in [(False, 'Standard attention'), (True, 'With XSA (last 2 layers)')]:
    bpb = train_and_eval(FlexAttnModel(pos_type='rope', use_xsa=use_xsa))
    print(f"  {label:30s}  BPB={bpb:.4f}")

print("""
  XSA subtracts the self-value component from attention output:

    Standard: output = 0.3*self + 0.2*token_A + 0.15*token_B + ...
    XSA:      output =           0.2*token_A + 0.15*token_B + ...
                       ^^^^^^^^^ self-reference removed

  The model is forced to capture information from OTHER tokens.
  Research paper (arXiv:2603.09078) showed self-bias increases
  with layer depth, so XSA is most effective on the last layers.
  Competition: XSA on last 4 of 11 layers.
""")

# =============================================================================
# KEY TAKEAWAYS
# =============================================================================
print("=" * 60)
print("KEY TAKEAWAYS")
print("=" * 60)
print("""
1. RoPE (Rotary Position Embeddings):
   Encodes position by rotating Q and K vectors.
   Gives natural sense of token distance.

2. PARTIAL RoPE (only 25% of dims):
   Frees 75% of dims for position-independent patterns.
   Counterintuitively, LESS position encoding = BETTER predictions.

3. GQA (Grouped Query Attention):
   Multiple Q heads share K/V projections. Saves parameters.
   Competition: 8 Q heads, 4 KV heads (50% sharing).

4. XSA (eXclusive Self-Attention):
   Remove self-referential attention (redundant - token knows itself).
   Forces model to learn from OTHER tokens. Applied to deep layers.

NEXT: Project 8 puts EVERYTHING TOGETHER into one model!
""")
