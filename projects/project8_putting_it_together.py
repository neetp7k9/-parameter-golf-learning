"""
PROJECT 8: Putting It All Together
====================================
Learn: Stack ALL techniques, QAT, measure cumulative improvement

This is the final project! We build one model with EVERY technique
from Projects 1-7, add QAT (Quantization-Aware Training), and
measure how much each technique contributes.

Run: python3 projects/project8_putting_it_together.py
"""

import io, math, time, zlib, torch, torch.nn as nn, torch.nn.functional as F

print("=" * 60)
print("PROJECT 8: Putting It All Together")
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
    "the rain in spain falls mainly on the plain all that glitters is not gold not all "
    "those who wander are lost the only thing we have to fear is fear itself "
) * 5
chars = sorted(set(TEXT))
vocab_size = len(chars)
c2i = {ch: i for i, ch in enumerate(chars)}
tokens = torch.tensor([c2i[ch] for ch in TEXT], dtype=torch.long)
SEQ = 64; DIM = 64; HEADS = 4; HEAD_DIM = DIM // HEADS; KV_HEADS = 2

def get_batch():
    idx = torch.randint(0, len(tokens)-SEQ-1, (16,))
    return (torch.stack([tokens[i:i+SEQ] for i in idx]),
            torch.stack([tokens[i+1:i+SEQ+1] for i in idx]))

# =============================================================================
# The Full Model: Every Technique Combined
# =============================================================================

def apply_partial_rope(x, seq_len, head_dim, rope_dims=4):
    """Partial RoPE: only rotate first rope_dims dimensions."""
    rd = min(rope_dims, head_dim)
    inv_freq = 1.0 / (10000 ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
    t = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    x_rot, x_pass = x[..., :rd], x[..., rd:]
    half = rd // 2
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    x_rotated = torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], dim=-1)
    return torch.cat([x_rotated, x_pass], dim=-1)

class SmearGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(dim))
    def forward(self, x):
        g = torch.sigmoid(self.gate)[None, None, :]
        x_prev = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
        return (1 - g) * x + g * x_prev

class BigramHash(nn.Module):
    def __init__(self, buckets, dim, out_dim):
        super().__init__()
        self.buckets = buckets
        self.embed = nn.Embedding(buckets, dim)
        self.proj = nn.Linear(dim, out_dim, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.05))
        nn.init.zeros_(self.embed.weight)
    def forward(self, ids):
        t = ids.int()
        h = torch.zeros_like(t)
        h[:, 1:] = (36313 * t[:, 1:] ^ 27191 * t[:, :-1]) % (self.buckets - 1)
        h[:, 0] = self.buckets - 1
        return self.proj(self.embed(h.long())) * self.scale

class FullAttention(nn.Module):
    def __init__(self, dim, num_heads, kv_heads, use_xsa=False, rope_dims=4):
        super().__init__()
        self.num_heads = num_heads
        self.kv_heads = kv_heads
        self.head_dim = dim // num_heads
        self.use_xsa = use_xsa
        self.rope_dims = rope_dims
        self.q = nn.Linear(dim, dim, bias=False)
        kv_dim = kv_heads * self.head_dim
        self.k = nn.Linear(dim, kv_dim, bias=False)
        self.v = nn.Linear(dim, kv_dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q = self.q(x).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).reshape(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).reshape(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        q = apply_partial_rope(q, T, self.head_dim, self.rope_dims)
        k = apply_partial_rope(k, T, self.head_dim, self.rope_dims)
        if self.kv_heads < self.num_heads:
            rep = self.num_heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.use_xsa:
            y_t = y.transpose(1, 2)
            v_t = v.transpose(1, 2)
            vn = F.normalize(v_t, dim=-1)
            proj = (y_t * vn).sum(dim=-1, keepdim=True) * vn
            y = (y_t - proj).transpose(1, 2)
        return self.out(y.transpose(1, 2).contiguous().reshape(B, T, D))

class FullModel(nn.Module):
    """The complete model with ALL techniques from Projects 1-7."""
    def __init__(self, num_layers=4, mlp_mult=3, use_smear=True, use_bigram=True,
                 use_xsa=True, rope_dims=4, kv_heads=2, use_skip=True, qat=False):
        super().__init__()
        self.qat = qat
        self.emb = nn.Embedding(vocab_size, DIM)
        self.smear = SmearGate(DIM) if use_smear else nn.Identity()
        self.bigram = BigramHash(256, 16, DIM) if use_bigram else None
        self.blocks = nn.ModuleList()
        for i in range(num_layers):
            block_xsa = use_xsa and (i >= num_layers - 2)
            ln_scale = 1.0 / math.sqrt(i + 1)
            block = nn.ModuleDict({
                'ln1': nn.LayerNorm(DIM), 'ln2': nn.LayerNorm(DIM),
                'attn': FullAttention(DIM, HEADS, kv_heads, block_xsa, rope_dims),
                'fc_up': nn.Linear(DIM, DIM * mlp_mult, bias=False),
                'fc_down': nn.Linear(DIM * mlp_mult, DIM, bias=False),
            })
            block.ln_scale_val = ln_scale
            self.blocks.append(block)
        self.ln = nn.LayerNorm(DIM)
        self.num_layers = num_layers
        self.use_skip = use_skip
        if use_skip:
            n_enc = num_layers // 2
            self.skip_weights = nn.Parameter(torch.ones(min(n_enc, num_layers - n_enc), DIM))

    def forward(self, x):
        B, T = x.shape
        h = self.emb(x)
        if self.bigram is not None:
            h = h + self.bigram(x)
        h = self.smear(h)

        if self.use_skip:
            n_enc = self.num_layers // 2
            skips = []
            for i, b in enumerate(self.blocks):
                ln_s = b.ln_scale_val
                a = b['attn'](b['ln1'](h) * ln_s)
                h = h + a
                # MLP with LeakyReLU(0.5)²
                up = b['fc_up'](b['ln2'](h) * ln_s)
                act = F.leaky_relu(up, negative_slope=0.5).square()
                # QAT: simulate int6 noise during training
                if self.qat and self.training:
                    w = b['fc_down'].weight
                    with torch.no_grad():
                        row_max = w.abs().amax(dim=1)
                        scale = (row_max / 31.0).clamp(min=1.0/31)
                        w_q = (torch.clamp(torch.round(w / scale[:, None]), -31, 31) * scale[:, None])
                    fake_w = w + (w_q - w).detach()  # STE trick
                    h = h + F.linear(act, fake_w)
                else:
                    h = h + b['fc_down'](act)
                if i < n_enc:
                    skips.append(h)
                elif skips:
                    si = i - n_enc
                    if si < self.skip_weights.size(0):
                        h = h + self.skip_weights[si] * skips.pop()
        else:
            for b in self.blocks:
                h = h + b['attn'](b['ln1'](h))
                up = b['fc_up'](b['ln2'](h))
                h = h + b['fc_down'](F.leaky_relu(up, 0.5).square())
        return F.linear(self.ln(h), self.emb.weight)

def evaluate_model(model, use_sliding=False, stride=8):
    model.eval()
    if not use_sliding:
        total = 0; count = 0
        with torch.no_grad():
            for s in range(0, len(tokens)-SEQ-1, SEQ):
                x = tokens[s:s+SEQ].unsqueeze(0)
                y = tokens[s+1:s+SEQ+1].unsqueeze(0)
                total += F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1)).item()
                count += 1
        return total / count
    else:
        total = 0; count = 0
        with torch.no_grad():
            for s in range(0, len(tokens)-SEQ-1, stride):
                end = min(s+SEQ, len(tokens)-1)
                l = end - s
                if l < stride: break
                x = tokens[s:s+l].unsqueeze(0)
                y = tokens[s+1:s+l+1].unsqueeze(0)
                per_tok = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1), reduction='none')
                scored = per_tok if s == 0 else per_tok[-stride:]
                total += scored.sum().item(); count += scored.numel()
        return total / count

def train_model(model, steps=600, use_ema=True, use_warmdown=True, wd=0.04):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=wd)
    ema = {k: v.clone() for k, v in model.state_dict().items()} if use_ema else None
    model.train()
    for step in range(steps):
        # Warmdown LR
        if use_warmdown and step >= steps * 0.5:
            scale = max((steps - step) / (steps * 0.5), 0.0)
            for pg in opt.param_groups: pg['lr'] = 3e-4 * scale
        x, y = get_batch()
        loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if ema is not None:
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema[k].mul_(0.997).add_(v, alpha=0.003)
    if ema is not None:
        model.load_state_dict(ema)
    return model

def quantize_int6(state_dict, skip_emb=True):
    new_sd = {}; total_bytes = 0
    for name, t in state_dict.items():
        if skip_emb and 'emb' in name and t.ndim == 2:
            new_sd[name] = t.half().float()
            total_bytes += t.numel() * 2
        elif t.is_floating_point() and t.ndim == 2 and t.numel() > 50:
            row_max = t.float().abs().amax(dim=1).clamp(min=1e-8)
            scale = row_max / 31.0
            q = torch.clamp(torch.round(t.float() / scale[:, None]), -31, 31)
            new_sd[name] = (q * scale[:, None]).to(t.dtype)
            total_bytes += q.numel() + scale.numel() * 2
        else:
            new_sd[name] = t.clone()
            total_bytes += t.numel() * t.element_size()
    return new_sd, total_bytes

# =============================================================================
# BUILD THE ABLATION TABLE
# =============================================================================

print("\n--- Building the Complete Ablation Table ---")
print("Starting from a basic model and adding each technique one by one.\n")

STEPS = 600

configs = [
    ("Baseline (2L, relu, no tricks)",
     dict(num_layers=2, mlp_mult=2, use_smear=False, use_bigram=False,
          use_xsa=False, rope_dims=16, kv_heads=4, use_skip=False, qat=False),
     dict(use_ema=False, use_warmdown=False, wd=0.0),
     dict(use_sliding=False, quant=False)),

    ("+ 4 layers + 3x MLP + U-Net skip",
     dict(num_layers=4, mlp_mult=3, use_smear=False, use_bigram=False,
          use_xsa=False, rope_dims=16, kv_heads=4, use_skip=True, qat=False),
     dict(use_ema=False, use_warmdown=False, wd=0.0),
     dict(use_sliding=False, quant=False)),

    ("+ Weight Decay (0.04)",
     dict(num_layers=4, mlp_mult=3, use_smear=False, use_bigram=False,
          use_xsa=False, rope_dims=16, kv_heads=4, use_skip=True, qat=False),
     dict(use_ema=False, use_warmdown=False, wd=0.04),
     dict(use_sliding=False, quant=False)),

    ("+ EMA + Warmdown",
     dict(num_layers=4, mlp_mult=3, use_smear=False, use_bigram=False,
          use_xsa=False, rope_dims=16, kv_heads=4, use_skip=True, qat=False),
     dict(use_ema=True, use_warmdown=True, wd=0.04),
     dict(use_sliding=False, quant=False)),

    ("+ SmearGate + BigramHash",
     dict(num_layers=4, mlp_mult=3, use_smear=True, use_bigram=True,
          use_xsa=False, rope_dims=16, kv_heads=4, use_skip=True, qat=False),
     dict(use_ema=True, use_warmdown=True, wd=0.04),
     dict(use_sliding=False, quant=False)),

    ("+ Partial RoPE + GQA + XSA",
     dict(num_layers=4, mlp_mult=3, use_smear=True, use_bigram=True,
          use_xsa=True, rope_dims=4, kv_heads=2, use_skip=True, qat=False),
     dict(use_ema=True, use_warmdown=True, wd=0.04),
     dict(use_sliding=False, quant=False)),

    ("+ Sliding Window Eval",
     dict(num_layers=4, mlp_mult=3, use_smear=True, use_bigram=True,
          use_xsa=True, rope_dims=4, kv_heads=2, use_skip=True, qat=False),
     dict(use_ema=True, use_warmdown=True, wd=0.04),
     dict(use_sliding=True, quant=False)),

    ("+ Int6 Quantization + FP16 Embed",
     dict(num_layers=4, mlp_mult=3, use_smear=True, use_bigram=True,
          use_xsa=True, rope_dims=4, kv_heads=2, use_skip=True, qat=False),
     dict(use_ema=True, use_warmdown=True, wd=0.04),
     dict(use_sliding=True, quant=True)),

    ("+ QAT (full stack)",
     dict(num_layers=4, mlp_mult=3, use_smear=True, use_bigram=True,
          use_xsa=True, rope_dims=4, kv_heads=2, use_skip=True, qat=True),
     dict(use_ema=True, use_warmdown=True, wd=0.04),
     dict(use_sliding=True, quant=True)),
]

results = []
prev_bpb = None
print(f"{'Config':<40} {'BPB':>8} {'Delta':>8} {'Params':>8}")
print("-" * 70)

for name, model_cfg, train_cfg, eval_cfg in configs:
    model = FullModel(**model_cfg)
    n_params = sum(p.numel() for p in model.parameters())
    model = train_model(model, steps=STEPS, **train_cfg)

    if eval_cfg.get('quant'):
        sd_q, q_bytes = quantize_int6(model.state_dict())
        model.load_state_dict(sd_q)

    bpb_val = evaluate_model(model, use_sliding=eval_cfg.get('use_sliding', False)) / math.log(2)
    delta = f"{bpb_val - prev_bpb:+.4f}" if prev_bpb is not None else "  base"
    prev_bpb = bpb_val
    results.append((name, bpb_val, n_params))
    print(f"  {name:<38} {bpb_val:>8.4f} {delta:>8} {n_params:>8,}")

# =============================================================================
# FINAL REPORT CARD
# =============================================================================
print("\n" + "=" * 60)
print("FINAL REPORT CARD")
print("=" * 60)

baseline_bpb = results[0][1]
final_bpb = results[-1][1]
total_improvement = baseline_bpb - final_bpb

print(f"""
  Starting BPB (basic model):  {baseline_bpb:.4f}
  Final BPB (all techniques):  {final_bpb:.4f}
  Total improvement:           {total_improvement:+.4f} BPB ({total_improvement/baseline_bpb*100:.1f}% better)

  TECHNIQUE STACK (in order of addition):
""")

for i, (name, bpb, params) in enumerate(results):
    bar_len = int((baseline_bpb - bpb) / total_improvement * 30) if total_improvement > 0 else 0
    bar = "#" * bar_len
    print(f"    {name:<38} BPB={bpb:.4f}  {bar}")

print(f"""
  NOTE: On this tiny dataset (1800 chars, 600 steps), some techniques
  may show noise or even hurt. This is EXPECTED — these techniques
  were designed for 8 BILLION tokens on H100 GPUs. On tiny data,
  regularization (WD, EMA) can hurt because there's little to
  regularize against. On real data, every technique helps.

  Every technique contributes on real data. The power is in STACKING:
  - Architecture (layers, MLP width, GQA, XSA, Partial RoPE)
  - Embeddings (SmearGate, BigramHash)
  - Training (weight decay, EMA, warmdown)
  - Evaluation (sliding window)
  - Compression (int6 quantization, FP16 embedding)
  - QAT (train with fake quantization noise)

  In the real competition, this same stack takes BPB from
  1.2244 (baseline) to 1.1194 (SOTA) on 8B tokens of web text.
  The principles are identical — just scaled up!
""")

print("=" * 60)
print("CONGRATULATIONS! You've completed all 8 projects!")
print("=" * 60)
print("""
  You now understand every major technique in the Parameter Golf
  competition. Here's what to do next:

  1. Get the real FineWeb data (when off VPN or on Runpod)
  2. Run the actual competition train_gpt.py
  3. Apply what you learned to push for a better BPB score

  The knowledge base (knowledge-base.html) has detailed info
  about every PR and technique. The battle plan (index.html)
  has the step-by-step competition strategy.

  Good luck!
""")
