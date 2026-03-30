"""
PROJECT 1: Hello Transformer
=============================
Learn: What is a transformer? What is loss? What is BPB?

This project trains a small language model on your laptop.
We use TinyShakespeare (~1MB of text) so training takes ~5 minutes on CPU.

After running this, you will understand:
  1. How a transformer reads text and predicts the next token
  2. What "loss" means (how wrong the model's predictions are)
  3. What "BPB" means (bits per byte - the competition metric)
  4. How training makes the model better over time

Run: python3 projects/project1_hello_transformer.py
"""

import math
import os
import time
import urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# STEP 1: Download Training Data
# =============================================================================
# We use TinyShakespeare (~1MB, ~1M chars) - a much richer dataset that lets
# the model learn real English patterns, punctuation, and structure.

print("=" * 60)
print("PROJECT 1: Hello Transformer")
print("=" * 60)

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "tinyshakespeare.txt")

os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)

if not os.path.exists(DATA_PATH):
    print("Downloading TinyShakespeare dataset...")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    print("Download complete!")
else:
    print("Using cached TinyShakespeare dataset.")

TEXT = open(DATA_PATH, "r").read()

# =============================================================================
# STEP 2: Tokenization (converting text to numbers)
# =============================================================================
# The model doesn't read letters - it reads numbers.
# We create a simple character-level tokenizer.

print("\n--- STEP 1: Tokenization ---")

# Build vocabulary from all unique characters
chars = sorted(set(TEXT))
vocab_size = len(chars)
char_to_id = {ch: i for i, ch in enumerate(chars)}
id_to_char = {i: ch for i, ch in enumerate(chars)}

# Convert text to numbers
tokens = torch.tensor([char_to_id[ch] for ch in TEXT], dtype=torch.long)

print(f"Text length: {len(TEXT)} characters")
print(f"Vocabulary size: {vocab_size} unique characters")
print(f"Characters: {''.join(chars)}")
print(f"\nExample: 'hello' -> {[char_to_id[c] for c in 'hello']}")
print(f"Example: {[char_to_id[c] for c in 'hello']} -> {''.join(id_to_char[i] for i in [char_to_id[c] for c in 'hello'])}")

# =============================================================================
# STEP 3: Build a Tiny Transformer
# =============================================================================
# This is the SAME architecture as the Parameter Golf baseline,
# just much smaller so it trains fast on CPU.

print("\n--- STEP 2: Build Model ---")


class TinyTransformer(nn.Module):
    """
    A minimal transformer language model.

    How it works:
    1. EMBEDDING: Convert token IDs (numbers) into vectors (lists of numbers)
    2. TRANSFORMER BLOCKS: Process vectors through attention + MLP layers
    3. OUTPUT HEAD: Convert vectors back to predictions over vocabulary

    Each transformer block has:
    - ATTENTION: "Look at other tokens to understand context"
    - MLP: "Think about what you've seen and transform it"
    """

    def __init__(self, vocab_size, dim=128, num_heads=4, num_layers=3, seq_len=128):
        super().__init__()
        self.seq_len = seq_len

        # EMBEDDING: token ID -> vector
        # Like a dictionary: token #5 -> [0.1, -0.3, 0.8, ...]
        self.embedding = nn.Embedding(vocab_size, dim)

        # POSITION ENCODING: tells the model WHERE each token is in the sequence
        # Without this, "the cat sat" and "sat cat the" would look the same
        self.pos_embedding = nn.Embedding(seq_len, dim)

        # TRANSFORMER BLOCKS: the "thinking" layers
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, num_heads) for _ in range(num_layers)
        ])

        # LAYER NORM: stabilizes the output
        self.ln_final = nn.LayerNorm(dim)

        # OUTPUT HEAD: vector -> prediction over vocabulary
        # We "tie" this with the embedding (same weights used for input and output)
        # This is the same as the competition baseline!
        self.output_head = self.embedding  # tied weights

    def forward(self, x):
        B, T = x.shape  # B=batch size, T=sequence length

        # Step 1: Convert tokens to vectors
        tok_emb = self.embedding(x)           # (B, T, dim)
        pos_emb = self.pos_embedding(torch.arange(T, device=x.device))  # (T, dim)
        h = tok_emb + pos_emb                 # (B, T, dim)

        # Step 2: Pass through transformer blocks
        for block in self.blocks:
            h = block(h)

        # Step 3: Final normalization
        h = self.ln_final(h)

        # Step 4: Predict next token (using tied embedding weights)
        logits = F.linear(h, self.embedding.weight)  # (B, T, vocab_size)
        return logits


class TransformerBlock(nn.Module):
    """One transformer block = Attention + MLP"""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),    # Expand (2x MLP, like the baseline)
            nn.ReLU(),                  # Activation (we'll upgrade this in Project 6)
            nn.Linear(dim * 2, dim),    # Contract back
        )

    def forward(self, x):
        # Attention: look at other tokens
        T = x.size(1)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        attn_out, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x), attn_mask=mask, is_causal=True)
        x = x + attn_out  # Residual connection

        # MLP: think about what you've seen
        x = x + self.mlp(self.ln2(x))  # Residual connection
        return x


# Create the model
model = TinyTransformer(vocab_size=vocab_size, dim=128, num_heads=4, num_layers=3, seq_len=128)
num_params = sum(p.numel() for p in model.parameters())
print(f"Model created: {num_params:,} parameters")
print(f"  Embedding: {vocab_size} tokens x 128 dimensions")
print(f"  Transformer: 3 layers, 4 attention heads")
print(f"  MLP: 2x expansion (128 -> 256 -> 128)")
print(f"  Sequence length: 128 tokens")

# =============================================================================
# STEP 4: Training Loop
# =============================================================================

print("\n--- STEP 3: Training ---")
print("The model will learn to predict the next character in the text.")
print("Watch the loss decrease over time!\n")

SEQ_LEN = 128
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
NUM_STEPS = 1500

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
model.train()

start_time = time.time()
losses = []

for step in range(NUM_STEPS):
    # Grab random chunks of text for this batch
    indices = torch.randint(0, len(tokens) - SEQ_LEN - 1, (BATCH_SIZE,))
    x = torch.stack([tokens[i:i + SEQ_LEN] for i in indices])       # Input
    y = torch.stack([tokens[i + 1:i + SEQ_LEN + 1] for i in indices])  # Target (shifted by 1)

    # Forward pass: model predicts next token for each position
    logits = model(x)  # (BATCH_SIZE, SEQ_LEN, vocab_size)

    # Loss: how wrong are the predictions?
    # Cross-entropy measures the "distance" between predictions and reality
    loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))

    # Backward pass: compute gradients
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    losses.append(loss.item())

    if step % 100 == 0 or step == NUM_STEPS - 1:
        # Calculate BPB (bits per byte)
        # BPB = loss / ln(2) * (tokens / bytes)
        # For character-level tokenizer: 1 token = 1 byte, so tokens/bytes = 1
        bpb = loss.item() / math.log(2)
        elapsed = time.time() - start_time

        print(f"  Step {step:4d}/{NUM_STEPS}  |  loss: {loss.item():.4f}  |  BPB: {bpb:.4f}  |  time: {elapsed:.1f}s")

elapsed = time.time() - start_time
print(f"\nTraining complete in {elapsed:.1f} seconds!")

# =============================================================================
# STEP 5: Understanding the Results
# =============================================================================

print("\n--- STEP 4: Understanding Loss and BPB ---")

final_loss = losses[-1]
final_bpb = final_loss / math.log(2)
initial_loss = losses[0]
initial_bpb = initial_loss / math.log(2)

print(f"""
INITIAL (untrained model):
  Loss: {initial_loss:.4f} nats
  BPB:  {initial_bpb:.4f} bits per byte

  The untrained model is basically guessing randomly.
  With {vocab_size} characters, random guessing gives:
  loss = ln({vocab_size}) = {math.log(vocab_size):.4f}  (theoretical max)

FINAL (trained model):
  Loss: {final_loss:.4f} nats
  BPB:  {final_bpb:.4f} bits per byte

  The model learned patterns in the text!
  Lower BPB = better predictions = the model "understands" more.

WHAT DO THESE NUMBERS MEAN?
  BPB = how many bits the model needs per byte of text
  - BPB = {math.log2(vocab_size):.1f} means random guessing (worst)
  - BPB = 0.0 means perfect prediction (impossible)
  - The competition SOTA is BPB = 1.1194 on real web text

IN THE COMPETITION:
  - The model is MUCH bigger (27M params vs our {num_params:,})
  - The data is MUCH bigger (8B tokens vs our {len(tokens):,})
  - The sequence length is longer (2048 vs our {SEQ_LEN})
  - But the fundamental idea is exactly the same!
""")

# =============================================================================
# STEP 6: See the Model Generate Text
# =============================================================================

print("--- STEP 5: Text Generation ---")
print("Let's see what the model learned!\n")

model.eval()


def generate(prompt, max_tokens=100):
    tokens_gen = [char_to_id.get(c, 0) for c in prompt]
    for _ in range(max_tokens):
        x = torch.tensor([tokens_gen[-SEQ_LEN:]], dtype=torch.long)
        with torch.no_grad():
            logits = model(x)
        # Sample from the predictions (with temperature for variety)
        probs = F.softmax(logits[0, -1] / 0.8, dim=-1)
        next_token = torch.multinomial(probs, 1).item()
        tokens_gen.append(next_token)
    return ''.join(id_to_char.get(t, '?') for t in tokens_gen)


prompts = ["ROMEO:\n", "To be or not ", "What light through "]
for prompt in prompts:
    generated = generate(prompt, max_tokens=60)
    print(f"  Prompt: '{prompt}'")
    print(f"  Output: '{generated}'")
    print()

# =============================================================================
# STEP 7: Key Takeaways
# =============================================================================

print("=" * 60)
print("KEY TAKEAWAYS")
print("=" * 60)
print("""
1. A TRANSFORMER is a model that reads text and predicts the next token.
   It uses ATTENTION (look at context) and MLP (process what you saw).

2. LOSS measures how wrong the predictions are.
   It starts high (random guessing) and decreases as the model learns.

3. BPB (Bits Per Byte) = loss / ln(2).
   It measures prediction quality in bits. Lower = better.
   This is the EXACT metric used in the Parameter Golf competition.

4. TIED EMBEDDINGS means the same weight matrix is used for:
   - Input: converting tokens to vectors
   - Output: converting vectors to predictions
   This saves space (important for 16MB limit!) but makes this
   weight matrix extra sensitive to quantization (Project 2 topic).

5. The model has these key components:
   - Embedding (token -> vector)
   - Attention (look at context)
   - MLP (process information)
   - Output head (vector -> prediction)
   Every improvement in the competition targets one of these.

NEXT: Project 2 will show you QUANTIZATION - how to compress
      the model to fit in fewer bytes, and why it matters.
""")
