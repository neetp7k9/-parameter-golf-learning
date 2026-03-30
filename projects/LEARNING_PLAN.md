# Learning Plan: 8 Mini-Projects

Each project trains a tiny model on your MacBook in 1-5 minutes.
No GPU, no data download needed. Learn by doing.

## Project Map

```
Project 1: Hello Transformer          [DONE - runs in 3 sec]
    |  Learn: transformer, loss, BPB, embeddings
    v
Project 2: The Compression Game
    |  Learn: quantization (int8/int6/int5), why FP16 embedding matters
    v
Project 3: Seeing More Context
    |  Learn: sequence length, sliding window eval
    v
Project 4: Making It Bigger
    |  Learn: more layers, wider MLP, U-Net skip connections
    v
Project 5: Training Tricks
    |  Learn: weight decay, EMA, SWA, warmdown schedule
    v
Project 6: Smart Activations & Embeddings
    |  Learn: relu² vs LeakyReLU², SmearGate, BigramHash
    v
Project 7: Attention Innovations
    |  Learn: RoPE, Partial RoPE, XSA (exclusive self-attention), GQA
    v
Project 8: Putting It All Together
    |  Learn: stack everything, QAT, measure final improvement
```

## What Each Project Teaches

### Project 1: Hello Transformer (DONE)
- What is a transformer (attention + MLP + embeddings)
- What is loss (cross-entropy, how wrong the model is)
- What is BPB (bits per byte, the competition metric)
- What are tied embeddings (same weights for input and output)
- How training makes the model better over time
- **Maps to:** baseline understanding

### Project 2: The Compression Game
- What is quantization (reducing precision: fp32 -> fp16 -> int8 -> int6)
- Hands-on: compress model to int8, measure quality loss
- Hands-on: compress to int6, see bigger quality loss
- Why FP16 embedding matters (the PR #1 discovery)
- What is zlib vs zstd compression
- Measure: model size in bytes before and after
- **Maps to:** PR #1 (FP16 embed), PR #6 (int6), PR #8 (zstd), PR #9 (int5)

### Project 3: Seeing More Context
- Train with seq_len=32 vs seq_len=64 vs seq_len=128
- See how longer context improves predictions
- Implement sliding window evaluation from scratch
- Compare non-overlapping eval vs sliding window eval
- Measure the "free" BPB improvement
- **Maps to:** PR #2 (seq 2048), PR #3 (sliding window)

### Project 4: Making It Bigger
- Add more layers (2 -> 3 -> 4) and measure improvement
- Widen the MLP (2x -> 3x -> 4x) and measure improvement
- See the tradeoff: bigger model = more params = needs better compression
- Implement U-Net skip connections
- **Maps to:** PR #5 (10L), PR #8 (11L), PR #6 (3x MLP)

### Project 5: Training Tricks
- Add weight decay and see how it affects weight distributions
- Visualize: weight histograms with/without decay (tighter = better for quant)
- Implement EMA (exponential moving average)
- Implement SWA (stochastic weight averaging)
- Compare: raw weights vs EMA vs SWA
- Implement warmdown learning rate schedule
- **Maps to:** PR #5 (WD), PR #11 (EMA), PR #9 (SWA), PR #13 (warmdown)

### Project 6: Smart Activations & Embeddings
- Compare: ReLU vs ReLU² vs LeakyReLU(0.5)²
- Count dead neurons with each activation
- Implement SmearGate (blend current + previous token)
- Implement BigramHash (hash token pairs to embeddings)
- Measure each improvement independently
- **Maps to:** PR #14 (LeakyReLU²), PR #7 (SmearGate, BigramHash)

### Project 7: Attention Innovations
- Implement RoPE (Rotary Position Embeddings) from scratch
- Compare: learned position embedding vs RoPE
- Implement Partial RoPE (only 25% of dims)
- Implement XSA (subtract self-value projection)
- Implement GQA (grouped query attention)
- **Maps to:** PR #12 (Partial RoPE), PR #10 (XSA), baseline (GQA)

### Project 8: Putting It All Together
- Start with Project 1's tiny model
- Add EVERY technique from Projects 2-7, one at a time
- Measure the cumulative improvement
- Implement QAT (quantization-aware training with STE)
- Build the complete pipeline: train -> quantize -> evaluate
- Print a final "report card" showing each technique's contribution
- **Maps to:** the full SOTA stack

## How to Run

```bash
cd /Users/payang/all/ai/openAI_parameter_golf
source parameter-golf/.venv/bin/activate

# Run each project in order:
python3 projects/project1_hello_transformer.py
python3 projects/project2_compression_game.py
python3 projects/project3_context_and_sliding_window.py
python3 projects/project4_making_it_bigger.py
python3 projects/project5_training_tricks.py
python3 projects/project6_smart_activations.py
python3 projects/project7_attention_innovations.py
python3 projects/project8_putting_it_together.py
```
