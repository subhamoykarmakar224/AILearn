## Link
- https://github.com/karpathy/nanoGPT
- https://www.youtube.com/watch?v=kCc8FmEb1nY

---

## GPT Architecture (`004_bigram_with_self_attention.py`)

### 1. ASCII Diagram of the Neural Network

```text
Input token IDs: idx  (B, T)
        │
        ├────────────────────────────────────┐
        ▼                                    ▼
token_embedding_table              position_embedding_table
 (vocab_size -> N_EMBED)            (BLOCK_SIZE -> N_EMBED)
   "WHAT token is it?"               "WHERE in sequence?"
     (B, T, N_EMBED)                     (T, N_EMBED)
        │                                    │
        └──────────────► ( + ) ◄─────────────┘  (broadcasts across B)
                           │
                           ▼
                    x  (B, T, N_EMBED)
                           │
        ┌──────────────────▼──────────────────┐
        │   Transformer Block  (x N_LAYER)    │
        │                                     │
        │  ┌───────────────────────────────┐  │
        │  │ 1. COMMUNICATION (Attention)  │  │
        │  │                               │  │
        │  │  x ──► LayerNorm (ln1)        │  │
        │  │  │         │                  │  │
        │  │  │         ▼                  │  │
        │  │  │   MultiHeadAttention       │  │
        │  │  │    ├─ Head 1 (head_size)   │  │
        │  │  │    ├─ Head 2 (head_size)   │  │
        │  │  │    ├─ ... (N_HEAD total)   │  │
        │  │  │    └─ concat -> proj -> DO │  │
        │  │  │         │                  │  │
        │  │  └──────►( + )◄───────────────┘  │  <-- Residual ("skip") connection
        │  └───────────────────────────────┘  │
        │                  │                  │
        │  ┌───────────────▼───────────────┐  │
        │  │ 2. COMPUTATION (FeedForward)  │  │
        │  │                               │  │
        │  │  x ──► LayerNorm (ln2)        │  │
        │  │  │         │                  │  │
        │  │  │         ▼                  │  │
        │  │  │   Linear(C -> 4*C)         │  │
        │  │  │         │                  │  │
        │  │  │       ReLU                 │  │
        │  │  │         │                  │  │
        │  │  │   Linear(4*C -> C) -> DO   │  │
        │  │  │         │                  │  │
        │  │  └──────►( + )◄───────────────┘  │  <-- Residual ("skip") connection
        │  └───────────────────────────────┘  │
        └──────────────────┬──────────────────┘
                           │  (repeated N_LAYER times)
                           ▼
                    LayerNorm (ln_f)
                           │
                           ▼
                lm_head: Linear(N_EMBED -> vocab_size)
                           │
                           ▼
              logits  (B, T, vocab_size)
              (scores for next token at every [b, t])
```
*(DO = Dropout)*

---

### 2. What Each Part Means

| Component | Role | Plain-English Intuition |
|---|---|---|
| `token_embedding_table` | `(B, T) -> (B, T, C)` | **WHAT**: Looks up a learned feature vector for each character ID. |
| `position_embedding_table` | `(T,) -> (T, C)` | **WHERE**: Looks up a learned vector for position `0, 1, ..., T-1` so identical characters at different positions are distinguishable. |
| `Head` | `(B, T, C) -> (B, T, head_size)` | **Single Attention Channel**: Each token asks a **Query** (*"what am I looking for?"*), compares against past tokens' **Keys** (*"what do I contain?"*), masks future tokens (`tril` + `-inf`), normalizes with `softmax`, and blends their **Values** (*"info I share"*). |
| `MultiHeadAttention` | `(B, T, C) -> (B, T, C)` | **Multiple Channels in Parallel**: Runs `N_HEAD` `Head`s at once (e.g., one tracks previous char, one tracks spaces/word starts, one tracks vowels), concatenates them back to `C`, and mixes them with `proj`. |
| `FeedForward` | `(B, T, C) -> (B, T, C)` | **Per-Token Thinking**: After tokens talk to each other in attention, each token independently processes what it learned (`C -> 4*C -> ReLU -> C`). |
| `Block` (Residual `+` & `LayerNorm`) | `(B, T, C) -> (B, T, C)` | **Stabilized Deep Layer**: `LayerNorm` keeps numbers well-scaled before each sublayer; `x + ...` (residual connection) gives gradients a direct highway during backprop and lets layers add refinements instead of rewriting `x` from scratch. |
| `Dropout` | Same shape | Randomly zeroes `20%` of activations during training to prevent memorization/overfitting. |
| `lm_head` | `(B, T, C) -> (B, T, vocab_size)` | **Prediction Head**: Converts the final `N_EMBED` feature vector at each position into `vocab_size` raw scores (logits) for the next character. |

---

### 3. Step-by-Step Simple Example (`B=2, T=3`)

Suppose:
- `vocab_size = 3` (`{0: 'a', 1: 'b', 2: 'c'}`)
- `N_EMBED = 4` (`C = 4` features per token)
- `N_HEAD = 2` (`head_size = 4 // 2 = 2`)
- Input batch `idx` (`B=2, T=3`):
  ```python
  idx = [
      [0, 1, 2],   # batch 0: "abc"
      [1, 1, 0],   # batch 1: "bba"
  ]
  ```

#### Step 1: Embeddings (`WHAT` + `WHERE`) -> `x` `(2, 3, 4)`
- `tok_emb` looks up 4 features for each character. In batch 1 (`"bba"`), both `'b'`s at `t=0` and `t=1` start **identical**:
  ```text
  tok_emb[1] ("bba"):
      t=0 ('b'): [-0.5,  0.1,  0.4, -0.2]   <-- identical
      t=1 ('b'): [-0.5,  0.1,  0.4, -0.2]   <-- identical
      t=2 ('a'): [ 1.0,  2.0, -0.3,  0.5]
  ```
- `pos_emb` `(3, 4)` adds position info (`0, 1, 2`) across every batch:
  ```text
  x[1] = tok_emb[1] + pos_emb:
      t=0 ('b' at pos 0): [-0.4,  0.1,  0.5, -0.2]   <-- now distinct!
      t=1 ('b' at pos 1): [-0.5,  0.3,  0.3,  0.1]   <-- now distinct!
      t=2 ('a' at pos 2): [ 0.9,  2.3, -0.1,  0.6]
  ```

#### Step 2: Inside One `Head` (`head_size = 2`)
Each token vector (size `4`) is projected into `Q`, `K`, `V` (size `2` each).
For batch 0 (`"abc"`), `wei = Q @ K^T * C**-0.5` produces a `(3, 3)` affinity table, then causal masking + `softmax` ensures each token only reads the past:
```text
           'a'(0)  'b'(1)  'c'(2)
'a'(0)  [  1.00,   0.00,   0.00 ]   -> out[0] = 1.00*v['a']
'b'(1)  [  0.25,   0.75,   0.00 ]   -> out[1] = 0.25*v['a'] + 0.75*v['b']
'c'(2)  [  0.10,   0.70,   0.20 ]   -> out[2] = 0.10*v['a'] + 0.70*v['b'] + 0.20*v['c']
```
Notice how `'c'` at `t=2` now carries context from `'a'` and `'b'`!

#### Step 3: `MultiHeadAttention` -> `(2, 3, 4)`
- Head 1 outputs `(2, 3, 2)` and Head 2 outputs `(2, 3, 2)`.
- `torch.cat(..., dim=-1)` glues them side-by-side back into `(2, 3, 4)`.
- `self.proj` (`Linear(4, 4)`) lets the two heads' findings mix together, then `x = x + ...` adds this back onto `x`.

#### Step 4: `FeedForward` -> `(2, 3, 4)`
Each token independently passes through `Linear(4 -> 16) -> ReLU -> Linear(16 -> 4)` to digest the context it gathered, then `x = x + ...` adds it back onto `x`.
*(Steps 2–4 repeat `N_LAYER` times inside `self.blocks`.)*

#### Step 5: `ln_f` + `lm_head` -> `logits` `(2, 3, 3)`
`lm_head` (`Linear(4, 3)`) turns each 4-feature vector into 3 next-character scores:
```python
logits = [
    # batch 0: "abc"
    [
        [ 0.2,  2.1, -0.4],   # t=0: scores for next char after "a"
        [-0.1,  0.3,  2.8],   # t=1: scores for next char after "ab"
        [ 1.9, -0.8,  0.5],   # t=2: scores for next char after "abc"
    ],
    # batch 1: "bba"
    [
        [ 0.4,  1.6,  0.9],   # t=0: scores for next char after "b"
        [ 0.1,  0.2,  2.5],   # t=1: scores for next char after "bb"
        [ 1.2,  2.3, -0.1],   # t=2: scores for next char after "bba"
    ]
]
```
How to read `logits[1, 0, 2] = 0.9`:
> *"In batch 1, at position 0 (having seen `'b'`), the score for the next character being `'c'` (ID 2) is `0.9`."*

