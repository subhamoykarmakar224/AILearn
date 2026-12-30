import torch
import torch.nn as nn
from torch.nn import functional as F

# Hyperparameters
BATCH_SIZE = 64  # How many independent seq willl we process in parallel?
BLOCK_SIZE = 256  # What is the maximum context length for predictions?
MAX_ITERS = 5000
EVAL_INTERVAL = 500
LEARNING_RATE=3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
EVAL_ITERS = 200
N_EMBED = 384
N_HEAD=6
N_LAYER=6
DROPOUT=0.2
# --------------

torch.manual_seed(1337)

with open('./data/tinyshakespeare.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Uniq chars 
chars = sorted(list(set(text)))
vocab_size = len(chars)

# Encoder and Decoder
stoi = {ch:i for i, ch in enumerate(chars)}
itos = {i:ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# Train/Test(Validation) split
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    # generate batch size number of random offsets
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    # Chunks (4X8 tensor)
    x = torch.stack([data[i: i + BLOCK_SIZE] for i in ix])
    # Targets (4X8 tensor)
    y = torch.stack([data[i + 1: i + BLOCK_SIZE + 1] for i in ix])
    x, y = x.to(device), y.to(device)  # move the x, y to device when we are using cuda
    return x, y


@torch.no_grad  # This annotation says that we are not going to all backward() - which is backpropagation, on anything that happens on this function
def estiamte_loss():
    '''
    Averages the loss over multiple batches
    '''
    out = {}

    # setting the model to evaluation phase 
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split)  # Get the loss
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()  # average loss

    # Resetting it back to training phase
    model.train()  
    return out

class Head(nn.Module):
    """
    one head of self-attention
    """
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(N_EMBED, head_size, bias=False)
        self.query = nn.Linear(N_EMBED, head_size, bias=False)
        self.value = nn.Linear(N_EMBED, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        B, T, C = x.shape
        k, q = self.key(x), self.query(x)

        # compute attention scores("affinities")
        wei = q @ k.transpose(-2, -1) * C**-0.5  # (B, T, 16) #@ (B, 16, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))  # (B, T, T)
        wei = F.softmax(wei, dim=-1)  # exponentiate and normalize

        v = self.value(x)
        out = wei @ v

        '''
        Example: B=1, T=3 ("abc"), C=N_EMBED=2, head_size=2
            x (1, 3, 2) = [
                [ 1.1,  2.0],   # t=0 ('a')
                [-0.5,  0.3],   # t=1 ('b')
                [ 2.1, -0.7],   # t=2 ('c')
            ]

            1) q, k, v = linear projections of x -> each shape (1, 3, 2):
                q = "what am I looking for?"   k = "what do I contain?"   v = "info I share"

            2) wei = q @ k^T * C**-0.5 -> raw affinity scores, shape (1, 3, 3):
                (row i = token i asking, col j = token j answering)
                         'a'(0)  'b'(1)  'c'(2)
                'a'(0) [  0.8,    0.2,   -0.5 ]
                'b'(1) [  0.1,    1.2,    0.9 ]
                'c'(2) [ -0.4,    1.5,    0.3 ]

            3) masked_fill(tril == 0, -inf) -> block future tokens (j > i):
                         'a'(0)  'b'(1)  'c'(2)
                'a'(0) [  0.8,   -inf,   -inf ]   # 'a' can only see 'a'
                'b'(1) [  0.1,    1.2,   -inf ]   # 'b' can see 'a', 'b'
                'c'(2) [ -0.4,    1.5,    0.3 ]   # 'c' can see 'a', 'b', 'c'

            4) softmax(wei, dim=-1) -> attention weights (each row sums to 1.0):
                         'a'(0)  'b'(1)  'c'(2)
                'a'(0) [  1.0,    0.0,    0.0 ]   # 100% 'a'
                'b'(1) [  0.25,   0.75,   0.0 ]   # 25% 'a' + 75% 'b'
                'c'(2) [  0.10,   0.70,   0.20]   # 10% 'a' + 70% 'b' + 20% 'c'

            5) out = wei @ v -> context-aware vectors, shape (1, 3, 2):
                out[0, 0] = 1.00 * v['a']
                out[0, 1] = 0.25 * v['a'] + 0.75 * v['b']
                out[0, 2] = 0.10 * v['a'] + 0.70 * v['b'] + 0.20 * v['c']
        '''

        return out

class MultiHeadAttention(nn.Module):
    """
    multiple head of self-attention in parallel
    """
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(N_EMBED, N_EMBED)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out
    

class FeedForward(nn.Module):
    '''
    a simple linear layer followed by a non-linearity
    '''
    def __init__(self, n_embed):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.ReLU(),
            nn.Linear(4 * n_embed, n_embed),  # residual layer going back into the path
            nn.Dropout(DROPOUT)
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """
    Skip connections(residual connection)
        - https://medium.com/data-science/residual-blocks-building-blocks-of-resnet-fd90ca15d6ec

    Transformer block: communication followed by computation
    """
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))  # residual connection
        x = x + self.ffwd(self.ln2(x))  # residual connection
        return x


class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Map each token ID -> N_EMBED feature vector, and each position (0..BLOCK_SIZE-1) -> N_EMBED vector
        self.token_embedding_table = nn.Embedding(vocab_size, N_EMBED)
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBED)
        # self.sa_head = Head(N_EMBED)
        # self.sa_heads = MultiHeadAttention(4, N_EMBED//4)  # ie, 4 heads of 8-dimentional self-attention
        # self.ffwd = FeedForward(N_EMBED)
        self.blocks = nn.Sequential(*[Block(N_EMBED, N_HEAD) for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBED, vocab_size)

        # Project N_EMBED features -> vocab_size next-token scores
        self.lm_head = nn.Linear(N_EMBED, vocab_size)


    def forward(self, idx, targets = None):
        B, T = idx.shape

        # idx and targets are both (B, T) tensor of integers.
        # Since token_embedding_table outputs N_EMBED (C) features instead of vocab_size scores,
        # we use lm_head at the end to project (B, T, C) -> (B, T, vocab_size).
        tok_emb = self.token_embedding_table(idx)  # (B, T, C) where C = N_EMBED
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # (T, C)
        x = tok_emb + pos_emb  # (B, T, C) - pos_emb broadcasts across all B batches
        
        # x = self.sa_head(x)  # apply one head of self attention
        # x = self.sa_heads(x)
        # x = self.ffwd(x)
        x = self.blocks(x)
        x = self.ln_f(x)
 
        logits = self.lm_head(x)  # (B, T, vocab_size)

        '''
        Example: B=2, T=3, C=N_EMBED=2, vocab_size=3 ({0:'a', 1:'b', 2:'c'})
            idx = [
                [0, 1, 2],   # batch 0: "abc"
                [1, 1, 0],   # batch 1: "bba"
            ]  # shape: (B=2, T=3)

            1) tok_emb = WHAT character is at [b, t]?  shape: (B=2, T=3, C=2)
                tok_emb = [
                    # batch 0: "abc"
                    [
                        [ 1.0,  2.0],   # t=0 ('a')
                        [-0.5,  0.1],   # t=1 ('b')
                        [ 2.2, -1.0],   # t=2 ('c')
                    ],
                    # batch 1: "bba"
                    [
                        [-0.5,  0.1],   # t=0 ('b')  <-- notice t=0 and t=1
                        [-0.5,  0.1],   # t=1 ('b')  <-- are IDENTICAL right now!
                        [ 1.0,  2.0],   # t=2 ('a')
                    ]
                ]

            2) pos_emb = WHERE is position t?  shape: (T=3, C=2) (shared across all batches)
                pos_emb = [
                    [ 0.1,  0.0],   # t=0
                    [ 0.0,  0.2],   # t=1
                    [-0.1,  0.3],   # t=2
                ]

            3) x = tok_emb + pos_emb = WHAT + WHERE  shape: (B=2, T=3, C=2)
                pos_emb broadcasts across B=2 and adds to each batch:
                x = [
                    # batch 0: "abc"
                    [
                        [ 1.0 + 0.1,  2.0 + 0.0] = [ 1.1,  2.0],   # t=0: 'a' at pos 0
                        [-0.5 + 0.0,  0.1 + 0.2] = [-0.5,  0.3],   # t=1: 'b' at pos 1
                        [ 2.2 - 0.1, -1.0 + 0.3] = [ 2.1, -0.7],   # t=2: 'c' at pos 2
                    ],
                    # batch 1: "bba"
                    [
                        [-0.5 + 0.1,  0.1 + 0.0] = [-0.4,  0.1],   # t=0: 'b' at pos 0  <-- NOW DIFFERENT!
                        [-0.5 + 0.0,  0.1 + 0.2] = [-0.5,  0.3],   # t=1: 'b' at pos 1  <-- NOW DIFFERENT!
                        [ 1.0 - 0.1,  2.0 + 0.3] = [ 0.9,  2.3],   # t=2: 'a' at pos 2
                    ]
                ]

            4) logits = lm_head(x) = turn 2 features -> 3 vocab scores  shape: (B=2, T=3, vocab_size=3)
                logits = [
                    # batch 0: "abc"
                    [
                        [ 0.2,  2.1, -0.4],   # t=0: scores for next char after ('a' at pos 0)
                        [-0.1,  0.3,  2.8],   # t=1: scores for next char after ('b' at pos 1)
                        [ 1.9, -0.8,  0.5],   # t=2: scores for next char after ('c' at pos 2)
                    ],
                    # batch 1: "bba"
                    [
                        [ 0.4,  1.6,  0.9],   # t=0: scores for next char after ('b' at pos 0)
                        [ 0.1,  0.2,  2.5],   # t=1: scores for next char after ('b' at pos 1)
                        [ 1.2,  2.3, -0.1],   # t=2: scores for next char after ('a' at pos 2)
                    ]
                ]
                e.g. logits[1, 0, 2] = 0.9 -> "In batch 1, at pos 0 ('b' at pos 0), score for next char being 'c' is 0.9."
        '''

        # Solution: https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.cross_entropy.html
        # This cross_entropy(...) expects BxCxT instead of BxTxC
        # So we reshape the logits result
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C) # 1-dimentional stretch
            targets = targets.view(B*T) # 1-dimentional stretch
            loss = F.cross_entropy(logits, targets)

        return logits, loss


    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -BLOCK_SIZE:]

            # gets the predictions: logits shape is (B, T, C) = (2, 3, 3)
            logits, loss = self(idx_cond)

            # Focus only on the last time step (t = -1) because we only need
            # the scores for what comes AFTER the final token in each sequence.
            # Plucks out t=-1 across all batches: (B, T, C) -> (B, C) = (2, 3)
            logits = logits[:, -1, :]  # (B, C)

            # Apply softmax across the C dimension (dim=-1) to turn raw scores
            # into probabilities that sum to 1.0 for each batch.
            probs = F.softmax(logits, dim=-1)  # (B, C)

            # Sample 1 token ID from each batch's probability distribution.
            # Higher probability = more likely to be picked (not strictly argmax).
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # Append the sampled token to the end of each sequence along dim=1 (time)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T + 1)
        return idx

model = BigramLanguageModel()
m = model.to(device)

# Create an Optimizer
optimizer = torch.optim.AdamW(m.parameters(), lr=LEARNING_RATE)

for iter in range(MAX_ITERS):
    # every once in a while evaluate the loss on train and validation sets
    if iter % EVAL_INTERVAL == 0:
        losses = estiamte_loss()
        print(f'step{iter}: train loss {losses['train']:.4f}, val loss: {losses['val']:.4f}')

    # Sample a batch of data
    xb, yb = get_batch('train')

    # Evaluate the loss
    logits, loss = model(xb, yb)

    # zeroing out the gradient from the previous step
    optimizer.zero_grad(set_to_none=True)

    # Getting the gradients for all the parameters
    loss.backward()

    # Update our parameters
    optimizer.step()


# Generate from the mode
context = torch.zeros((1, 1), dtype=torch.long, device=device)

# Generate 100 tokens based on the model
# Context is not used yet to generate the next char.
print(f'Generated: \n{decode(m.generate(context, max_new_tokens=400)[0].tolist())}')


"""
Self-attention solves- I want to gather information from the past but in a data dependent way when generating the tokens

Every single token will generate 2 vectors:
1. Query: What am I looking for?
2. Key: What do I contain?

To get effinity we do a dot product b/w the keys and the queries.

This dot product is `wei`.


https://www.youtube.com/watch?v=kCc8FmEb1nY

"""