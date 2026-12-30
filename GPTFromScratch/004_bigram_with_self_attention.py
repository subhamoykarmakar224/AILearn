import torch
import torch.nn as nn
from torch.nn import functional as F

# Hyperparameters
BATCH_SIZE = 32  # How many independent seq willl we process in parallel?
BLOCK_SIZE = 8  # What is the maximum context length for predictions?
MAX_ITERS = 3000
EVAL_INTERVAL = 300
EVAL_ITERS = 200
LEARNING_RATE=1e-3
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
N_EMBED = 32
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



class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Map each token ID -> N_EMBED feature vector, and each position (0..BLOCK_SIZE-1) -> N_EMBED vector
        self.token_embedding_table = nn.Embedding(vocab_size, N_EMBED)
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBED)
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
            # gets the predictions: logits shape is (B, T, C) = (2, 3, 3)
            logits, loss = self(idx)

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
