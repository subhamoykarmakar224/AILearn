with open('./data/tinyshakespeare.txt', 'r', encoding='utf-8') as f:
    text = f.read()


# Length of the chars
print(f'Length of dataset in char - {len(text)}\n')


# first 100 char
# print(f'First 100 chars -\n {len(text[:100])}\n')
# print("-----------------------------------------------------------------------")


# Unique chars
chars = sorted(list(set(text)))
vocab_size = len(chars)
# print(f"Unique chars: {''.join(chars)}")
print(f"Unique chars: {vocab_size}")
# print("-----------------------------------------------------------------------")

# Tokenizer: encode and decode
stoi = {ch:i for i, ch in enumerate(chars)}
itos = {i:ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

test_str = 'hi there!'
# print(f'Encode({test_str})- {encode(test_str)}')
# print(f'Decode({test_str})- {decode(encode(test_str))}')
# print("-----------------------------------------------------------------------")

# Tokenize the dataset
import torch
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
data = torch.tensor(encode(text), dtype=torch.long)
# print(f'Shape: {data.shape}')
# print(f'First 100 encoded: {data[:100]}')
# '''
# First 100 encoded: tensor([18, 47, 56, 57, 58,  1, 15, 47, 58, 47, 64, 43, 52, 10,  0, 14, 43, 44,
#         53, 56, 43,  1, 61, 43,  1, 54, 56, 53, 41, 43, 43, 42,  1, 39, 52, 63,
#          1, 44, 59, 56, 58, 46, 43, 56,  6,  1, 46, 43, 39, 56,  1, 51, 43,  1,
#         57, 54, 43, 39, 49,  8,  0,  0, 13, 50, 50, 10,  0, 31, 54, 43, 39, 49,
#          6,  1, 57, 54, 43, 39, 49,  8,  0,  0, 18, 47, 56, 57, 58,  1, 15, 47,
#         58, 47, 64, 43, 52, 10,  0, 37, 53, 59])
# '''
# print("-----------------------------------------------------------------------")

# Train/Test(Validation) split
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]
print(f"Train data length: {len(train_data)}")
print(f"Test data length: {len(val_data)}")
print("-----------------------------------------------------------------------")

# Create Chunks
# Small Example of what is happening in next step using the tensor lib  to create 
# 2D tensor data for trainig in a similar pattern

# BLOCK_SIZE = 8 # context length
# print(f'Starting Training data:\n{train_data[:BLOCK_SIZE + 1]}')
# x = train_data[:BLOCK_SIZE]  # input to the transformer
# y = train_data[1:BLOCK_SIZE + 1]  # input to the transformer
# for t in range(BLOCK_SIZE):
#     context = x[:t + 1]
#     target = y[t]
    # print(f"When INPUT: {context} ; TARGET: {target}")
'''
# tensor([18, 47, 56, 57, 58,  1, 15, 47, 58])
# When INPUT: tensor([18]) ; TARGET: 47
# When INPUT: tensor([18, 47]) ; TARGET: 56
# When INPUT: tensor([18, 47, 56]) ; TARGET: 57
# When INPUT: tensor([18, 47, 56, 57]) ; TARGET: 58
# When INPUT: tensor([18, 47, 56, 57, 58]) ; TARGET: 1
# When INPUT: tensor([18, 47, 56, 57, 58,  1]) ; TARGET: 15
# When INPUT: tensor([18, 47, 56, 57, 58,  1, 15]) ; TARGET: 47
# When INPUT: tensor([18, 47, 56, 57, 58,  1, 15, 47]) ; TARGET: 58
# '''
# print("-----------------------------------------------------------------------")

# Creating the 2D tensor similar to above which is 1D
torch.manual_seed(1337)
BATCH_SIZE = 4  # How many independent seq willl we process in parallel?
BLOCK_SIZE = 8  # What is the maximum context length for predictions?

def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data

    # generate batch size number of random offsets
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))

    # Chunks (4X8 tensor)
    x = torch.stack([data[i: i + BLOCK_SIZE] for i in ix])

    # Targets (4X8 tensor)
    y = torch.stack([data[i + 1: i + BLOCK_SIZE + 1] for i in ix])

    x, y = x.to(device), y.to(device)
    return x, y

# input, target: which can now be feed into NNs for training
xb, yb = get_batch('train')
print('Inputs : ')
print(xb.shape)
print(xb)
print('Targets : ')
print(yb.shape)
print(yb)
'''
Inputs : 
torch.Size([4, 8])
tensor([[53, 59,  6,  1, 58, 56, 47, 40],
        [49, 43, 43, 54,  1, 47, 58,  1],
        [13, 52, 45, 43, 50, 53,  8,  0],
        [ 1, 39,  1, 46, 53, 59, 57, 43]])
Targets : 
torch.Size([4, 8])
tensor([[59,  6,  1, 58, 56, 47, 40, 59],
        [43, 43, 54,  1, 47, 58,  1, 58],
        [52, 45, 43, 50, 53,  8,  0, 26],
        [39,  1, 46, 53, 59, 57, 43,  0]])
'''
print("-----------------------------------------------------------------------")

# for b in range(BATCH_SIZE):
#     for t in range(BLOCK_SIZE):
#         context = xb[b, :t+1]
#         target = yb[b, t]
#         print(f"When INPUT: {context} ; TARGET: {target}")
# '''
# When INPUT: tensor([53]) ; TARGET: 59
# When INPUT: tensor([53, 59]) ; TARGET: 6
# When INPUT: tensor([53, 59,  6]) ; TARGET: 1
# When INPUT: tensor([53, 59,  6,  1]) ; TARGET: 58
# When INPUT: tensor([53, 59,  6,  1, 58]) ; TARGET: 56
# ...,
# etc.
# '''
# print("-----------------------------------------------------------------------")

# Bigram language model
import torch.nn as nn
from torch.nn import functional as F

class BigramLanguageModel(nn.Module):
    '''
    Wiki: https://en.wikipedia.org/wiki/Word_n-gram_language_model

    Bigram(n=2):
    "I love cats" -> "<s> I love cats </s>"

        P(I love cats) = P(I | <s>) * P(love | I) * P(cats | love) * P(</s> | cats)

    Trigram(n=3):
        "I saw the red house" -> "<s> <s> I saw the red house </s>"
    
        P(I saw the red house) = P(I | <s>,<s>) * P(saw | <s>,I) * P(the | I,saw) * P(red | saw,the) * P(house | the,red) * P(</s> | red,house)
    '''
    def __init__(self, vocab_size):
        super().__init__()
        
        # each token directly reads off the logits fro the next token from a lookup table
        # Create a token embedding table  and size (vocab_size X vocab_size)
        # 
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)


    def forward(self, idx, targets = None):
        '''
        when we pass idx here, every single input in xb is goign to refer to this embedding table
        and is going to pluck out a row corresponding to its index from the embedding table.

        Example:
        xb = tensor([[53, 59,  6,  1, 58, 56, 47, 40],
            [49, 43, 43, 54,  1, 47, 58,  1],
            [13, 52, 45, 43, 50, 53,  8,  0],
            [ 1, 39,  1, 46, 53, 59, 57, 43]])

        when idx = 53 it will pluck out the 53 row,
        when idx = 59 it will pluck out the 59 row,
        when idx = 6 it will pluck out the 6 row,
        ...
        etc.

        pytorch is going to arrange these rows in a (B X T X C)
        B -> Batch = 4
        T -> Time = 8
        C -> Channel = vocab_size = 65(unique chars) in this case.

        Then, we are going to interpret this as "logits".
        logits = scores for the next char in the seq

        We are predicting whats comes next based on just the individual identity of a single token.
        Currently the tokens have not been trained so they are not talking to each other and thus there are no context.

        This is a bigram, a simple exmple: 
        C = 3 => { 0-> 'a', 1 -> 'b', 2 -> 'c' }
        Input: xb
        xb = [
            [0, 1, 2],   # batch 0 ("abc")
            [1, 1, 0],   # batch 1 ("bba")
        ]

        Embedding table:
                         score for next char:
                        'a'(0)   'b'(1)   'c'(2)
            row 0 ('a'): [  1.0,     2.0,     0.5 ]
            row 1 ('b'): [ -0.5,     0.1,     3.0 ]
            row 2 ('c'): [  2.2,    -1.0,     0.4 ]

        BxTxC initial value: How to read out[b, t, c]
            b = which sequence in the batch (0 or 1)
            t = which position in that sequence (0, 1, or 2)
            c = which possible next character (0, 1, or 2)
            out = [
                # batch 0: [0, 1, 2]  (3 time steps x 3 scores each)
                [
                    [ 1.0,  2.0,  0.5],   # t=0: input is 0 ('a') -> row 0
                    [-0.5,  0.1,  3.0],   # t=1: input is 1 ('b') -> row 1
                    [ 2.2, -1.0,  0.4],   # t=2: input is 2 ('c') -> row 2
                ],

                # batch 1: [1, 1, 0]  (3 time steps x 3 scores each)
                [
                    [-0.5,  0.1,  3.0],   # t=0: input is 1 ('b') -> row 1
                    [-0.5,  0.1,  3.0],   # t=1: input is 1 ('b') -> row 1
                    [ 1.0,  2.0,  0.5],   # t=2: input is 0 ('a') -> row 0
                ]
            ]

        For example, out[0, 1, 2] = 3.0 means:
            "In batch 0, at position 1 (where the character is 'b'), the score for 
            the next character being 'c' (ID 2) is 3.0."

        idx: ~index of input xb
        targets: ~yb
        '''
        # idx and targets are both (B, T) tensor of integers
        logits = self.token_embedding_table(idx) # (B, T, C)

        # Measure loss by calculating the -ve log likelihood / quality of predictions
        # How well are we predicting the logits w.r.t their targets
        # loss = F.cross_entropy(logits, targets) # will get an error- "Expected target size [4, 65], got [4, 8]"

        # Solution: https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.cross_entropy.html
        # This cross_entropy(...) expects BxCxT instead of BxTxC
        # So we reshape the logits result
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C) # 1-dimentional stretch
            '''
            Flatten 3D (2, 3, 3) tensor into a 2D (6, 3) matrix:
            logits(BEFORE):
                logits = [
                        # batch 0: [0, 1, 2]  (3 time steps x 3 scores each)
                        [
                            [ 1.0,  2.0,  0.5],   # t=0: input is 0 ('a') -> row 0
                            [-0.5,  0.1,  3.0],   # t=1: input is 1 ('b') -> row 1
                            [ 2.2, -1.0,  0.4],   # t=2: input is 2 ('c') -> row 2
                        ],

                        # batch 1: [1, 1, 0]  (3 time steps x 3 scores each)
                        [
                            [-0.5,  0.1,  3.0],   # t=0: input is 1 ('b') -> row 1
                            [-0.5,  0.1,  3.0],   # t=1: input is 1 ('b') -> row 1
                            [ 1.0,  2.0,  0.5],   # t=2: input is 0 ('a') -> row 0
                        ]
                    ]
            
            logits(AFTER):
                logits = [
                    [ 1.0,  2.0,  0.5],   # row 0: was batch 0, t=0 (input 'a')
                    [-0.5,  0.1,  3.0],   # row 1: was batch 0, t=1 (input 'b')
                    [ 2.2, -1.0,  0.4],   # row 2: was batch 0, t=2 (input 'c')
                    [-0.5,  0.1,  3.0],   # row 3: was batch 1, t=0 (input 'b')
                    [-0.5,  0.1,  3.0],   # row 4: was batch 1, t=1 (input 'b')
                    [ 1.0,  2.0,  0.5],   # row 5: was batch 1, t=2 (input 'a')
                ]  # shape: (6, 3)
            '''
            targets = targets.view(B*T) # 1-dimentional stretch
            '''
            Target(BEFORE):
                tensor([[59,  6,  1, 58, 56, 47, 40, 59],
                [43, 43, 54,  1, 47, 58,  1, 58],
                [52, 45, 43, 50, 53,  8,  0, 26],
                [39,  1, 46, 53, 59, 57, 43,  0]])
            Target(AFTER):
                tensor([59,  6,  1, 58, 56, 47, 40, 59, 43, 43, 54,  1, 47, 58,  1, 58, 52, 45,
                43, 50, 53,  8,  0, 26, 39,  1, 46, 53, 59, 57, 43,  0])
            '''
            loss = F.cross_entropy(logits, targets)

        # loss = ~4.9456
        # What the loss should look like?
        # Since we have unique tokens=65, 
        #   -ln(1/65) = 4.174 
        # => the initial predictions are not defused so we are guessing wrong and has a higher entropy
        # thus we need the generate() for the model
        return logits, loss


    def generate(self, idx, max_new_tokens):
        '''
        Extend the B x T to B x (T + max_new_tokens)

        idx (B x T)    : current context of some chars in some batch
        max_new_tokens : number of tokens to generate and append

        Continuing the tiny C=3 example from forward():
            C = 3 => { 0 -> 'a', 1 -> 'b', 2 -> 'c' }
            Initial idx (B=2, T=3):
                idx = [
                    [0, 1, 2],   # batch 0 ("abc")
                    [1, 1, 0],   # batch 1 ("bba")
                ]
        '''
        for _ in range(max_new_tokens):
            # gets the predictions: logits shape is (B, T, C) = (2, 3, 3)
            '''
            logits = [
                # batch 0: [0, 1, 2]
                [
                    [ 1.0,  2.0,  0.5],   # t=0 ('a')
                    [-0.5,  0.1,  3.0],   # t=1 ('b')
                    [ 2.2, -1.0,  0.4],   # t=2 ('c')  <-- last time step (-1)
                ],
                # batch 1: [1, 1, 0]
                [
                    [-0.5,  0.1,  3.0],   # t=0 ('b')
                    [-0.5,  0.1,  3.0],   # t=1 ('b')
                    [ 1.0,  2.0,  0.5],   # t=2 ('a')  <-- last time step (-1)
                ]
            ]
            '''
            logits, loss = self(idx)

            # Focus only on the last time step (t = -1) because we only need
            # the scores for what comes AFTER the final token in each sequence.
            # Plucks out t=-1 across all batches: (B, T, C) -> (B, C) = (2, 3)
            '''
            logits = [
                [ 2.2, -1.0,  0.4],   # batch 0: scores after 'c' (t=2)
                [ 1.0,  2.0,  0.5],   # batch 1: scores after 'a' (t=2)
            ]  # shape: (2, 3)
            '''
            logits = logits[:, -1, :]  # (B, C)

            # Apply softmax across the C dimension (dim=-1) to turn raw scores
            # into probabilities that sum to 1.0 for each batch.
            '''
            probs = [
                [0.829, 0.034, 0.137],   # batch 0: 82.9% 'a', 3.4% 'b', 13.7% 'c'
                [0.231, 0.629, 0.140],   # batch 1: 23.1% 'a', 62.9% 'b', 14.0% 'c'
            ]  # shape: (2, 3)
            '''
            probs = F.softmax(logits, dim=-1)  # (B, C)

            # Sample 1 token ID from each batch's probability distribution.
            # Higher probability = more likely to be picked (not strictly argmax).
            '''
            # Suppose batch 0 samples 0 ('a') and batch 1 samples 1 ('b'):
            idx_next = [
                [0],   # batch 0's newly sampled token
                [1],   # batch 1's newly sampled token
            ]  # shape: (2, 1)
            '''
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # Append the sampled token to the end of each sequence along dim=1 (time)
            '''
            idx = [
                [0, 1, 2, 0],   # batch 0 ("abca")
                [1, 1, 0, 1],   # batch 1 ("bbab")
            ]  # shape: (B, T + 1) = (2, 4)
            '''
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T + 1)
        return idx


m = BigramLanguageModel(vocab_size).to(device)
logits, loss = m(xb, yb)
print(logits.shape)
print('**************************')
print(loss)

print("-----------------------------------------------------------------------")

# Generate 100 tokens based on the model
# Context is not used yet to generate the next char.
print(f'Generated: \n{decode(m.generate(torch.zeros((1, 1), dtype=torch.long, device=device), max_new_tokens=100)[0].tolist())}')

print("-----------------------------------------------------------------------")

# Train the model

# ---------------------- Create an Optimizer ----------------------
# optimizer = torch.optim.SGD(m.parameters(), lr=1e-3) - this will take the gradients and updates the parameters.
optimizer = torch.optim.AdamW(m.parameters(), lr=1e-3)

BATCH_SIZE = 32
for steps in range(30000):
    # Sample a batch of data
    xb, yb = get_batch('train')

    # Evaluate the loss
    logits, loss = m(xb, yb)

    # zeroing out the gradient from the previous step
    optimizer.zero_grad(set_to_none=True)

    # Getting the gradients for all the parameters
    loss.backward()

    # Update our parameters
    optimizer.step()

print(f'Loss : {loss.item()}')

# Generate 100 tokens based on the model
# Context is not used yet to generate the next char.
print(f'Generated: \n{decode(m.generate(torch.zeros((1, 1), dtype=torch.long, device=device), max_new_tokens=400)[0].tolist())}')


print("-----------------------------------------------------------------------")

