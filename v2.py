import torch
from torch import nn

with open("input.txt", "r", encoding="utf-8") as f:
    texts = f.read()

chars = sorted(set(texts))
vocab_size = len(chars)
batch_size = 32
n_embed = 32
block_size = 8
iter = 5000
eval_iter = 300
device = "mps" if torch.mps.is_available() else "cpu"

stoi = {s: i for i, s in enumerate(chars)}
itos = {i: s for s, i in stoi.items()}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: [itos[i] for i in l]

data = torch.tensor(encode(texts), dtype=torch.long)

n = data.shape[0]

train_data = data[: int(n * 0.9)]
val_data = data[int(n * 0.9) :]


def create_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))

    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        _, T, C = x.shape
        k = self.key(x)
        q = self.query(x)

        W = q @ k.transpose(-2, -1) * C**-0.5
        W = W.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        W = torch.nn.functional.softmax(W, dim=-1)

        v = self.value(x)
        out = W @ v
        return out


class BigramModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddingTable = nn.Embedding(vocab_size, n_embed)
        self.positionalEmbeddingTable = nn.Embedding(block_size, n_embed)
        self.sa_head = Head(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, tar=None):
        B, T = idx.shape
        token_embeds = self.embeddingTable(idx)  # (B, T, n_embed)
        pos_embeds = self.positionalEmbeddingTable(
            torch.arange(T, device=device)
        )  # (T, n_embed)
        x = token_embeds + pos_embeds  # (B, T, n_embed) by broadcasting
        x = self.sa_head(x)  # (B, T, n_embed)
        logits = self.lm_head(x)

        if tar is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            tar = tar.view(-1)

            loss = nn.functional.cross_entropy(logits, tar)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]

            probs = nn.functional.softmax(logits, dim=-1)
            new_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, new_idx), dim=1)

        return idx


model = BigramModel()
model = model.to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()

    for split in ["train", "val"]:
        losses = torch.zeros(eval_iter)
        for k in range(eval_iter):
            X, Y = create_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()

    return out


for k in range(iter):
    Xb, Yb = create_batch("train")
    logits, loss = model(Xb, Yb)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

    if k % eval_iter == 0:
        losses = estimate_loss()
        print(f"iter: {k}, train: {losses['train']:.4f}, val: {losses['val']:.4f}")


print(
    "".join(
        decode(
            model.generate(
                torch.zeros((1, 1), dtype=torch.long).to(device), max_new_tokens=500
            )[0].tolist()
        )
    )
)
