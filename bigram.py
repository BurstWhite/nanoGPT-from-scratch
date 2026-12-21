import matplotlib.pyplot as plt
import torch
from torch import nn
from tqdm import trange

with open("input.txt", "r", encoding="utf-8") as f:
    texts = f.read()

chars = sorted(set(texts))
vocab_size = len(chars)
batch_size = 32
block_size = 8
iter = 3000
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


class BigramModel(nn.Module):
    def __init__(self, n_embed):
        super().__init__()
        self.embeddingTable = nn.Embedding(n_embed, n_embed)

    def forward(self, idx, tar=None):
        logits = self.embeddingTable(idx)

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
            logits, _ = self(idx)
            logits = logits[:, -1, :]

            probs = nn.functional.softmax(logits, dim=-1)
            new_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, new_idx), dim=1)

        return idx

    def parameters(self):
        return [p for p in self.embeddingTable.parameters()]


model = BigramModel(vocab_size)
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
