"""A character-level GPT trained on the Python standard library's own source code."""

import argparse
import sysconfig
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import hindstep

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=300)
p.add_argument("--width", type=int, default=192)
p.add_argument("--layers", type=int, default=4)
p.add_argument("--context", type=int, default=128)
p.add_argument("--batch-size", type=int, default=32)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--device", default="cpu")
args = p.parse_args()

torch.manual_seed(0)
files = sorted(Path(sysconfig.get_path("stdlib")).glob("*.py"))[:60]
text = b"".join(f.read_bytes() for f in files)
tokens = torch.frombuffer(bytearray(text), dtype=torch.uint8).long()


class Chunks(torch.utils.data.Dataset):
    def __len__(self):
        return (len(tokens) - 1) // args.context

    def __getitem__(self, i):
        chunk = tokens[i * args.context : (i + 1) * args.context + 1]
        return chunk[:-1], chunk[1:]


class Block(nn.Module):
    def __init__(self, width, heads=6):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width), nn.Dropout(0.1)
        )

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, c))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(256, args.width)
        self.pos = nn.Parameter(torch.zeros(args.context, args.width))
        self.blocks = nn.Sequential(*(Block(args.width) for _ in range(args.layers)))
        self.ln = nn.LayerNorm(args.width)
        self.head = nn.Linear(args.width, 256)

    def forward(self, x):
        return self.head(self.ln(self.blocks(self.tok(x) + self.pos)))


model = GPT().to(args.device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
loader = torch.utils.data.DataLoader(
    Chunks(), batch_size=args.batch_size, shuffle=True, drop_last=True
)

for x, y in hindstep.steps(loader, epochs=100, model=model, optimizer=opt):
    x, y = x.to(args.device), y.to(args.device)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad()
    loss.backward()
    opt.step()
    step = hindstep.current_step()
    if step % 50 == 0:
        print(f"step {step:4d}  loss {loss.item():.4f}")
    if step + 1 == args.steps:
        break
