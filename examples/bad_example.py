"""A small CNN with dropout, where one of 4,096 images was never scaled from 0-255 to 0-1."""

import torch
from torch import nn

import hindstep

torch.manual_seed(0)


def make_data(n=4096, classes=8, size=16):
    """Noisy copies of a few random shapes."""
    shapes = (torch.rand(classes, 1, size // 4, size // 4) > 0.5).float()
    shapes = nn.functional.interpolate(shapes, size=size)
    y = torch.randint(classes, (n,))
    x = (shapes[y] * 0.6 + 0.5 * torch.rand(n, 1, size, size)).clamp(0, 1)
    x[2741] *= 255  # the bug
    return torch.utils.data.TensorDataset(x, y)


model = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Dropout(0.2), nn.Linear(512, 64), nn.ReLU(), nn.Linear(64, 8),
)  # fmt: skip
optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 256)
loader = torch.utils.data.DataLoader(make_data(), batch_size=32, shuffle=True)

for x, y in hindstep.steps(loader, epochs=2, model=model, optimizer=optimizer, scheduler=scheduler):
    loss = nn.functional.cross_entropy(model(x), y, label_smoothing=0.1)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
    if hindstep.current_step() % 32 == 0:
        print(f"step {hindstep.current_step():4d}  loss {loss.item():.4f}")
