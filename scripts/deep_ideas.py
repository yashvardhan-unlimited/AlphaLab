"""Deep learning on the raw graph: do two well-known kinds of network see something in the last week of candles?

  CNN  slides small windows over the graph, the way image recognition looks at a picture
  GRU  reads the graph hour by hour and keeps a memory

Same rules as ml_ideas.py: they learn only from the past, then predict the next six months. The predictions are added to the same
file, so afterwards `ml_ideas.py design` (or check) also shows them. Needs torch, which this project does not install, so run it with
a Python that has it, after `ml_ideas.py learn`:   python scripts\\deep_ideas.py
"""
import numpy as np
import torch
from torch import nn

HOURS, HORIZON = 168, 24
device = "cuda" if torch.cuda.is_available() else "cpu"


class CNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        layers, width = [], channels
        for out in (24, 32, 48):
            layers += [nn.Conv1d(width, out, 5, stride=2, padding=2), nn.BatchNorm1d(out), nn.ReLU(), nn.Dropout(0.2)]
            width = out
        self.body, self.head = nn.Sequential(*layers), nn.Linear(width, 1)

    def forward(self, x):
        return self.head(self.body(x).mean(dim=2))[:, 0]


class GRU(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body, self.head = nn.GRU(channels, 32, batch_first=True), nn.Sequential(nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, x):
        return self.head(self.body(x.transpose(1, 2)[:, ::2])[0][:, -1])[:, 0]


z = np.load("data/ml_facts.npz")
graph = torch.tensor(z["graph"], device=device)                                   # hours, coins, channels
y, ready, known, starts = torch.tensor(z["y"], device=device), z["ready"], z["known"], list(z["starts"])
back = torch.arange(-HOURS + 1, 1, device=device)
batch = lambda t, c: graph[t[:, None] + back, c[:, None]].transpose(1, 2)         # samples, channels, hours
saved = dict(np.load("data/ml_predictions.npz"))
hours = np.arange(len(ready))
for name, kind in (("CNN", CNN), ("GRU", GRU)):
    out = np.full(ready.shape, np.nan)
    for start, stop in zip(starts, starts[1:]):
        torch.manual_seed(7)
        pick = lambda mask: [torch.tensor(v, device=device) for v in np.nonzero(mask)]
        t, c = pick(ready & known & ((hours > HOURS) & (hours < start - HORIZON) & (hours % 8 == 0))[:, None])
        net = kind(graph.shape[2]).to(device)
        learner = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        for _ in range(4):
            for i in torch.randperm(len(t), device=device).split(512):
                loss = nn.functional.huber_loss(net(batch(t[i], c[i])), y[t[i], c[i]])
                learner.zero_grad()
                loss.backward()
                learner.step()
        net.eval()
        with torch.no_grad():
            say = lambda t, c: torch.cat([net(batch(a, b)) for a, b in zip(t.split(8192), c.split(8192))]).cpu().numpy()
            usual = say(t[::7], c[::7]).std()
            now = ready & ((hours >= start) & (hours < stop))[:, None]
            out[now] = say(*pick(now)) / usual
    saved[name] = out
    print(name, "done", flush=True)
np.savez("data/ml_predictions.npz", **saved)
