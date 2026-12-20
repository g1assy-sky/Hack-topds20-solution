#!/usr/bin/env python3
"""Train a six-feature-per-cell snake-scan classifier and export FLY1."""
"""python maincode.py --device cpu --epochs 30"""


import argparse
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from fly_emulator import Model, pack


PATH = [
    (r, c) for r in range(4)
    for c in (range(4) if (r % 2 == 0) else range(3, -1, -1))
]

class Solver(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 8, 3),
            nn.ReLU(),
            nn.Conv2d(8, 8, 3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(72, 32),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(96, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        x = x.float() / 255.0
        patches = torch.stack(
            [x[:, r * 7:r * 7 + 7, c * 7:c * 7 + 7] for r, c in PATH],
            dim=1,
        )
        f = self.cnn(patches.reshape(-1, 1, 7, 7))[:, :6]
        return self.head(f.reshape(-1, 96))



def export(net, output):
    weights = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.cnn.state_dict().items()}
    commands = []


    def op(name, *args):
        commands.append(' '.join(map(str, (name, *args))))
        return len(commands) + 1


    def const(x):
        a = np.atleast_2d(np.asarray(x, dtype=np.float32))
        commands.append(f'const {a.shape[0]} {a.shape[1]}\n' + '\n'.join((' '.join((format(float(v), '.9g') for v in row)) for row in a)))
        return len(commands) + 1
    old = op('subarray', 0, 0, 1, 6, 96)
    f = op('subarray', 1, 0, 1, 0, 6)
    memory = op('concat', old, f)
    phase = op('subarray', 0, 0, 1, 96, 112)
    next_phase = op('mul', phase, const(np.eye(16, k=1, dtype=np.float32)))
    h = memory
    for layer in net.head:
        if isinstance(layer, nn.Linear):
            h = op(
                'add',
                op('mul', h, const(layer.weight.detach().cpu().numpy().T)),
                const(layer.bias.detach().cpu().numpy())
            )
        elif isinstance(layer, nn.ReLU):
            h = op('relu', h)
    final = op('subarray', phase, 0, 1, 15, 16)
    classes = op('prod', h, final)
    abs_h = op('add', op('relu', h), op('relu', op('prod', h, const([-1]))))
    bound = op('add', op('mul', abs_h, const(np.ones((10, 1), np.float32))), const([1]))
    table = np.zeros((16, 6), np.float32)
    for i, ((r, c), (rr, cc)) in enumerate(zip(PATH, PATH[1:])):
        a = 1 if rr > r else 0 if rr < r else 3 if cc > c else 2
        table[i, a] = 1
    moves = op('mul', phase, const(table))
    moves = op('add', moves, op('prod', op('prod', final, bound), const([-1])))
    op('concat', memory, next_phase)
    op('concat', classes, moves)
    output.write_bytes(pack(weights, '\n'.join(commands) + '\n'))
    return Model.load(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('train.npz'))
    p.add_argument('--output', type=Path, default=Path('model.fly'))
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--val-size', type=int, default=6000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument(
        '--verify',
        type=int,
        default=200,
        help='number of validation examples checked with official emulator'
    )
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.threads, args.val_size) < 1 or args.verify < 1 or args.lr <= 0:
        p.error('invalid training parameters')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    with np.load(args.data, allow_pickle=False) as d:
        x = torch.from_numpy(d['images'])
        y = torch.from_numpy(d['labels']).long()
    if not 0 < args.val_size < len(x):
        p.error('invalid validation size')
    idx = torch.randperm(len(x), generator=torch.Generator().manual_seed(args.seed))
    vi, ti = (idx[:args.val_size], idx[args.val_size:])
    train = DataLoader(TensorDataset(x[ti], y[ti]), batch_size=args.batch_size, shuffle=True)
    val = DataLoader(TensorDataset(x[vi], y[vi]), batch_size=args.batch_size)
    net = Solver().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loss_fn = nn.CrossEntropyLoss()
    best = -1
    best_state = None
    print(f'Device: {device}; train={len(ti)}; val={len(vi)}', flush=True)
    for epoch in range(args.epochs):
        net.train()
        total = 0.0
        correct = 0
        for xb, yb in train:
            xb, yb = (xb.to(device), yb.to(device))
            opt.zero_grad(set_to_none=True)
            logits = net(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            correct += int((logits.argmax(1) == yb).sum())
        net.eval()
        vc = 0
        with torch.no_grad():
            for xb, yb in val:
                vc += int((net(xb.to(device)).argmax(1) == yb.to(device)).sum())
        acc = vc / len(vi)
        if acc > best:
            best = acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        sched.step()
        print(
            f'Epoch {epoch + 1:02d}/{args.epochs}: loss={total / len(ti):.4f} train={correct / len(ti):.2%} val={acc:.2%} best={best:.2%}',
            flush=True
        )
    net.load_state_dict(best_state)
    net.cpu().eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model = export(net, args.output)
    n = min(args.verify, len(vi))
    ids = vi[:n]
    with torch.no_grad():
        expected = net(x[ids]).argmax(1).numpy()
    actual = []
    for i in ids.tolist():
        result = model.episode(x[i].numpy(), seed=args.seed)
        if result['steps'] != 16 or result['path'] != [list(p) for p in PATH]:
            raise RuntimeError('Incorrect emulator trajectory')
        actual.append(result['prediction'])
    actual = np.asarray(actual)
    if not np.array_equal(expected, actual):
        raise RuntimeError(f'Export mismatch: {np.sum(expected != actual)} / {n}')
    print(f'Emulator agreement: {n}/{n}; subset accuracy: {np.mean(actual == y[ids].numpy()):.2%}')
    print(f'Best validation accuracy: {best:.2%}; graph: {model.program.stats}')
    print(f'Created {args.output} ({args.output.stat().st_size} bytes)')


if __name__ == '__main__':
    main()
