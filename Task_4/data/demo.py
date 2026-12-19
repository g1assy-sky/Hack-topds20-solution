"""Read an NPZ image, build a deliberately untrained FLY1 model, show a trace."""
import argparse
import json
from pathlib import Path

from fly_emulator import CNN_SHAPES, Model, STEPS, pack
import numpy as np

MOVE_NAMES = {10: 'up', 11: 'down', 12: 'left', 13: 'right', 14: 'idle', 15: 'random relocation'}


def make_demo(label=0, steps=STEPS, timeout=False):
    if not (0 <= label <= 9 and 1 <= steps <= STEPS):
        raise ValueError('Expected a label in 0..9 and 1..16 steps')
    weights = {k: np.zeros(s, dtype=np.float32) for k, s in CNN_SHAPES.items()}
    # Handwritten CNN: average the visible central-channel activations.
    weights['0.weight'][0, 0] = 1 / 9
    weights['2.weight'][0, 0] = 1 / 9
    weights['5.weight'][0, :9] = 1 / 9

    commands = []

    def op(name, *args):
        commands.append(' '.join(map(str, (name, *args))))
        return len(commands) + 1

    def const(values):
        a = np.atleast_2d(np.asarray(values, dtype=np.float32))
        commands.append(f'const {a.shape[0]} {a.shape[1]}\n' +
                        '\n'.join(' '.join(format(float(x), '.9g') for x in row) for row in a))
        return len(commands) + 1

    # Record a running brightness statistic in the first memory slot.
    # Deliberately do not use it to predict a class.
    old = op('subarray', 0, 0, 1, 0, 1)
    intensity = op('subarray', 1, 0, 1, 0, 1)
    signal = op('tanh', op('relu', intensity))
    centered = op('add', op('sigmoid', signal), const([-.5]))
    accumulated = op('add', old, op('prod', centered, const([1 / STEPS])))
    memory = op('concat', accumulated, op('subarray', 0, 0, 1, 1, 96))

    # Use all six movement actions. The first up and left hit a boundary.
    moves = [10, 12, 13, 11, 14, 15] * 3
    actions = moves[:STEPS - 1] + [14 if timeout else label]
    if not timeout:
        actions[steps - 1] = label
    table = np.zeros((STEPS, 16), dtype=np.float32)
    table[np.arange(STEPS), actions] = 1
    phase = op('subarray', 0, 0, 1, 96, 112)
    scores = op('mul', phase, op('tr', const(table.T)))
    next_phase = op('mul', phase, const(np.eye(STEPS, k=1, dtype=np.float32)))
    zero = const([0])
    op('concat', memory, next_phase)
    op('add', scores, zero)
    return pack(weights, '\n'.join(commands) + '\n')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, default=Path('train.npz'))
    cli.add_argument('--index', type=int, default=0)
    cli.add_argument('--seed', type=int, default=42)
    cli.add_argument('--label', type=int, choices=range(10), default=0)
    cli.add_argument('--steps', type=int, choices=range(1, 17), default=16)
    cli.add_argument('--timeout', action='store_true', help='never answer')
    cli.add_argument('--output', type=Path, default=Path('demo.fly'))
    args = cli.parse_args()
    with np.load(args.data, allow_pickle=False) as data:
        image = data['images'][args.index]  # uint8 (28, 28)
        true_label = int(data['labels'][args.index])
    args.output.write_bytes(make_demo(args.label, args.steps, args.timeout))
    result = Model.load(args.output).episode(image, args.seed)
    result['action_names'] = [MOVE_NAMES.get(a, f'answer {a}') for a in result['actions']]
    print(json.dumps(dict(index=args.index, image_shape=image.shape, dtype=str(image.dtype),
                          true_label=true_label, **result), indent=2))


if __name__ == '__main__':
    main()
