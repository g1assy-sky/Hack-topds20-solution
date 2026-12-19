"""FLY1 reference runtime. Participant models are data, never Python code.

Canonical execution is one episode at a time. All graph shapes and budgets
are checked before any participant-controlled matrix operation is executed.
"""
import argparse
import io
import json
import math
import os
from pathlib import Path
import re
import stat

# Set before importing NumPy in the standalone CLI / judge process.
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import numpy as np

VERSION = 'FLY1'
STATE, FEATURES, STEPS = 112, 32, 16
MAX_BYTES = 4_000_000
MAX_LINE = 32_768
MAX_COMMANDS = 256
MAX_DIM = 512
MAX_CONSTANTS = 100_000
MAX_ARRAY = 65_536
MAX_RETAINED = 262_144
MAX_COST = 500_000
CNN_SHAPES = {'0.weight': (8, 1, 3, 3), '0.bias': (8,),
              '2.weight': (8, 8, 3, 3), '2.bias': (8,),
              '5.weight': (32, 72), '5.bias': (32,)}
FLOAT = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z')
UINT = re.compile(r'[0-9]{1,7}\Z')
ARITY = {'add': 2, 'prod': 2, 'mul': 2, 'tr': 1, 'concat': 2,
         'subarray': 5, 'relu': 1, 'tanh': 1, 'sigmoid': 1}


class InvalidModel(ValueError):
    """Deterministic rejection of invalid or over-budget model data."""


def require(condition, message):
    if not condition:
        raise InvalidModel(message)


def read_bounded(path):
    # No stat/open race, FIFO blocking, device reads, or symlink traversal.
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, 'O_NOFOLLOW', 0)
    try:
        fd = os.open(path, flags)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            require(stat.S_ISREG(info.st_mode), 'model must be a regular file')
            require(info.st_size <= MAX_BYTES, 'model exceeds byte limit')
            data = stream.read(MAX_BYTES + 1)
    except OSError as exc:
        raise InvalidModel('cannot read model file') from exc
    require(len(data) <= MAX_BYTES, 'model exceeds byte limit')
    return data


def uint(token):
    require(UINT.fullmatch(token) is not None, 'invalid integer')
    return int(token)


def number(token):
    require(len(token) <= 40 and FLOAT.fullmatch(token) is not None,
            'invalid float token')
    value = float(token)
    require(math.isfinite(value) and abs(value) <= np.finfo(np.float32).max,
            'non-finite float32 constant')
    return value


class Reader:
    def __init__(self, data):
        require(isinstance(data, bytes) and len(data) <= MAX_BYTES, 'invalid model bytes')
        require(all(c in (9, 10, 13) or 32 <= c <= 126 for c in data),
                'only ASCII text is allowed')
        self.stream = io.StringIO(data.decode('ascii'))

    def line(self, skip=True):
        while True:
            line = self.stream.readline(MAX_LINE + 2)
            require(len(line) <= MAX_LINE, 'line exceeds limit')
            if not line:
                return None
            tokens = line.split()
            if skip and (not tokens or tokens[0].startswith('#')):
                continue
            return tokens

    def matrix(self, rows, cols):
        require(1 <= rows <= MAX_DIM and 1 <= cols <= MAX_DIM and
                rows * cols <= MAX_ARRAY, 'invalid matrix size')
        array = np.empty((rows, cols), dtype=np.float32)
        for i in range(rows):
            tokens = self.line(skip=False)
            require(tokens is not None and len(tokens) == cols, 'invalid constant row')
            array[i] = [number(token) for token in tokens]
        array.flags.writeable = False
        return array


class Program:
    def __init__(self, reader):
        self.commands = []
        self.shapes = [(1, STATE), (1, FEATURES)]
        retained, constants, cost = STATE + FEATURES, 0, 0
        while (tokens := reader.line()) is not None:
            require(len(self.commands) < MAX_COMMANDS, 'too many commands')
            op = tokens[0]
            if op == 'const':
                require(len(tokens) == 3, 'const requires two dimensions')
                rows, cols = map(uint, tokens[1:])
                constants += rows * cols
                require(constants <= MAX_CONSTANTS, 'too many constant elements')
                shape, args, work = (rows, cols), None, 0
            else:
                require(op in ARITY and len(tokens) == ARITY[op] + 1, 'invalid command')
                args = tuple(uint(t) for t in tokens[1:])
                refs = args[:1] if op in ('subarray', 'tr', 'relu', 'tanh', 'sigmoid') else args
                require(all(i < len(self.shapes) for i in refs), 'invalid result reference')
                a = self.shapes[args[0]]
                if op in ('add', 'prod'):
                    b = self.shapes[args[1]]
                    require(all(x == y or x == 1 or y == 1 for x, y in zip(a, b)),
                            'incompatible broadcast')
                    shape = tuple(max(x, y) for x, y in zip(a, b))
                    work = 4 * math.prod(shape)
                elif op == 'mul':
                    b = self.shapes[args[1]]
                    require(a[1] == b[0], 'incompatible matrix product')
                    shape = (a[0], b[1])
                    work = 2 * a[0] * a[1] * b[1] + math.prod(shape)
                elif op == 'concat':
                    b = self.shapes[args[1]]
                    require(a[0] == b[0], 'incompatible concatenation')
                    shape = (a[0], a[1] + b[1])
                    work = 2 * math.prod(shape)
                elif op == 'tr':
                    shape, work = a[::-1], math.prod(a)
                elif op == 'subarray':
                    _, x1, x2, y1, y2 = args
                    shape = (min(x2, a[0]) - min(x1, a[0]),
                             min(y2, a[1]) - min(y1, a[1]))
                    work = math.prod(shape)
                else:
                    shape = a
                    work = (32 if op in ('tanh', 'sigmoid') else 4) * math.prod(a)
            require(all(1 <= d <= MAX_DIM for d in shape) and math.prod(shape) <= MAX_ARRAY,
                    'result exceeds shape limit or is empty')
            retained += math.prod(shape)
            cost += work
            require(retained <= MAX_RETAINED, 'retained element budget exceeded')
            require(cost <= MAX_COST, 'compute budget exceeded')
            # Parse constant values only AFTER dimensions and aggregate limits pass.
            if op == 'const':
                args = reader.matrix(*shape)
            self.commands.append((op, args))
            self.shapes.append(shape)
        require(len(self.commands) >= 2 and self.shapes[-2:] == [(1, STATE), (1, 16)],
                'final outputs must have shapes (1,112), (1,16)')
        self.stats = {'commands': len(self.commands), 'constant_elements': constants,
                      'retained_elements': retained, 'cost_per_step': cost}

    def __call__(self, state, features):
        require(state.shape == (1, STATE) and features.shape == (1, FEATURES) and
                state.dtype == features.dtype == np.float32 and
                np.isfinite(state).all() and np.isfinite(features).all(), 'invalid runtime inputs')
        result = [state, features]
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
                for op, args in self.commands:
                    if op == 'const':
                        value = args
                    elif op == 'add':
                        value = result[args[0]] + result[args[1]]
                    elif op == 'prod':
                        value = result[args[0]] * result[args[1]]
                    elif op == 'mul':
                        value = np.einsum('ik,kj->ij', result[args[0]], result[args[1]], optimize=False)
                    elif op == 'tr':
                        value = result[args[0]].T
                    elif op == 'concat':
                        value = np.concatenate((result[args[0]], result[args[1]]), axis=1)
                    elif op == 'subarray':
                        i, x1, x2, y1, y2 = args
                        value = result[i][x1:x2, y1:y2]
                    elif op == 'relu':
                        value = np.maximum(result[args[0]], np.float32(0))
                    elif op == 'tanh':
                        value = np.tanh(result[args[0]])
                    else:
                        x = result[args[0]]
                        value = np.exp(-np.logaddexp(np.float32(0), -x))
                    # Constants were checked once during parsing.
                    if op != 'const':
                        require(np.isfinite(value).all(), 'non-finite intermediate result')
                    result.append(value)
        except FloatingPointError as exc:
            raise InvalidModel('floating point overflow') from exc
        return result[-2], result[-1]


class Model:
    def __init__(self, data):
        reader = Reader(data)
        require(reader.line() == [VERSION], 'expected FLY1 header')
        self.weights = {}
        for name, shape in CNN_SHAPES.items():
            require(reader.line() == ['cnn', name], 'invalid CNN block order')
            self.weights[name] = reader.matrix(1, math.prod(shape)).reshape(shape) if len(shape) == 1 else self._tensor(reader, shape)
        require(reader.line() == ['program'], 'missing program section')
        self.program = Program(reader)

    @staticmethod
    def _tensor(reader, shape):
        # Rows are output channels/neurons, remaining dimensions are flattened.
        return reader.matrix(shape[0], math.prod(shape[1:])).reshape(shape)

    @classmethod
    def load(cls, path):
        return cls(read_bounded(path))

    def cnn(self, patch):
        require(patch.shape == (7, 7) and patch.dtype == np.float32 and
                np.isfinite(patch).all(), 'invalid patch')
        x = patch[None, :, :]
        try:
            with np.errstate(over='raise', invalid='raise', under='ignore'):
                for prefix in ('0', '2'):
                    w, b = self.weights[prefix + '.weight'], self.weights[prefix + '.bias']
                    windows = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(1, 2))
                    # Fixed contraction order; no BLAS planner or unbounded shape.
                    x = np.maximum(np.einsum('ihwkl,oikl->ohw', windows, w, optimize=False)
                                   + b[:, None, None], np.float32(0))
                    require(np.isfinite(x).all(), 'CNN overflow')
                x = np.maximum(np.einsum('ik,kj->ij', x.reshape(1, 72), self.weights['5.weight'].T, optimize=False)
                               + self.weights['5.bias'], np.float32(0))
                require(np.isfinite(x).all(), 'CNN overflow')
                return x
        except FloatingPointError as exc:
            raise InvalidModel('CNN floating point overflow') from exc

    def episode(self, image, seed=0):
        require(image.shape == (28, 28) and image.dtype == np.uint8, 'expected uint8 image 28x28')
        state = np.zeros((1, STATE), dtype=np.float32)
        state[0, 96] = 1
        row = col = 0
        rng = np.random.Generator(np.random.PCG64(seed))
        path, actions = [], []
        pixels = image.astype(np.float32) / np.float32(255)
        for step in range(STEPS):
            path.append([row, col])
            patch = pixels[row*7:row*7+7, col*7:col*7+7]
            state, scores = self.program(state, self.cnn(patch))
            action = int(np.argmax(scores[0]))
            actions.append(action)
            if action < 10:
                return {'prediction': action, 'steps': step + 1,
                        'path': path, 'actions': actions}
            if action == 15:
                row, col = map(int, rng.integers(0, 4, size=2))
            else:
                row = min(3, max(0, row + (action == 11) - (action == 10)))
                col = min(3, max(0, col + (action == 13) - (action == 12)))
        return {'prediction': -1, 'steps': STEPS, 'path': path, 'actions': actions}


def pack(weights, program):
    """Local export helper for trusted training results; emits the FLY1 text format."""
    lines = [VERSION]
    require(set(weights) == set(CNN_SHAPES), 'unexpected CNN weights')
    for name, shape in CNN_SHAPES.items():
        a = np.asarray(weights[name])
        require(a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all(), 'invalid CNN weights')
        lines.append('cnn ' + name)
        rows = a.reshape(1 if len(shape) == 1 else shape[0], -1)
        lines.extend(' '.join(format(float(x), '.9g') for x in row) for row in rows)
    lines.extend(['program', program])
    data = ('\n'.join(lines) + '\n').encode('ascii')
    Model(data)  # Export must pass precisely the same parser as the judge.
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('--evaluate', metavar='DATASET_NPZ', help='trusted local images/labels NPZ')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    try:
        model = Model.load(args.model)
        result = {'version': VERSION, 'valid': True, **model.program.stats}
        if args.evaluate:
            with np.load(args.evaluate, allow_pickle=False) as data:
                images, labels = data['images'], data['labels']
            require(images.dtype == np.uint8 and images.ndim == 3 and images.shape[1:] == (28, 28), 'invalid local dataset')
            require(labels.shape == (len(images),) and len(images) > 0 and
                    np.issubdtype(labels.dtype, np.integer) and np.all((0 <= labels) & (labels < 10)), 'invalid local labels')
            predictions = [model.episode(im, np.random.SeedSequence([args.seed, i]))['prediction']
                           for i, im in enumerate(images)]
            correct = int(np.sum(np.asarray(predictions) == labels))
            result.update(correct=correct, total=len(images), accuracy=correct / len(images))
        print(json.dumps(result, sort_keys=True))
    except InvalidModel as exc:
        print(json.dumps({'valid': False, 'error': str(exc)}))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
