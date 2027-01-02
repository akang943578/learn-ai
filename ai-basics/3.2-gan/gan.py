"""Train a two-dimensional GAN with NumPy on one CPU thread."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import argparse
from pathlib import Path
import numpy as np

ANGLES = np.arange(8) * np.pi / 4
CENTERS = 2 * np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def real_points(rng, n):
    return CENTERS[rng.integers(8, size=n)] + rng.normal(0, .08, (n, 2))


class Network:
    def __init__(self, rng, output_size, rate):
        self.layers = []
        for a, b in zip((2, 32, 32), (32, 32, output_size)):
            self.layers.append((rng.normal(0, (2/a)**.5, (a, b)), np.zeros(b)))
        self.m = [(np.zeros_like(w), np.zeros_like(b)) for w, b in self.layers]
        self.v = [(np.zeros_like(w), np.zeros_like(b)) for w, b in self.layers]
        self.step = 0
        self.rate = rate

    def forward(self, x):
        history = []
        for i, (w, b) in enumerate(self.layers):
            h = x @ w + b
            history.append((x, h))
            x = np.where(h > 0, h, .2*h) if i < 2 else h
        return x, history

    def backward(self, grad, history, update=True):
        if update:
            self.step += 1
        for i in reversed(range(len(self.layers))):
            w, b = self.layers[i]
            x, h = history[i]
            if i < 2:
                grad = grad * np.where(h > 0, 1., .2)
            input_grad = grad @ w.T
            if update:
                for p, dp, m, v in zip((w, b), (x.T @ grad, grad.sum(0)), self.m[i], self.v[i]):
                    m[:] = .5*m + .5*dp
                    v[:] = .999*v + .001*dp**2
                    p -= self.rate * (m / (1-.5**self.step)) / (np.sqrt(v / (1-.999**self.step)) + 1e-8)
            grad = input_grad
        return grad


def probability(logits):
    return np.exp(-np.logaddexp(0, -logits))


def one_round(rng, G, D, n=64):
    real = real_points(rng, n)
    fake, _ = G.forward(rng.normal(size=(n, 2)))
    scores, trace = D.forward(np.vstack((real, fake)))
    labels = np.vstack((np.ones((n, 1)), np.zeros((n, 1))))
    D.backward((probability(scores) - labels) / (2*n), trace)

    fake, g_trace = G.forward(rng.normal(size=(n, 2)))
    scores, d_trace = D.forward(fake)
    point_grad = D.backward((probability(scores) - 1) / n, d_trace, update=False)
    G.backward(point_grad, g_trace)


def assess(points):
    distance = np.linalg.norm(points[:, None] - CENTERS, axis=2)
    near = distance.min(axis=1) <= .25
    counts = np.bincount(distance[near].argmin(axis=1), minlength=8)
    return int((counts >= .01*len(points)).sum()), near.mean(), counts.tolist()


def run():
    results = {'real': real_points(np.random.default_rng(101), 4096)}
    noise = np.random.default_rng(100).normal(size=(4096, 2))
    for label, g_rate in [('baseline', .001), ('fast_G', .01)]:
        rng = np.random.default_rng(42)
        G = Network(rng, 2, g_rate)
        D = Network(rng, 1, .001)
        for _ in range(3500):
            one_round(rng, G, D)
        results[label] = G.forward(noise)[0]
    for label, points in results.items():
        covered, near, counts = assess(points)
        print(f'{label}: coverage={covered}/8 near={near:.1%} counts={counts}')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--images', type=Path)
    args = parser.parse_args()
    results = run()
    if args.images:
        from figures import draw
        draw(results, args.images)
