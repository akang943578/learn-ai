"""A two-dimensional MNIST VAE; labels are used only to color the plot."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 4))
        self.decoder = nn.Sequential(nn.Linear(2, 128), nn.ReLU(), nn.Linear(128, 784))

    def encode(self, x):
        return self.encoder(x).chunk(2, dim=1)


def sample_z(mu, logvar, eps):
    return mu + (0.5 * logvar).exp() * eps


def costs(logits, x, mu, logvar):
    reconstruction = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(1)
    kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(1)
    return reconstruction, kl


def load_mnist(path):
    if not path.exists():
        url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
        with urlopen(url, timeout=60) as stream:
            data = stream.read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1":
        raise ValueError("MNIST checksum mismatch")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    with np.load(path) as d:
        def pixels(key, count):
            return torch.from_numpy(d[key][:count]).flatten(1).float() / 255
        return pixels("x_train", 12000), pixels("x_test", 1000), d['y_test'][:1000]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('mnist.npz'))
    parser.add_argument('--images', type=Path, default=Path('images'))
    args = parser.parse_args()
    torch.manual_seed(31)
    torch.set_num_threads(1)
    train, test, colors = load_mnist(args.data)
    model = VAE()
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    eval_eps = torch.randn(len(test), 2, generator=torch.Generator().manual_seed(99))
    print(f'train={len(train)} test={len(test)} latent=2 batch=128')
    for epoch in range(1, 9):
        for indices in torch.randperm(len(train)).split(128):
            x = train[indices]
            mu, logvar = model.encode(x)
            z = sample_z(mu, logvar, torch.randn_like(mu))
            reconstruction, kl = costs(model.decoder(z), x, mu, logvar)
            opt.zero_grad()
            (reconstruction + kl).mean().backward()
            opt.step()
        if epoch in (1, 4, 8):
            with torch.no_grad():
                mu, logvar = model.encode(test)
                z = sample_z(mu, logvar, eval_eps)
                rec, kl = costs(model.decoder(z), test, mu, logvar)
                print(f'epoch={epoch} test_rec={rec.mean():.2f} test_kl={kl.mean():.2f} total={(rec + kl).mean():.2f}')

    with torch.no_grad():
        mu, logvar = model.encode(test)
        reconstruction = model.decoder(mu[:6]).sigmoid()
        samples = torch.randn(6, 2, generator=torch.Generator().manual_seed(7))
        generated = model.decoder(samples).sigmoid()
        print(f'first_test_mu=({mu[0,0]:.3f}, {mu[0,1]:.3f})')
        print(f'first_prior_z=({samples[0,0]:.3f}, {samples[0,1]:.3f})')
        from figures import draw_all
        draw_all(args.images, test[:6], reconstruction, generated, mu, colors)


if __name__ == '__main__':
    main()
