#!/usr/bin/env bash
# 用 torchvision 把 MNIST 下载到当前目录的 ./data/MNIST(约 55 MB 解压后)。文章里的数据也是用 torchvision 下载的。
set -e
python -c "import torchvision; torchvision.datasets.MNIST('./data', train=True, download=True); torchvision.datasets.MNIST('./data', train=False, download=True)"
ls -l data/MNIST/raw
