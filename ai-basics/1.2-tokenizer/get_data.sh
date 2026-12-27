#!/usr/bin/env bash
# 下载本篇用到的两份数据到当前目录:
#   input.txt          tinyshakespeare,1,115,394 字节,和 1.1 相同
#   flores200_dataset/ FLORES-200(dev 和 devtest),压缩包约 25 MB,文章第十四节写的官方下载地址
set -e
[ -f input.txt ] || curl -sSL -o input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
ls -l input.txt
if [ ! -d flores200_dataset ]; then
  curl -sSL -o flores200_dataset.tar.gz https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz
  tar xzf flores200_dataset.tar.gz
  rm flores200_dataset.tar.gz
fi
ls flores200_dataset/devtest | wc -l
