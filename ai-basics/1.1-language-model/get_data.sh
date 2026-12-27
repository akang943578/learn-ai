#!/usr/bin/env bash
# 下载 tinyshakespeare(约 1.1 MB)到当前目录的 input.txt。文章用的就是这份数据。
set -e
curl -sSL -o input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
ls -l input.txt
