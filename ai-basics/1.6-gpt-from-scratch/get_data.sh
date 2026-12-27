#!/usr/bin/env bash
# 下载 tinyshakespeare(约 1.1 MB)到当前目录的 input.txt。文章第一节 1.1 用的就是这条命令。
set -e
curl -sSL -o input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
ls -l input.txt
