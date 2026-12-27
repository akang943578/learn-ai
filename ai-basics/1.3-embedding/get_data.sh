#!/usr/bin/env bash
# 下载本篇用到的数据和权重到当前目录(在 1.3-embedding 目录下运行)。
# text8:约 31 MB 的 zip,解压后 100,000,000 字节。GPT-2 权重:Hugging Face 上 openai-community/gpt2 的 model.safetensors,548,105,171 字节。
# 只跑第三节 skip-gram 和第五节 gensim 的话,可以用 bash get_data.sh text8 只下载 text8。
set -e
if [ ! -f text8 ]; then
  curl -sSL -o text8.zip http://mattmahoney.net/dc/text8.zip
  unzip -o text8.zip && rm text8.zip
fi
ls -l text8
if [ "$1" != "text8" ] && [ ! -f gpt2.safetensors ]; then
  curl -sSL -o gpt2.safetensors https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
fi
[ -f gpt2.safetensors ] && ls -l gpt2.safetensors
exit 0
