# learn-ai

这是博客「AI 基础」系列的配套代码。文章发布在 EdgeEver 上,每篇对应 `ai-basics/` 下的一个目录,里面放文章正文里的代码和写文章时实际运行的脚本。

## 文章与目录对照表

| 篇号 | 标题 | 文章 | 代码目录 |
| --- | --- | --- | --- |
| 0.1 | 环境与 Python 最小集 | https://edgeever.jklands.com/share/ai-0-1-python-env | [ai-basics/0.1-python-env](ai-basics/0.1-python-env) |
| 0.2 | NumPy 与 PyTorch 张量 | https://edgeever.jklands.com/share/ai-0-2-tensors | [ai-basics/0.2-tensors](ai-basics/0.2-tensors) |
| 0.3 | 线性代数最小集 | https://edgeever.jklands.com/share/ai-0-3-linear-algebra | [ai-basics/0.3-linear-algebra](ai-basics/0.3-linear-algebra) |
| 0.4 | 微积分最小集:导数、梯度与梯度下降 | https://edgeever.jklands.com/share/ai-0-4-calculus | [ai-basics/0.4-calculus](ai-basics/0.4-calculus) |
| 0.5 | 概率与信息论最小集:分布、熵、交叉熵、困惑度 | https://edgeever.jklands.com/share/ai-0-5-probability | [ai-basics/0.5-probability](ai-basics/0.5-probability) |
| 0.6 | 反向传播与自动求导:从链式法则到手写一个迷你引擎 | https://edgeever.jklands.com/share/ai-0-6-backprop | [ai-basics/0.6-backprop](ai-basics/0.6-backprop) |
| 0.7 | 训练一个神经网络:在 MNIST 上从零写训练循环 | https://edgeever.jklands.com/share/ai-0-7-training | [ai-basics/0.7-training](ai-basics/0.7-training) |
| 1.1 | 语言模型是什么:从"数字符"到"预测下一个字" | https://edgeever.jklands.com/share/ai-1-1-language-model | [ai-basics/1.1-language-model](ai-basics/1.1-language-model) |
| 1.2 | 分词与 tokenizer:模型看到的不是字,也不是词 | https://edgeever.jklands.com/share/ai-1-2-tokenizer | [ai-basics/1.2-tokenizer](ai-basics/1.2-tokenizer) |
| 1.3 | 词向量与嵌入:一个 token 怎么变成一串数字 | https://edgeever.jklands.com/share/ai-1-3-embedding | [ai-basics/1.3-embedding](ai-basics/1.3-embedding) |
| 1.4 | 注意力机制:每个词怎么"看"句子里的别的词 | https://edgeever.jklands.com/share/ai-1-4-attention | [ai-basics/1.4-attention](ai-basics/1.4-attention) |
| 1.5 | 完整的 Transformer:残差、LayerNorm、前馈层、位置编码 | https://edgeever.jklands.com/share/ai-1-5-transformer | [ai-basics/1.5-transformer](ai-basics/1.5-transformer) |
| 1.6 | 从零写一个 GPT:在莎士比亚剧本上训练字符级 GPT 并生成 | https://edgeever.jklands.com/share/ai-1-6-gpt-from-scratch | [ai-basics/1.6-gpt-from-scratch](ai-basics/1.6-gpt-from-scratch) |
| 1.7 | 预训练与规模定律:数据、参数量、算力的关系 | https://edgeever.jklands.com/share/ai-1-7-pretraining-scaling | [ai-basics/1.7-pretraining-scaling](ai-basics/1.7-pretraining-scaling) |
| 1.8 | 推理与加速:采样、KV 缓存、量化、投机解码 | https://edgeever.jklands.com/share/ai-1-8-inference | [ai-basics/1.8-inference](ai-basics/1.8-inference) |
| 1.9 | 对齐:SFT、RLHF、DPO | https://edgeever.jklands.com/share/ai-1-9-alignment | [ai-basics/1.9-alignment](ai-basics/1.9-alignment) |
| 1.10 | 推理模型与强化学习 | https://edgeever.jklands.com/share/ai-1-10-reasoning-rl | [ai-basics/1.10-reasoning-rl](ai-basics/1.10-reasoning-rl) |
| 1.11 | MoE 与长上下文 | https://edgeever.jklands.com/share/ai-1-11-moe-long-context | [ai-basics/1.11-moe-long-context](ai-basics/1.11-moe-long-context) |
| 1.12 | 应用层:RAG、工具调用、Agent、评测 | https://edgeever.jklands.com/share/ai-1-12-applications | [ai-basics/1.12-applications](ai-basics/1.12-applications) |
| 2.1 | 卷积与 ResNet:卷积为什么适合图像,残差为什么让网络能变深 | https://edgeever.jklands.com/share/ai-2-1-cnn-resnet | [ai-basics/2.1-cnn-resnet](ai-basics/2.1-cnn-resnet) |
| 2.2 | ViT:把图片当作 token 序列 | https://edgeever.jklands.com/share/ai-2-2-vit | [ai-basics/2.2-vit](ai-basics/2.2-vit) |
| 2.3 | CLIP:图文对齐 | https://edgeever.jklands.com/share/ai-2-3-clip | [ai-basics/2.3-clip](ai-basics/2.3-clip) |
| 2.4 | 视觉语言模型 | https://edgeever.jklands.com/share/ai-2-4-vlm | [ai-basics/2.4-vlm](ai-basics/2.4-vlm) |
| 3.1 | 自编码器与 VAE | https://edgeever.jklands.com/share/ai-3-1-vae | [ai-basics/3.1-vae](ai-basics/3.1-vae) |
| 3.2 | GAN 简史 | https://edgeever.jklands.com/share/ai-3-2-gan | [ai-basics/3.2-gan](ai-basics/3.2-gan) |

## 怎么运行

需要 Python 3.10 或更新的版本。

```bash
git clone https://github.com/akang943578/learn-ai.git
cd learn-ai
pip install -r requirements.txt
cd ai-basics/1.6-gpt-from-scratch
bash get_data.sh
PYTHONPATH=. python demos/sec1_data.py     # 只用 CPU,几秒钟
```

1.6 的正式训练需要 GPU,在 CPU 上怎么冒烟验证见 [ai-basics/1.6-gpt-from-scratch/README.md](ai-basics/1.6-gpt-from-scratch/README.md)。

每个目录的 README.md 写了文件和文章小节的对应关系、运行方法和预期输出。所有命令都在那篇自己的目录下运行。数据集和模型权重不放在仓库里,由下载脚本获取或运行时生成。

## 在 Colab 上运行

需要 GPU 的篇目带一个 `run_colab.ipynb`。打开链接的写法是 `https://colab.research.google.com/github/akang943578/learn-ai/blob/main/ai-basics/<目录>/run_colab.ipynb`,把 `<目录>` 换成那篇的目录名。

例如 1.6:[在 Colab 中打开](https://colab.research.google.com/github/akang943578/learn-ai/blob/main/ai-basics/1.6-gpt-from-scratch/run_colab.ipynb)。打开后先在「代码执行程序 → 更改运行时类型」里选 T4 GPU,再从上到下运行。

## 长期目标:视频生成

这个仓库最早是学习视频生成的计划:从张量、线性代数等基础重新打牢,最终能读懂主流视频生成模型的技术报告,并自己实现一个小型视频扩散模型。「AI 基础」系列是这条路上的第一段。
