# 1.4 注意力:Q、K、V、缩放、因果掩码、多头,以及真实 GPT-2 的注意力

文章:https://edgeever.jklands.com/share/ai-1-4-attention

文章先用手工设定的小例子讲清 Q、K、V 和 `softmax(Q Kᵀ / √d) V`,再用随机数验证为什么要除以 √d,最后把 GPT-2 小号的真实权重拿出来看注意力权重、验证因果掩码、数参数。所有代码都在一台没有 GPU 的云服务器(2 核 ARM CPU,约 11 GB 内存)上跑过,不需要 GPU。

## 文件

| 文件 | 对应文章 | 内容 | 需要什么 |
| --- | --- | --- | --- |
| `attn_article.py` | 第五节「完整代码:约 30 行」 | `attention` 函数和 `MultiHead` 类。和文章代码块逐字一致,只加了文件头注释 | 无 |
| `demos/sec2_qkv_hand.py` | 第二节「一个手算的例子」「做法一」「做法二」「为什么 K 和 V 要分成两个」 | cat、mat、it 五个特征:直接比较的对称得分表、乘 W_Q/W_K/W_V 之后的得分、权重和新向量 | 无 |
| `demos/sec3_toy_steps.py` | 第三节「公式,以及一个手算的小例子」 | 3 个 2 维向量走一遍四步:点积、除以 √2、softmax、加权平均 | 无 |
| `demos/sec4_scale.py` | 第四节「点积为什么会很大」「点积太大,softmax 会怎样」「梯度的实验」 | d = 4~1024 时点积的标准差、最大权重、梯度,缩放和不缩放对比 | 无 |
| `demos/sec7_heads_toy.py` | 第七节「为什么一个头不够」 | 单头和两个头的手工例子 | 无 |
| `demos/sec8_gpt2_attn.py` | 第八节「GPT-2 真实的注意力长什么样」 | 取出 GPT-2 读整句话时 144 个头的注意力权重,写 `attn.npy`、`toks.json` | GPT-2 权重(自动从 Hugging Face 下载) |
| `demos/sec5_checks.py` | 第五节对照官方实现、第六节「注意力本身不知道词的位置」、第二节「做法三」、第十节每层注意力参数 | 和 `F.scaled_dot_product_attention` 对比、打乱顺序、自己算第 4 层第 3 头、数参数 | GPT-2 权重,`attn.npy`、`toks.json` |
| `demos/sec7_9_gpt2_checks.py` | 第七节「代码里是怎么写的」、第六节实验 A、第八节的统计、第九节计时表 | GPT-2 第 4 层权重装进 `MultiHead`、改最后一个 token、注意力统计、单头计时 | GPT-2 权重,`attn.npy`、`toks.json` |

`demos/` 下的文件都来自写文章时的原始脚本(`toy.py`、`qkv5.py`、`scale.py`、`heads_toy.py`、`gpt2attn.py`、`verify.py`、`extra.py`)。前四个原样。后三个只改了加载路径:原来从本机目录读 GPT-2,现在从 Hugging Face 加载 `gpt2`,计算和打印没改。每个文件头写了来源和改动。

文章第七节「代码里是怎么写的」里的 `self.qkv = ...`、`.view(...).transpose(1, 2)` 等是 `attn_article.py` 里 `MultiHead` 的摘录,没有单独做成文件。

## 运行

在本目录(`ai-basics/1.4-attention/`)下运行:

```bash
pip install -r ../../requirements.txt
pip install transformers tiktoken safetensors huggingface_hub   # 只有 GPT-2 的三个脚本需要

python demos/sec2_qkv_hand.py
python demos/sec3_toy_steps.py
python demos/sec4_scale.py
python demos/sec7_heads_toy.py

python demos/sec8_gpt2_attn.py                  # 先跑它,生成 attn.npy 和 toks.json
PYTHONPATH=. python demos/sec5_checks.py
PYTHONPATH=. python demos/sec7_9_gpt2_checks.py
```

`sec5_checks.py` 和 `sec7_9_gpt2_checks.py` 要 `import attn_article`,所以要把本目录加进 `PYTHONPATH`。第一次运行 GPT-2 的脚本会下载约 550 MB 的权重,之后用缓存。整理时在云服务器 CPU 上,每个小 demo 几秒,GPT-2 的脚本每个不到 1 分钟。

整理时用的版本:torch 2.13.0、transformers 5.14.1、tiktoken 0.14.0。

### 生成的文件

| 文件 | 由谁生成 | 内容 |
| --- | --- | --- |
| `qkv5.json` | `sec2_qkv_hand.py` | 画图用的中间结果 |
| `scale.json` | `sec4_scale.py` | 画图用的中间结果 |
| `heads_toy.json` | `sec7_heads_toy.py` | 画图用的中间结果 |
| `attn.npy`、`toks.json` | `sec8_gpt2_attn.py` | 144 个头的注意力权重 (12, 12, 11, 11) 和 11 个 token |
| `bench.json` | `sec7_9_gpt2_checks.py` | 计时结果 |

这些文件都不提交到仓库。

### 预期输出的关键行

整理时在云服务器上的实际输出(摘录):

```text
# sec3_toy_steps.py
weights
 tensor([[0.4235, 0.3677, 0.2088],
手算第0行: 0.42351487278938293 0.3676632046699524 0.20882192254066467 -> [0.7176454067230225, 0.4294198751449585]

# sec2_qkv_hand.py
   it 行 softmax: [0.212, 0.212, 0.576] (顺序 cat,mat,it)
   对称: False | it->cat 3.0 cat->it 0.0
   除 √2 后 it 行: [0.734, 0.178, 0.088]
   it 的新向量 = [1.0, 0.734]   含义:(单数, 是猫)

# sec4_scale.py
{'d': 1024, 'var': 1013.887, 'std': 31.842, 'maxp': 0.966, 'maxp_s': 0.322, 'ent': 0.081, 'ent_s': 1.924, 'std_s': 0.995}
d 1024 对得分的梯度均值 不缩放 0.00068 缩放后 0.01583

# sec7_heads_toy.py
拼起来(是猫,在坐)= [0.674, 0.735]

# sec8_gpt2_attn.py
it->cat 最大的头 (权重,层,头): [(0.837, 4, 3), (0.407, 6, 0), (0.314, 5, 10), (0.274, 9, 0), (0.238, 1, 6), (0.236, 0, 6)]

# sec5_checks.py
   it->cat 0.837 it->it 0.018 it->The 0.056
4) 每层注意力参数 2362368

# sec7_9_gpt2_checks.py
1) 整层输出(12 个头+输出投影)与 GPT-2 对比 最大差 1.2874603271484375e-05 输出形状 (1, 11, 768) 权重形状 (1, 12, 11, 11)
2) 只改最后一个 token:前 10 个位置 logits 最大差 0.0 | 最后一个位置的差 54.27520751953125
3a) 144 个头里 it->cat 权重>0.5 的头有 1 个;>0.3 的有 3 个
3d) 144 个头里,在 query 1..10 上平均给第 0 个 token 超过 0.5 的头有 102 个
```

## 和文章对照

逐项对照的结果:

- `sec3_toy_steps.py`:和第三节一致(词0 权重 0.42、0.37、0.21,新向量 (0.72, 0.43))。
- `sec2_qkv_hand.py`:和第二节一致(直接比较时 it 行 0.21、0.21、0.58,表对称;乘矩阵后 it 找 cat 3 分、找 mat 1 分,权重 0.73、0.18、0.09,新向量 (1.00, 0.73))。
- `sec4_scale.py`:和第四节两张表一致(标准差 1.99、4.01、8.03、15.99、31.84;缩放后 0.995~1.003;最大权重 0.49、0.86、0.97 对 0.30~0.32;梯度 0.0125/0.0162、0.0039/0.0162、0.0007/0.0158)。
- `sec7_heads_toy.py`:和第七节一致(单头 0.39、0.39;两个头 0.67、0.74)。
- `sec8_gpt2_attn.py`:生成的 `attn.npy` 和写文章时的那份逐个数相同(最大差 0.0)。it→cat 0.84 的头是第 4 层第 3 头,和第八节一致。
- `sec5_checks.py`:
  - 第 4 层第 3 头 it→cat 0.837、it→自己 0.018、it→The 0.056,和第二节「做法三」、第八节的 0.84、0.02、0.06 一致。每层注意力参数 2,362,368,c_attn 形状 (768, 2304),和第十节一致。
  - 和 `F.scaled_dot_product_attention` 的对比:脚本只测了带因果掩码、形状 (2, 5, 16) 的随机输入,整理时最大差是 0.0。文章第五节写的是「不带掩码 4.8e-7,带因果掩码 2.4e-7」,这两个数来自另一次运行,原始脚本里没有找到对应代码。两者都在浮点误差范围内,结论相同。
  - 打乱顺序输出 `True`,对应第六节「没有因果掩码时,换顺序每个词的新向量不变」。文章里画的是 A、B、C 三个手算向量的例子,脚本用的是 6 个随机向量,是同一个结论的另一组数。
- `sec7_9_gpt2_checks.py`:
  - 整层最大差 1.3e-5,和第七节一致。实验 A 前 10 个位置最大差 0.0、最后一个位置 54.3,和第六节一致。
  - it→cat 大于 0.5 的头 1 个、大于 0.3 的 3 个;第 4 层第 3 头 sat 0.96、on 0.89、the 0.57、was 0.48、tired 0.47;102 个头;各层平均第 0 层 0.27、第 9 层 0.83、第 10 层 0.86。都和第八节一致。
  - 计时和机器忙不忙有关。文章第九节是 0.0009、0.0023、0.0080、0.0477、0.1752 秒(倍数 2.5、3.5、5.9、3.7),整理时重跑是 0.0009、0.0023、0.0082、0.0515、0.2237 秒(倍数 2.6、3.5、6.3、4.3)。分数矩阵占用 0.3~67.1 MB 是算出来的,完全一致。

文章里还有一些数字,原始脚本已经找不到了,本目录没有对应代码:第一节的逐层读出(`floor` 排名、72 个 token 的交叉熵)、第二节「做法三」里的余弦和不对称得分、K 和 V 的余弦 0.098、LayerNorm 手算核对、第四节 softmax 梯度的几个点、第六节实验 B 和 A B C / C A B 掩码例子、第七节 12 个头读 `it` 的表和多头计时(0.0515 秒对 0.1415 秒)、第九节 1025 个 token 报错和每个单词的 token 数、第十节整个模型的参数分布。
