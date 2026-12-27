# 1.7 预训练与规模定律:数据、参数量、算力的关系

文章:https://edgeever.jklands.com/share/ai-1-7-pretraining-scaling

用 1.6 的同一套模型和数据代码,换 7 种大小训练 19 次,画出损失随参数量和算力下降的曲线;再数清楚训练一个模型要做多少次浮点运算(FLOPs),用 `C ≈ 6ND` 估大模型的训练时间和费用。规模曲线的 19 次训练在 Google Colab 免费版的 NVIDIA T4 上跑;数 FLOPs、拟合在一台没有 GPU 的云服务器(2 核 ARM CPU,约 11 GB 内存)上跑。

在 Colab 里一键运行:[run_colab.ipynb](https://colab.research.google.com/github/akang943578/learn-ai/blob/main/ai-basics/1.7-pretraining-scaling/run_colab.ipynb)

## 文件

| 文件 | 内容 | 对应文章 | 需要什么 |
| --- | --- | --- | --- |
| `ndc.py` | 用 1.6 的数字算 D、C = 6ND、每步计算量、训练集看了几遍 | 1.4 | 无 |
| `flops_small.py` | 用 FlopCounterMode 数一次 2×3 @ 3×2 矩阵乘法和一层线性层的前向、反向 | 2.2、2.3 | 无 |
| `flops_count.py` | 建出 1.6 的模型,数一段 1 × 256 输入的前向、反向 FLOPs,和 6N 比 | 2.4 | 1.6 的 `gpt_clean.py` |
| `calc_numbers.py` | 读 `flops_count.json`,算逐项对账、MFU、大模型的 6ND、A100 小时和费用 | 2.4、第四节 | 先跑 `flops_count.py` |
| `scale.py` | 7 种大小、19 次训练的规模曲线实验,结果追加进 `scale_results.json` | 3.2~3.4 | 1.6 的 `gpt_clean.py`、`data_clean.py`,`input.txt`,NVIDIA 显卡 |
| `fit_article.py` | 读 `results/scale_results.json`,拟合实验 1 和实验 2 的斜率 | 3.3、3.4 的代码块 | `results/scale_results.json` |
| `fit.py` | 同一份结果的完整拟合:局部斜率、拟合线预测值、下包络线、Chinchilla 粗算 | 3.3~3.5 的表 | `results/scale_results.json` |
| `results/scale_results.json` | 写文章时 Colab 上 `scale.py` 跑出的 19 条结果,文章第三节所有数字和图的数据来源 | 第三节 | |
| `run_colab.ipynb` | Colab 笔记本:克隆仓库、下载数据、跑 `scale.py`、用新结果跑 `fit_article.py` | 第三节 | T4 GPU |

文章 3.2 小节摘出的 `SIZES`/`RUNS` 定义和数参数、算 C 的几行都在 `scale.py` 里,没有单独做成文件。`scale.py` 和写文章时在 Colab 上运行的版本逐字节一致,所以没有加文件头注释。

`.gitignore` 挡住了 `*.json`,`results/scale_results.json` 是用 `git add -f` 特意提交的:它只有约 10 KB,是文章第三节的原始数据,没有 GPU 也能用它重跑拟合。

`scale.py` 和 `flops_count.py` 要 import 1.6 的代码,所以运行时用 `PYTHONPATH=../1.6-gpt-from-scratch` 把 1.6 的目录加进去。`data_clean.py` 读的是当前目录下的 `input.txt`,用 1.6 的 `get_data.sh` 下载到本目录。

## 运行

在本目录(`ai-basics/1.7-pretraining-scaling`)下:

```bash
pip install -r ../../requirements.txt
python ndc.py
python flops_small.py
PYTHONPATH=../1.6-gpt-from-scratch python flops_count.py    # CPU 约 10 秒,写 flops_count.json
python calc_numbers.py                                     # 读 flops_count.json,写 calc_numbers.json
python fit_article.py
python fit.py
```

规模曲线实验需要 NVIDIA 显卡,写文章时在 T4 上 19 次训练合计约 42 分钟:

```bash
bash ../1.6-gpt-from-scratch/get_data.sh
PYTHONPATH=../1.6-gpt-from-scratch python scale.py
```

`scale.py` 没有命令行参数。它在 CPU 上也能跑,但 B=64、T=256 会占满 11 GB 左右的内存,而且每步慢几百倍,不要在 CPU 上直接运行。只想在 CPU 上确认能跑通,用下面的冒烟方式:在内存里把批大小换成 B=4、T=32,只跑 d32、d64 各 3 步,结果写到 `smoke_results.json`,`scale.py` 文件本身不改。

```bash
bash ../1.6-gpt-from-scratch/get_data.sh
PYTHONPATH=../1.6-gpt-from-scratch python - <<'EOF'
import sys
src = open("scale.py").read()
for a, b in [("B, T = 64, 256", "B, T = 4, 32"),
             ('OUT = "scale_results.json"', 'OUT = "smoke_results.json"')]:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
i = src.index("RUNS = ["); j = src.index('OUT = "smoke')
src = src[:i] + 'RUNS = [("N", "d32", 3), ("C", "d64", 3)]\n' + src[j:]
sys.argv = ["scale.py"]
exec(compile(src, "scale.py", "exec"), {"__name__": "__main__"})
EOF
rm -f smoke_results.json
```

整理时在云服务器 CPU 上的输出(约 7 秒):

```text
设备 cpu 
N d32 参数 15872 步 3 验证(全) 4.1778 训练(20批) 4.1794 每步 0.0119s 用时 0.0s
累计 2s
C d64 参数 106304 步 3 验证(全) 4.1732 训练(20批) 4.1682 每步 0.0203s 用时 0.1s
累计 4s
全部完成
```

冒烟时 T=32,位置表变小,所以参数个数和文章(d32 是 23,040)不同。

### 生成的文件

| 文件 | 由谁生成 | 内容 |
| --- | --- | --- |
| `input.txt` | `get_data.sh` | 训练数据,1,115,394 字节 |
| `flops_count.json` | `flops_count.py` | 前向、反向 FLOPs 和按算子的分解 |
| `calc_numbers.json` | `calc_numbers.py` | 对账、MFU、大模型估算的全部数 |
| `scale_results.json` | `scale.py` | 每次训练一条结果(参数、步数、C、验证损失、用时等) |

这些文件都不提交到仓库(`results/scale_results.json` 除外,见上)。

### 预期输出的关键行

`flops_count.py`:

```text
参数 N = 10,770,816
一段 1×256 = 256 个字符
前向 FLOPs: 6,052,577,280  按算子: {'addmm': 5435817984, 'bmm': 603979776, 'mm': 12779520}
反向 FLOPs: 12,105,154,560  按算子: {'mm': 10897195008, 'bmm': 1207959552}
反向 ÷ 前向: 2.0
每个字符 前向: 23,642,880  反向: 47,285,760  合计: 70,928,640
6N = 64,624,896  实测 ÷ 6N = 1.0975
```

`fit_article.py`:

```text
d64~d192:log L = 0.9182 + (-0.1125) × log N
N 翻倍,损失乘 2^(-0.1125) = 0.9250
7 个点一起拟合的斜率 -0.0850
下包络线上 C > 3.5e13 的点: ['d96×1000', 'd96×2000', 'd96×4000', 'd128×2000', 'd192×2000', 'd256×2000', 'd384×2000']
拟合斜率 -0.1030
```

`scale.py` 在 T4 上最后几行(文章 3.2 小节):

```text
C d384 参数 10770816 步 1000 验证(全) 1.5568 训练(20批) 1.3301 每步 0.202s 用时 203.4s
累计 1784s
全部完成
```

## 和文章对照

整理时在云服务器 CPU 上把每个文件都跑了一遍,退出码都是 0。

- `ndc.py`、`flops_small.py`、`flops_count.py`、`fit_article.py`:输出和文章里紧跟在代码后面的输出块逐字一致。
- `calc_numbers.py`、`fit.py`:输出和写文章时的原始输出逐字一致;文章里的对账表、MFU 表、大模型表、局部斜率表都取自这些输出。
- `flops_count.py`:写文章时的原始脚本用 `sys.path.insert` 指向写作机器上 1.6 代码的目录,并把 json 写到那台机器的绝对路径。仓库版删掉了这一行,改成用 `PYTHONPATH` 指向 `../1.6-gpt-from-scratch`,json 写到当前目录;文章里的代码块也已同步改成这一版。输出不变。
- `calc_numbers.py`、`fit.py`、`fit_article.py`:只改了读写 json 的路径,计算和打印没改。
- `scale.py`:只在 CPU 上做了上面的缩小版冒烟,没有在 GPU 上重跑 19 次训练。文章第三节的数字都来自 `results/scale_results.json`。在 Colab 上重跑,GPU 型号、PyTorch 版本不同时损失可能在小数点后两三位有出入,每步用时也会不同。
- 文章 3.2 小节记过:写文章时 d384 训练 2000 步那次有约 13 分钟和另一个进程同时占用 T4,`results/scale_results.json` 里它的每步 0.4059 秒作废,正常约 0.202 秒;损失不受影响。
