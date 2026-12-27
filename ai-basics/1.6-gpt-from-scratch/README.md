# 1.6 从零写一个 GPT:在莎士比亚剧本上训练字符级 GPT 并生成

文章:https://edgeever.jklands.com/share/ai-1-6-gpt-from-scratch

用 tinyshakespeare(约 111 万个字符)训练一个 1077 万参数的字符级 GPT,再用温度和 top-k 生成文字。正式训练在 Google Colab 免费版的 NVIDIA T4 上跑,5000 步约 17 分钟。文中的小实验在一台没有 GPU 的云服务器(2 核 ARM CPU,约 11 GB 内存)上跑。

在 Colab 里一键运行:[run_colab.ipynb](https://colab.research.google.com/github/akang943578/learn-ai/blob/main/ai-basics/1.6-gpt-from-scratch/run_colab.ipynb)

## 文件

| 文件 | 内容 | 对应文章 |
| --- | --- | --- |
| `data_clean.py` | 读 `input.txt`、建字符表、encode/decode、切训练集和验证集、`get_batch` | 第一节 |
| `gpt_clean.py` | 模型:`CausalSelfAttention`、`Block`、`GPT`(含 `generate`) | 第二节 |
| `train.py` | 训练循环:AdamW、预热加余弦学习率、梯度裁剪、混合精度、`estimate()`、早停存 `best.pt` | 第三、四节 |
| `exp.py` | 训练后的实验:800 字符生成、四个温度、三个 k、下一个字符的概率、整个验证集的损失、生成速度 | 第五节,5.5 |
| `get_data.sh` | 下载 `input.txt` | 1.1 |
| `run_colab.ipynb` | Colab 笔记本:克隆仓库、下载数据、训练、跑 exp.py | 6.2「用 Colab 免费 T4 训练」 |
| `demos/` | 文章里其他演示代码,见下表 | |

顶层四个 .py 文件和写文章时在 Colab 上运行的版本逐字节一致,所以没有加文件头注释。

### demos

| 文件 | 对应文章 | 需要什么 | 云服务器 CPU 上实测 |
| --- | --- | --- | --- |
| `sec1_data.py` | 1.2~1.5 字符表、encode、切分、get_batch | `input.txt` | 输出和文章一致 |
| `sec2_model_checks.py` | 2.1 形状、2.5 参数账、2.6 初始化对比、2.7 dropout、2.8 generate 流程 | `input.txt` | 见下文「和文章对照」 |
| `sec2_2_transpose.py` | 2.2 分头后为什么要 `transpose(1, 2)` | 无 | 输出和文章一致 |
| `sec2_6_init_argmax.py` | 2.6 默认初始化下第一名是不是输入字符本身 | `input.txt` | 输出和文章一致 |
| `sec3_1_three_steps.py` | 3.1 小模型跑 3 步 | `input.txt` | 输出和文章一致 |
| `sec3_small_checks.py` | 3.2 AdamW 一步、3.4 梯度裁剪、3.5 float16 下溢 | 无 | 和文章里的数一致 |
| `sec3_2_weight_decay.py` | 3.2 AdamW 和 Adam + L2 的对比表 | 无 | 和文章的表一致 |
| `sec3_5_scaler.py` | 3.5 GradScaler 遇到 inf 梯度 | 无 | 和文章一致(w 不变,倍数 65536 → 32768) |
| `sec6_2_cpu_step.py` | 6.2 CPU 上正式模型一步要多久 | `input.txt` | 见下文 |
| `sec5_generate.py` | 5.2~5.4 生成、温度、top-k | 训练好的检查点 | 需要 GPU 训练的检查点,本机没跑 |
| `bench_fp.py` | 3.5 float32 和混合精度的耗时对比 | NVIDIA 显卡 | 写死 cuda,本机没跑 |

demos 里的脚本都要从本目录运行,并把本目录加进 `PYTHONPATH`,因为它们 `import data_clean` 和 `gpt_clean`。

## 运行

```bash
pip install -r ../../requirements.txt
bash get_data.sh
python train.py 5000 out          # 有 NVIDIA 显卡时自动用 cuda 和混合精度
python exp.py out/best.pt exp     # 只能在 GPU 上跑,结果写 exp.json
PYTHONPATH=. python demos/sec1_data.py
```

正式训练需要 NVIDIA 显卡。`train.py` 写死了 B=64、T=256,在只有 CPU、内存 11 GB 左右的机器上会把内存占满(文章 6.2 小节记过:8 分钟连第 1 步都没跑完),不要在 CPU 上直接运行 `python train.py`。

只想在 CPU 上确认代码能跑通,用下面的冒烟方式。它在内存里把批大小换成 B=4、T=32,评估换成每 2 步算 2 批,再跑 3 步,`train.py` 文件本身不改。写文章时也是这样验证的。

```bash
PYTHONPATH=. python - <<'EOF'
import sys
src = open("train.py").read()
for a, b in [("B, T = 64, 256", "B, T = 4, 32"), ("eval_every, eval_iters = 250, 50", "eval_every, eval_iters = 2, 2")]:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
sys.argv = ["train.py", "3", "out_smoke"]
exec(compile(src, "train.py", "exec"), {"__name__": "__main__"})
EOF
rm -rf out_smoke
```

整理时在云服务器 CPU 上的输出(约 90 秒):

```text
设备 cpu 参数 10770816
步     0  训练损失 4.2262  验证损失 4.2642  用时 1.4s
步     2  训练损失 4.0148  验证损失 4.0491  用时 86.9s
步     3  训练损失 3.8548  验证损失 3.8813  用时 89.8s
已保存 out_smoke
```

### 生成的文件

| 文件 | 由谁生成 | 内容 |
| --- | --- | --- |
| `input.txt` | `get_data.sh` | 训练数据,1,115,394 字节 |
| `out/best.pt` | `train.py` | 验证损失最低时的权重(早停),约 45 MB |
| `out/model.pt` | `train.py` | 最后一步的权重 |
| `out/train_log.json` | `train.py` | 每 250 步的训练、验证损失,以及几个步数时的采样文字 |
| `exp.json` | `exp.py` | 生成文字、概率分布、整个验证集的损失、生成速度 |

这些文件都不提交到仓库。

### 预期输出的关键行

`train.py` 第一行是 `设备 cuda 参数 10770816`。文章里 T4 上 5000 步的日志开头和结尾:

```text
步     0  训练损失 4.2448  验证损失 4.2383  用时 5.5s
步   250  训练损失 2.0279  验证损失 2.1121  用时 56.7s
步  5000  训练损失 0.6200  验证损失 1.7116  用时 997.0s
```

GPU 型号、PyTorch 版本不同时,损失可能在小数点后两三位有出入,用时也会不同。

## 和文章对照

- 文章第五节的生成文字来自第一次训练的 `model.pt`(5000 步,当时 train.py 还没有存 `best.pt`)。`run_colab.ipynb` 按现在的 train.py 运行 `exp.py out/best.pt`,用的是 5000 步里验证损失最低的那一份,所以打印出来的文字会和 5.2 那段 800 个字符不同。想对照 5.2,把最后一步换成 `python exp.py out/model.pt exp`。
- 5.2「早停的模型写出来是什么样」那段来自 2500 步那次训练的 `best.pt`(`python train.py 2500 out2` 之后 `python exp.py out2/best.pt exp2`)。
- `sec2_model_checks.py` 的输出逐行包含文章 2.1、2.5、2.6、2.7、2.8 里的全部输出行。它还会多打印几行文章没有放出来的数(mask 左上角、注意力权重、嵌入在 dropout 前后的值),这些数文章里画成了图。
- `sec6_2_cpu_step.py` 打印的参数个数和 6 个损失值和文章一致。每步用时和机器忙不忙有关:文章是 B=8 每步 11~16 秒、生成 100 个字符 28.18 秒,整理时在同一台云服务器上重跑是 9~10 秒和 21.51 秒。
