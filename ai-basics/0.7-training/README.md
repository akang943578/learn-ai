# 0.7 训练一个神经网络:在 MNIST 上认手写数字

文章:https://edgeever.jklands.com/share/ai-0-7-training

用一个 784 → 128 → 10 的两层小网络在 MNIST 上训练,测试集准确率约 98%。文章还比较了优化器和学习率,做了过拟合实验,并看了模型错在哪。全部代码都在一台没有 GPU 的云服务器(2 核 ARM CPU,约 11 GB 内存)上用 CPU 运行,PyTorch 2.13,torchvision 0.28。

## 文件

| 文件 | 内容 | 对应文章 | 需要什么 |
| --- | --- | --- | --- |
| `lib.py` | 共用函数:`get_data`(读 MNIST、切 55000/5000、标准化)、`make_model`、`evaluate`、`train` | 第二节的模型、第五节的训练循环 | `./data/MNIST` |
| `get_data.sh` | 用 torchvision 下载 MNIST 到 `./data` | 第一节 | 联网 |
| `demos/sec1_4_data_one_step.py` | 数据形状、像素均值和标准差、各类数量;模型和参数个数;未训练时的损失和准确率;手动走一步(logits、softmax、损失、梯度范数、更新);同一批连走 20 步 | 第一、二、四节 | `./data/MNIST` |
| `demos/sec2_scores.py` | 测试集第 0 张图:评委 7 的加权求和、训练前后的 10 个得分、损失对得分的梯度、走一步 SGD 后得分的变化 | 第二节「这 10 个打分是谁打的」 | `./data/MNIST`、`baseline.pt` |
| `demos/sec5_7_baseline_opt_lr.py` | 基线训练 10 轮和测试集;SGD / 动量 / Adam 各 5 轮;五个学习率各 5 轮 | 第五、六、七节 | `./data/MNIST` |
| `demos/sec6_momentum_toy.py` | 狭长山谷 f = 0.5 × (x² + 100 y²) 上 SGD 和动量各走 60 步 | 第六节「动量」 | 无 |
| `demos/sec8_overfit.py` | 1000 张训练图的过拟合实验、Dropout 和权重衰减、全部 55000 张的对照、Dropout 在 train()/eval() 下的输出 | 第八节 | `./data/MNIST` |
| `demos/sec9_errors.py` | 测试集准确率、错误数、各数字准确率、最常混淆的几对、答错时的把握 | 第九节 | `./data/MNIST`、`baseline.pt` |
| `demos/sec11_full_code.py` | 精简版完整代码,不依赖 `lib.py` | 第十一节 | 联网或先 `bash get_data.sh` |

文章里的片段和文件的对应:

- 第二节的 `nn.Sequential(...)` 模型定义就是 `lib.py` 的 `make_model(128)`。
- 第三节的 `F.cross_entropy(logits, labels)`、第四节的六行单步代码,在 `demos/sec1_4_data_one_step.py` 的「== 3 单步」部分。
- 第五节的 `train` 和 `evaluate` 是 `lib.py` 里同名函数的讲解版。`lib.py` 的版本多了固定种子的打乱、记录每步损失,以及每轮用训练集前 5000 张算「训练损失」(文章表下的说明就是指这个)。

`lib.py` 和 demos 来自写文章时实际运行的原始脚本,每个文件头写了来源和改动。改动只有三处:数据目录换成 `./data` 并允许下载;`sec2_scores.py` 保存画图数据的路径换成当前目录;`sec6_momentum_toy.py` 动量那组的学习率按文章改成 0.004(见「和文章对照」)。

## 运行

在本目录(`ai-basics/0.7-training/`)下:

```bash
pip install -r ../../requirements.txt
pip install torchvision        # 本篇额外需要,用来下载和读取 MNIST(写文章时是 0.28)
bash get_data.sh
PYTHONPATH=. python demos/sec1_4_data_one_step.py
PYTHONPATH=. python demos/sec5_7_baseline_opt_lr.py   # 约 2.5 分钟,生成 baseline.pt
PYTHONPATH=. python demos/sec2_scores.py              # 需要 baseline.pt
PYTHONPATH=. python demos/sec9_errors.py              # 需要 baseline.pt
PYTHONPATH=. python demos/sec8_overfit.py
python demos/sec6_momentum_toy.py
python demos/sec11_full_code.py
```

`sec2_scores.py` 和 `sec9_errors.py` 读 `sec5_7_baseline_opt_lr.py` 存下的 `baseline.pt`,要先跑后者。

### 生成的文件

| 文件 | 由谁生成 | 内容 |
| --- | --- | --- |
| `data/MNIST/` | `get_data.sh` | MNIST 数据,约 64 MB |
| `baseline.pt` | `sec5_7_baseline_opt_lr.py` | 基线模型权重 |
| `r2.json` | `sec5_7_baseline_opt_lr.py` | 基线、优化器、学习率实验的每轮记录(画图用) |
| `r3.json` | `sec8_overfit.py` | 过拟合实验的每轮记录 |
| `toy.json` | `sec6_momentum_toy.py` | 山谷实验的轨迹和损失 |
| `cm.npy`、`wrong.pt` | `sec9_errors.py` | 混淆矩阵、答错的样本 |
| `s.json`、`x.npy` | `sec2_scores.py` | 打分图的数据、测试集第 0 张图 |

这些文件都不提交到仓库。

### 耗时

整理时在云服务器 CPU 上实测(同时有别的任务在跑):

| 文件 | 用时 |
| --- | --- |
| `sec1_4_data_one_step.py`、`sec2_scores.py`、`sec9_errors.py`、`sec6_momentum_toy.py` | 各几秒到几十秒 |
| `sec11_full_code.py` | 约 1 分钟 |
| `sec5_7_baseline_opt_lr.py` | 约 2.5 分钟(基线 10 轮那段打印「用时 20.6 秒」) |
| `sec8_overfit.py` | 约 4 分钟 |

都没有超过 5 分钟,所以验证时没有缩小步数,跑的都是原配置。

### 预期输出的关键行

`sec1_4_data_one_step.py`:

```text
原始像素范围 0.0 1.0 训练集均值 std 0.1307 0.3082
标准化后 训练均值 -0.0 std 1.0 范围 -0.424 2.821
参数 101770 = 784*128+128 +128*10+10 = 101770
未训练时 验证损失 2.3158 准确率 0.1074 ln10 2.3026
损失 2.2883 手算 -mean(log p[真]) = 2.2883
```

`sec5_7_baseline_opt_lr.py`:

```text
epoch 10  train_loss 0.0130  val_loss 0.0798  val_acc 0.9772
测试集 损失 0.0701 准确率 0.9804
SGD+momentum 0.9 lr=0.01 每轮验证准确率 [0.9568, 0.968, 0.9694, 0.9712, 0.9738] 最终训练损失 0.0368
lr 3.0 每轮验证损失 [2.374, 2.327, 2.344, 2.334, 2.326] 验证准确率 [0.1016, 0.098, 0.1022, 0.0982, 0.0982]
```

`sec2_scores.py`:

```text
数字7对应的那一行权重 前3个 [-0.024, -0.028, -0.033] 前3项乘积 [-0.001, -0.026, -0.0] 128 项之和 0.3092 偏置 0.0517 得分 = 0.361 模型输出 0.361
autograd 梯度 [0.105, 0.105, 0.066, 0.127, 0.067, 0.097, 0.095, -0.858, 0.085, 0.112]
一步后 正确类得分 10.644 之前 0.361 | 其他类得分变化 [-0.869, -2.402, -1.276, -0.734, -1.404, -2.235, -1.542, 10.283, -0.887, -0.472]
```

`sec6_momentum_toy.py`:

```text
SGD lr=0.019 第10步损失 11.5297 第30步 2.62049 第60步 0.800679 首次<0.01 None 终点 [-1.265, 0.002]
SGD+动量 lr=0.004 β=0.9 第10步损失 18.995 第30步 1.23683 第60步 0.026095 首次<0.01 59 终点 [-0.062, -0.022]
```

`sec8_overfit.py`:

```text
plain 参数 669706 | 最终 训练损失 0.0002 验证损失 0.5144 训练准确率 1.0 验证准确率 0.9 | 验证损失最低在第 5 轮 = 0.3644 当时验证准确率 0.8894
full 5 轮 训练损失 [0.0947, 0.0542, 0.0448, 0.0483, 0.0211] 验证损失 [0.1139, 0.0868, 0.0826, 0.1003, 0.0872] 验证准确率 [0.963, 0.9744, 0.976, 0.9702, 0.9766]
eval  模式 同一输入 三次输出的第0个 logit [0.2132, 0.2132, 0.2132]
```

`sec9_errors.py`:

```text
测试准确率 0.980400025844574 错误数 196
最常混淆的 (次数,真实,预测) [(10, 5, 3), (9, 2, 7), (8, 9, 7), (8, 9, 4), (6, 8, 0), (6, 7, 8)]
错误样本里 模型对自己答案的平均把握 0.756 正确样本平均把握 0.99
```

`sec11_full_code.py`:

```text
10 (0.07829556614160538, 0.9775999784469604)
测试集: (0.06732857972383499, 0.9812999963760376)
```

## 和文章对照

整理时在同一台云服务器上把每个文件都重新跑了一遍(PyTorch 2.13,CPU):

| 文件 | 结果 |
| --- | --- |
| `sec1_4_data_one_step.py` | 和写文章时的输出逐字节一致,第一、二、四节的数都对得上 |
| `sec2_scores.py` | 逐字节一致,第二节的打分、梯度表、0.361 → 10.644 都对得上 |
| `sec5_7_baseline_opt_lr.py` | 除用时那一行外逐字节一致;第五节基线表、测试集 0.0701 / 98.04%、第六节优化器表、第七节学习率表都对得上 |
| `sec6_momentum_toy.py` | 第六节山谷表的 11.53、2.62、0.80 和 18.99、1.24、0.026 都对得上 |
| `sec8_overfit.py` | 第八节过拟合表、四种办法的表、55000 张的对照表都对得上;第 60 轮验证准确率 0.9 即文章的 90.0% |
| `sec9_errors.py` | 第九节测试准确率 98.04%、错 196 张、各数字准确率、混淆的几对、平均把握 0.756 都对得上 |
| `sec11_full_code.py` | 和第十一节末尾写的一致:10 轮后验证准确率 97.76%,测试集损失 0.0673、准确率 98.13% |

逐条说明:

- 用时和机器忙不忙有关。文章第五节写基线 10 轮用了 33.9 秒和 46.5 秒;整理时重跑是 20.6 秒。
- `sec6_momentum_toy.py` 的原始脚本 e5.py 里,动量那组还是学习率 0.019。文章表格、图、正文写的都是 0.004,当时保存的数据里也是 0.004 那组的结果,说明作者改过参数再跑,改后的脚本没有留下来。仓库文件把这一组改成 0.004,重跑的数和文章一致。脚本还会多打印 Adam 和「SGD lr=0.021 发散」两行,文章没有用。
- 文章第十一节说精简版的数字和前面实验不完全一样(验证 97.76% 对 97.72%),理由写的是「初始化和数据顺序不同」。对照代码,两边都在建模型前 `torch.manual_seed(0)`、模型结构相同,初始化其实一样;差别在每轮打乱:`lib.py` 用一个单独的、种子固定为 0 的生成器,精简版用全局随机数(它在建模型之后继续消耗)。这是原文本来的差别,不是整理造成的。
- 第四节的「更新」图和「同一批反复走」图里的数(0.00456、更新后损失 1.9821、20 步从 1.982 降到 0.176)在 `sec1_4_data_one_step.py` 的输出最后几行。
- 文章里的图是用 matplotlib 画的,画图脚本没有收进仓库(文章代码块和讲解都没有用到它们)。demos 存下的 json、npy 就是画图的数据。
