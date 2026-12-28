# 1.9 对齐:SFT、RLHF、DPO

文章:https://edgeever.jklands.com/share/ai-1-9-alignment

先看预训练的 GPT-2 为什么不会回答问题(它读完问句后最想写的是换行,不是答案);再用 32 条自编指令在 GPT-2 上做 SFT;用一个 5 个回答的小模拟看奖励模型怎么从「谁赢谁」学分数;最后在 SFT 模型上用 40 对自编偏好数据手写 DPO。SFT 写文章时在云服务器 CPU(2 核 ARM,约 11 GB 内存,没有 GPU)上跑过一次,DPO 和它的起点 SFT 在 Colab T4 上跑。

## 文件

| 文件 | 内容 | 对应文章 | 需要什么 |
| --- | --- | --- | --- |
| `base_gen.py` | 预训练的 gpt2 对两个提示词贪心生成 40 个 token | 1.1 | gpt2 权重 |
| `bare_gen.py` | 不加 Question/Answer 格式,只给一句问话,贪心生成 40 个 token | 1.1 | gpt2 权重 |
| `next_tok.py` | 两个提示词之后下一个 token 的前 5 名和 Paris 的排名 | 1.2 | gpt2 权重 |
| `make_data.py` | 生成 SFT 数据:4 类各 10 条,32 训练 8 测试 | 2.1 | 无 |
| `tok_france.py` | France 那条样本切成 token,打印每格的标签(提示词填 -100) | 2.1、2.3 | gpt2 分词器、`data/sft_data.json` |
| `sft.py` | SFT:`mask` 只算回答部分的损失并存 `sft_model/`,`nomask` 是对照组 | 2.4、2.5,4.4 的起点 | gpt2 权重、`data/sft_data.json`;有 GPU 自动用 |
| `calc.py` | Bradley-Terry 损失和 3 个 token 的 KL 手算表 | 3.3、3.4 | 无 |
| `sim.py` | 5 个回答、200 对偏好,用 Bradley-Terry 损失从全 0 学分数 | 3.3 | numpy、torch |
| `calc2.py` | 3 个回答的小模拟,手算第 1 步的梯度和新概率 | 3.4 | numpy |
| `sim_kl.py` | 3 个手设回答,奖励模型有漏洞,对比 β=0 和 β=0.5 的强化学习 | 3.4 | numpy |
| `make_pref.py` | 生成 DPO 偏好数据:48 对,40 训练 8 测试 | 3.1、4.4 | 无 |
| `dpo.py` | 手写 DPO 损失,在 `sft_model/` 上训练 60 步,评估并对比生成 | 4.4 | `sft_model/`、`data/pref_data.json`;有 GPU 自动用 |
| `run_colab.ipynb` | 在 Colab T4 上依次跑 base_gen.py、sft.py mask、dpo.py | 4.4 | Colab GPU |
| `data/sft_data.json` | make_data.py 的输出 | 2.1 | |
| `data/pref_data.json` | make_pref.py 的输出 | 4.4 | |

文章 2.3 的标签构造、2.4 的训练循环、4.4 的 `seq_logp`、`dpo_loss` 都是从 `sft.py`、`dpo.py` 里摘的。每个文件开头的注释写了来源和改动。

`sft.py` 和写文章时在 CPU 上跑的原始脚本相比,只多了自动选设备(`DEV`,张量和模型 `.to(DEV)`)、关进度条,删了 `HF_HUB_OFFLINE`,数据路径改成 `data/`。训练逻辑、种子、超参数、打印格式都没改。

`.gitignore` 挡住了 `*.json`,`data/` 里的两个 json 是用 `git add -f` 特意提交的,合计约 16 KB。GPT-2 的权重(约 500 MB)第一次运行时从 Hugging Face 自动下载。

## 运行

在本目录(`ai-basics/1.9-alignment`)下:

```bash
pip install -r ../../requirements.txt
python calc.py
python sim.py
python calc2.py
python sim_kl.py
python make_data.py    # 覆盖 data/sft_data.json,内容不变
python make_pref.py    # 覆盖 data/pref_data.json,内容不变
python base_gen.py     # 约 10 秒
python bare_gen.py     # 约 10 秒
python next_tok.py     # 约 10 秒
python tok_france.py   # 几秒
python sft.py mask     # CPU 约 9 分钟,T4 约 30 秒
python sft.py nomask   # 对照组,CPU 约 8 分钟,不存模型
python dpo.py          # 要先跑 sft.py mask;T4 约 30 秒
```

用 GPU 跑:打开 https://colab.research.google.com/github/akang943578/learn-ai/blob/main/ai-basics/1.9-alignment/run_colab.ipynb ,运行时类型选 T4 GPU,从上到下运行。

### 生成的文件

| 文件 | 由谁生成 | 内容 |
| --- | --- | --- |
| `sft_model/` | `sft.py mask` | SFT 后的模型权重和分词器,约 500 MB |
| `loss_mask.json`、`loss_nomask.json` | `sft.py` | 每步训练损失 |
| `gen_compare.json` | `sft.py mask` | 训练前后 8 条测试指令的生成 |
| `dpo_hist.json`、`dpo_gen.json` | `dpo.py` | 每 5 步的评估、DPO 前后的生成 |

这些文件都不提交。

### 预期输出的关键行

`sft.py mask`(云服务器 CPU):

```text
训练前 测试集回答损失 1.9411
step  0 loss 2.4668 29s
step 59 loss 0.0612 551s
训练后 测试集回答损失 0.2717
```

`sft.py mask`(Colab T4):

```text
训练前 测试集回答损失 1.9412
step  0 loss 2.4040 0s
step 59 loss 0.0308 6s
训练后 测试集回答损失 0.3174
```

`dpo.py`(Colab T4):

```text
训练前 测试集: 损失 0.6931 奖励差 +0.0000 准确率 0.000
  logp(chosen) -14.58 logp(rejected) -133.04
训练后 测试集: 损失 0.0000 奖励差 +15.4995 准确率 1.000
  logp(chosen) -17.85 logp(rejected) -291.31
```

`sim.py`:

```text
step 300 loss 0.4134 s +1.68 +0.94 -0.11 -0.39 -2.12
同序 True
```

## 和文章对照

整理时在云服务器 CPU 上跑过(gpt2 从 Hugging Face 下载),退出码都是 0。

- `sim.py`、`calc.py`、`calc2.py`、`make_pref.py`:输出和文章逐字一致。
- `next_tok.py`、`bare_gen.py`、`tok_france.py`(2026-12-28 重写文章时加入):输出和写文章时的原始输出逐字一致;文章里 `tok_france.py` 的输出中间几行省略了。
- `sim_kl.py`:输出和文章 3.4 逐字一致;另存 `sim_kl_hist.npy`(画图用,不提交)。
- `make_data.py`、`make_pref.py`:生成的 json 和 `data/` 里的逐字节相同。
- `base_gen.py`:两段生成和文章逐字一致;多打印一行 Hugging Face 的「未登录请求」提示,不影响结果。
- `sft.py mask`:CPU 上完整跑要约 9 分钟,整理时只做了冒烟。做法是在内存里读入源码,把步数 60 换成 2、测试集取前 2 条后 `exec`,仓库文件不改。打印「设备: cpu」,第 0 步训练损失 2.4668,和文章 CPU 那次一致;训练前测试损失 1.5023 只是前 2 条的平均,和文章 8 条的 1.9411 不可比。能存出 `sft_model/`。
- `dpo.py`:同样冒烟(2 步,测试集前 2 条,训练集评估前 8 条),从上一步存的 `sft_model/` 读起,打印「起点模型: sft_model」,训练前损失 0.6931(= ln 2),和文章一致;其余数字因为只训了 2 步,和文章不可比。
- 文章第二节的 SFT 数字(1.9411 → 0.2717,551 秒)来自云服务器 CPU;第四节 DPO(4.4)的起点在 Colab T4 上用同一个 sft.py 重跑(1.9412 → 0.3174)。同一个种子,GPU 和 CPU 的随机数、浮点运算顺序不同,所以两次结果不同。
- 计时类数字和机器有关,每次运行都会变。
