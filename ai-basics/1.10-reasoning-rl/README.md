# 1.10 推理模型与强化学习

文章:https://edgeever.jklands.com/share/ai-1-10-reasoning-rl

先用 GPT-2 看「加不加思维链」,再用 5 选 1、10 选 1 的老虎机小模拟手算 REINFORCE 的基线和 GRPO 的优势,最后在一个从零训练的小 GPT 上做两位数加法的强化学习(可验证奖励 + GRPO 式),并和继续 SFT 对比。所有程序在云服务器 CPU(2 核 ARM,约 11 GB 内存,没有 GPU)上跑过。

## 文件

| 文件 | 内容 | 对应文章 | 需要什么 |
| --- | --- | --- | --- |
| `demo_gpt2.py` | gpt2 直接问和 few-shot 思维链各做 20 道两位数加法 | 1.2 | gpt2 权重 |
| `bandit.py` | 5 选 1 的 REINFORCE,有无基线、奖励整体加 1 | 2.6 | torch,几秒 |
| `fig/a_figs.py` | 第一、二节的两张图 a_think、a_reinforce | 一、二 | 先跑 `bandit.py` |
| `b_grpo.py` | GRPO 流程图和 3 组奖励的优势手算 | 3.2 | numpy、matplotlib |
| `b_clip.py` | 裁剪手算表,一组里有对有错的概率表 | 3.2、3.3 | 无 |
| `b_lr.py` | 10 选 1 上三种优势写法的学习率网格、梯度噪声、步长对齐,画 b_lr 图 | 3.4 | numpy、matplotlib,约 1 分钟 |
| `arith_data.py` | 字符表、题目划分、评分、测试;从 `../1.6-gpt-from-scratch/gpt_clean.py` 导入 GPT | 4.1 | 先有 1.6 的目录 |
| `arith_sft.py` | SFT 预热到测试准确率 40%,存 `sft.pt` | 4.2 | CPU 约 2 分钟 |
| `arith_rl.py` | GRPO 式 RL(无 KL、KL 0.05)和继续 SFT 各 150 步,存 `rl_result.json` | 4.3~4.6 | `sft.pt`,CPU 约 15 分钟 |
| `fig/c_plot.py` | 第四节的 c_rl_curve 图 | 4.4 | `rl_result.json` |
| `fig/base.py`、`fig/chk.py` | 画图的公共样式和文字重叠检查 | | |

`b_clip.py` 是把写文章时在命令行里算的两张表整理成文件,逻辑相同。`b_lr.py` 多了一个 `wide` 参数,对应文章里把学习率网格扩到 0.2~51.2 的那次。其余脚本只改了文件头注释,`demo_gpt2.py` 删了 `HF_HUB_OFFLINE`,`arith_data.py` 把 1.6 的路径改成相对路径。

## 运行

在本目录(`ai-basics/1.10-reasoning-rl`)下:

```bash
pip install -r ../../requirements.txt
python b_clip.py
python b_grpo.py          # 要先有 fig/ 目录里的 base.py、chk.py(已在仓库里)
python bandit.py
python b_lr.py            # python b_lr.py wide 是扩大网格那次
python demo_gpt2.py       # 约 5 分钟,gpt2 第一次运行自动下载
python arith_sft.py       # 约 2 分钟
python arith_rl.py        # 约 15 分钟
```

### 生成的文件

| 文件 | 由谁生成 |
| --- | --- |
| `bandit_curves.pt` | `bandit.py` |
| `b_lr.pkl`、`fig/b_lr.png`、`fig/b_grpo.png` | `b_lr.py`、`b_grpo.py` |
| `sft.pt` | `arith_sft.py` |
| `rl_result.json` | `arith_rl.py` |

这些文件都不提交(`.gitignore` 已挡住 `*.pt`、`*.json`)。

### 预期输出的关键行

`arith_sft.py`:

```text
step 280 loss 0.401 acc 0.400
stop at 280, 106s, acc 0.400
```

`arith_rl.py` 的 RL(无 KL)最后一行:

```text
rl b=0.0 s150 acc 0.752 rw 0.48 347s
```

`b_lr.py` 中 G=4、学习率 0.1 的达到 0.9 的步数:无基线 240,组均值基线 320,GRPO 式 145。

## 和文章对照

- `bandit.py`、`b_clip.py`、`b_grpo.py`、`b_lr.py`、`b_lr.py wide`:在云服务器上重跑,输出和文章用的 `.out` 逐字节一致(b_grpo 多一行画图时的「文字 6 重叠 []」检查输出)。
- `demo_gpt2.py`:重跑结果和文章一致:47+38 两种方式都答错,20 道题 `{'direct': 0, 'few-shot CoT': 0}`;多出的只是模型加载进度条和 Hugging Face 的提示。
- `arith_sft.py`、`arith_rl.py`:完整跑要约 2 分钟和 15 分钟,整理时只做冒烟:在内存里把步数改小(预热 20 步,RL 和继续 SFT 各 4 步),仓库文件不改。预热 20 步的输出「step 20 loss 1.615 acc 0.010」和文章 4.2 的表一致,RL 和继续 SFT 都能跑完并写出结果。4 步的准确率和文章不可比。文章第四节的 40.0%、75.2%、82.0%、73.0% 来自写文章时的完整运行。
- 计时类数字(106 秒、347 秒、65 秒)和机器有关,每次运行都会变;RL 只跑了一个随机种子。
