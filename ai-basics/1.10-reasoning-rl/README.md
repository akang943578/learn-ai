# 1.10 推理模型与强化学习

文章:https://edgeever.jklands.com/share/ai-1-10-reasoning-rl

先用 GPT-2 看「给带步骤的例题」对小模型有没有用,再用猜答案小游戏和判分程序手算强化学习、基线、GRPO 的优势,最后在一个从零训练的小 GPT 上做三位数加法:预热时教两种写法(直接答、先写步骤),RL 只按最终答案给分,看模型最后选哪种写法。

## 文件

| 文件 | 内容 | 对应文章 | 需要什么 |
| --- | --- | --- | --- |
| `demo_gpt2.py` | gpt2 直接问和思维链提示各做 20 道两位数加法 | 1.3 | gpt2 权重(第一次运行自动下载),CPU 约 1 分钟 |
| `game.py` | 三选一猜答案小游戏的手算和 30 轮模拟,奖励全正、减平均、token 例子、GRPO 手算;写出 `game_curves.npy` | 3.1~3.5 | numpy,1 秒 |
| `judge.py` | 判分程序(格式分 + 准确分),给四份回答打分并算组内优势 | 3.4、3.5 | numpy,1 秒 |
| `bandit.py` | 5 选 1,有无基线、奖励整体加 1 的对比;写出 `bandit_curves.pt` | 3.2 | torch,几秒 |
| `cot_rl.py` | 三位数加法。设置 A 预热时一半写步骤,设置 B 只有 10% 写步骤;之后做 GRPO 式 RL,只按最终答案给分;设置 A 另做继续 SFT 对照;写出 `cot_result.json`。自包含,GPT 类复制自 1.6 的 `gpt_clean.py` | 第四节 | 有 GPU 更快:Colab T4 约 6 分钟(含开机);CPU 很慢 |
| `fig/p_map.py` | 开头的全篇路线图 p_map | 开头 | matplotlib |
| `fig/w1_compare.py` | 第一节的对比图 w1_compare(手写示意) | 1.1 | matplotlib |
| `fig/w2_figs.py` | 第二节的 w2_loop、w2_emerge | 2.3、2.4 | matplotlib |
| `fig/w3_figs.py` | 第三节的 w3_game、w3_grpo | 3.1、3.5 | 先跑 `game.py` |
| `fig/a_figs.py` | 第三节的 a_reinforce(另一张 a_think 是旧版文章用的) | 3.2 | 先跑 `bandit.py` |
| `fig/w4_plot.py` | 第四节的 w4_curve | 4.5 | `cot_result.json` |
| `fig/base.py`、`fig/chk.py` | 画图的公共样式和文字重叠检查 | | |

## 运行

在本目录(`ai-basics/1.10-reasoning-rl`)下:

```bash
pip install -r ../../requirements.txt
python demo_gpt2.py
python game.py
python judge.py
python bandit.py
python cot_rl.py smoke    # 冒烟:每段只跑 1~2 步,测试集只用 16 题
python cot_rl.py          # 正式:有 GPU 自动用
colab run --gpu T4 cot_rl.py > cot_rl.out   # 写文章时用的方式
cd fig
python p_map.py
python w1_compare.py
python w2_figs.py
python w3_figs.py ../game_curves.npy
python a_figs.py
python w4_plot.py
```

`colab run` 是 Google Colab 的命令行工具(google-colab-cli),自动开一台 T4 机器、跑完、关机。这时 `cot_result.json` 写在远端,脚本最后把同样的 JSON 打印在 `@@JSON@@` 和 `@@END@@` 两行之间,从 stdout 里切出来存成 `cot_result.json` 即可。

生成的 `*.pt`、`*.json`、`*.npy`、图片不提交(`.gitignore` 挡住 `*.pt`、`*.json`)。

### 预期输出的关键行

`judge.py`:

```text
回答1: 格式 1 准确 1 奖励 2
回答2: 格式 1 准确 0 奖励 1
回答3: 格式 0 准确 1 奖励 1
回答4: 格式 1 准确 1 奖励 2
组平均 1.5 标准差 0.5
优势 [ 1. -1. -1.  1.]
```

`cot_rl.py`(写文章时 T4 上的一次运行):

```text
w0.5 s 300 acc 0.368 st 0.65 d 0.01 s 0.58
rl s200 acc 0.952 st 1.00 len 26.2 rw 0.92
sft s200 acc 0.292 st 0.30 len 11.6 rw 0.00
w0.1 s 500 acc 0.392 st 0.00 d 0.39 s 0.24
rl s200 acc 0.914 st 0.00 len 5.6 rw 0.84
```

前三行是设置 A(预热、RL 200 步、继续 SFT 200 步),后两行是设置 B。GPU 上的随机数和 CPU 不同,换机器后数字会变。

## 和文章对照

- `judge.py`、`game.py`:整理进仓库后在云服务器 CPU 上重跑,输出和文章用的 `.out` 逐字节一致。
- `bandit.py`:重跑的梯度方差 1.2440、0.0954 和文章 3.2 的表一致。
- `demo_gpt2.py`:和上一版文章同一个脚本,输出 `{'direct': 0, 'few-shot CoT': 0}`。
- `cot_rl.py`:正式结果来自写文章时在 Colab T4 上的一次完整运行(文章第四节的 36.8%、95.2%、29.2%、39.2%、91.4%)。整理进仓库后只在云服务器 CPU 上跑了 `smoke`,能跑完并写出 `cot_result.json`,`w4_plot.py` 能读它画图;冒烟只有 1~2 步,数字和文章不可比。
- 每组设置只跑了一个随机种子;秒数只代表那一次运行。
- 上一版文章用的 `arith_data.py`、`arith_sft.py`、`arith_rl.py`(两位数加法 RL)、`b_clip.py`、`b_grpo.py`、`b_lr.py`、`fig/c_plot.py` 新版不再引用,已从本目录删除,需要时看 git 历史。
