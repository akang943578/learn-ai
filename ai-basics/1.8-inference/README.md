# 1.8 推理与加速:采样、KV 缓存、量化、投机解码

文章:https://edgeever.jklands.com/share/ai-1-8-inference

讲模型训练好以后怎么生成文字、怎么生成得更快:用 GPT-2 比较贪心、温度、top-k、top-p、重复惩罚几种采样方法;在 1.6 的字符级 GPT 上手写 KV 缓存,核对结果一字不差并测速;把 GPT-2 的线性层量化成 int8、int4 看困惑度;用 GPT-2 当大模型、DistilGPT2 当草稿模型做投机解码。全部在一台没有 GPU 的云服务器(2 核 ARM CPU,约 11 GB 内存)上跑。

## 文件

| 文件 | 内容 | 对应文章 | 需要什么 |
| --- | --- | --- | --- |
| `hand.py` | 贪心、top-p、重复惩罚的手算例子;GPT-2 在 T4 上读权重和计算各要多久的粗算 | 推理与采样 | 无 |
| `sample_gpt2.py` | GPT-2 用六种采样方法各写 40 个 token,数重复的 3-gram;换 10 个种子;和 `model.generate` 核对贪心;测一次前向输入 1 个和 64 个 token 的耗时 | 推理与采样 | gpt2 权重 |
| `gpt_kv.py` | 1.6 的 `GPT` 的子类 `GPTKV`,加了 `attn_kv`、`forward_kv`、`generate_kv` 三个方法(带 KV 缓存) | KV 缓存 | 1.6 的 `gpt_clean.py` |
| `check_kv.py` | 同一个随机初始化的模型,有缓存和没缓存各生成 200 个字符,逐字比对、比 logits | KV 缓存 | `gpt_kv.py`、`input.txt` |
| `demos/kv_same.py` | 不带缓存分别喂 'R'、'RO'、'ROM'、'ROME',打印第 1 层和第 6 层里位置 0 的 k,看它不随后面的字符变;换成 'JOME' 作对照;最后打印缓存里 k 所在的设备 | KV 缓存 | 1.6 的 `gpt_clean.py`、`gpt_kv.py`、`input.txt` |
| `demos/kv_one_step.py` | 带缓存先喂 'ROM' 再喂 'E',打印第 1 层第 1 个头里 E 对 R、O、M、E 的注意力权重、缓存长度 3 → 4,检查 R、O、M 的 k、v 没变 | KV 缓存 | 1.6 的 `gpt_clean.py`、`gpt_kv.py`、`input.txt` |
| `bench_kv.py` | 有缓存和没缓存各生成 50/100/200/255 个字符,3 次取中位数;写满 256 个位置后数缓存大小 | KV 缓存 | `gpt_kv.py` |
| `bench_hf.py` | Hugging Face gpt2 的 `generate` 开、关 `use_cache` 各生成 100 个 token | KV 缓存 | gpt2 权重 |
| `toy.py` | 查 float32/float16/bfloat16/int8 的范围和精度;5 个手设权重的 int8、int4 量化;离群值例子 | 量化 | 无 |
| `gpt2_quant.py` | 把 GPT-2 的 48 个线性层假量化成 int8 按通道、int4 按组/按通道/按张量,算困惑度、推算大小、贪心生成 | 量化 | gpt2 权重、`input.txt` |
| `quant_scope.py` | 手设 4×8 矩阵(一个离群值 8.00)按张量、按通道、按组(g = 4)量化成 int4,数变成 0 的个数、平均误差、每个 scale | 量化(4.3) | torch |
| `prefill_verify.py` | GPT-2 一次前向和带缓存逐个喂比较每个位置的 argmax;DistilGPT2 猜 4 个、GPT-2 一次前向验证的一轮 | prefill(1.2)、投机解码(5.2) | gpt2、distilgpt2 权重 |
| `sim_sampling.py` | 采样版投机解码验证规则 `min(1, p/q)` 的 100 万次模拟 | 投机解码 | numpy |
| `spec.py` | 贪心投机解码(k = 2、4、6,3 个提示词),和普通贪心、HF 的 `assistant_model` 对照;测两个模型一次前向的耗时 | 投机解码 | gpt2、distilgpt2 权重 |
| `fwd_scan.py` | gpt2 一次前向新喂 1~64 个 token 的耗时 | 投机解码 | gpt2 权重 |
| `mm_scan.py` | 一次 (m×768)@(768×3072) 矩阵乘法的耗时 | 投机解码 | 无 |
| `batch_sim.py` | 静态批处理和连续批处理的空闲格子模拟(4、8、1000 个请求) | 上线服务(6.1) | numpy |
| `paged_calc.py` | KV 缓存按最大长度预留和按 16 个 token 一页分配的浪费,GPT-2 和 Llama 2 7B 一个请求占的显存 | 上线服务(6.2) | 无 |
| `online_softmax.py` | FlashAttention 的分块 softmax(在线 softmax)和直接算的最大差;T = 4096 时一层分数表的大小 | 上线服务(6.3) | torch |
| `fwd_scan_gpu.py` | GPU 上 gpt2 一次前向新喂 1~16 个 token 的耗时(写文章时在 Colab T4 上跑) | 投机解码(5.1) | gpt2 权重、GPU |
| `spec_gpu.py` | `spec.py` 的 GPU 版贪心投机解码,float16,可换大模型(如 gpt2-large) | 投机解码(5.1) | gpt2、distilgpt2 权重、GPU |
| `kd_gpu.py` | GPT-2 当老师,从 GPT-2 每两层取一层得到 6 层学生,在 tinyshakespeare 上比较只用交叉熵和蒸馏损失(α = 0.5、T = 2)的验证困惑度 | 蒸馏(6.4) | gpt2 权重、`input.txt`;建议 GPU |
| `results/bench_kv.json` | 写文章时 `bench_kv.py` 的结果(文章 KV 缓存测速图的数据) | KV 缓存 | |
| `results/spec.json` | 写文章时 `spec.py` 的结果(文章投机解码结果图的数据) | 投机解码 | |

6.4 蒸馏小实验的代码块和输出来自 `kd_gpu.py`(文章里的数是 `python kd_gpu.py 30 4 10` 在 2 核 CPU 上跑的,约 20 分钟)。文章里 KV 缓存部分的三段代码都在 `gpt_kv.py` 里;check_kv.py、bench_kv.py、bench_hf.py、sample_gpt2.py、gpt2_quant.py、spec.py 的代码块是从这些脚本里摘出来的主要部分。每个文件开头的注释写了来源和改动。

`gpt_kv.py` 要 import 1.6 的 `gpt_clean.py`,所以 `check_kv.py`、`bench_kv.py` 运行时用 `PYTHONPATH=../1.6-gpt-from-scratch` 把 1.6 的目录加进去。`check_kv.py` 只用 `input.txt` 建 65 个字符的字符表;`gpt2_quant.py` 读 `input.txt` 的前 10,000 个字符算困惑度。`input.txt` 用 1.6 的 `get_data.sh` 下载到本目录。

GPT-2(约 500 MB)和 DistilGPT2(约 350 MB)的权重第一次运行时从 Hugging Face 自动下载,之后读本机缓存。已经下载过、想完全离线运行,在命令前加 `HF_HUB_OFFLINE=1`。

`.gitignore` 挡住了 `*.json`,`results/` 里的两个 json 是用 `git add -f` 特意提交的,合计约 16 KB。

## 运行

在本目录(`ai-basics/1.8-inference`)下:

```bash
pip install -r ../../requirements.txt
bash ../1.6-gpt-from-scratch/get_data.sh
python hand.py
python toy.py
python sim_sampling.py
python mm_scan.py
python quant_scope.py                                    # 不到 1 秒
python batch_sim.py                                      # 不到 1 秒
python paged_calc.py                                     # 不到 1 秒
python online_softmax.py                                 # 不到 1 秒
PYTHONPATH=../1.6-gpt-from-scratch python demos/kv_same.py # 几秒
PYTHONPATH=../1.6-gpt-from-scratch python demos/kv_one_step.py # 几秒
PYTHONPATH=../1.6-gpt-from-scratch python check_kv.py    # 约 1 分钟
PYTHONPATH=../1.6-gpt-from-scratch python bench_kv.py    # 约 3 分钟,写 bench_kv.json
python bench_hf.py                                       # 约 2 分钟
python gpt2_quant.py                                     # 约 3.5 分钟
python prefill_verify.py                                 # 约 20 秒
python fwd_scan.py                                       # 约 2 分钟
python sample_gpt2.py                                    # 约 9 分钟
python spec.py                                           # 约 9 分钟,写 spec.json
```

时间是整理时在 2 核 CPU 上的实测。上面这些都没有命令行参数,也都不需要 GPU。

`fwd_scan_gpu.py`、`spec_gpu.py` 要 GPU,`kd_gpu.py` 建议用 GPU。写文章时在 Colab 的免费 T4 上跑:先选 GPU 运行时,再运行下面两行(没有 GPU 时会退回 CPU,数字和文章不可比):

```bash
python fwd_scan_gpu.py
python spec_gpu.py gpt2 distilbert/distilgpt2 2 4
python spec_gpu.py gpt2-large distilbert/distilgpt2 2 4
python kd_gpu.py                 # 默认 400 步、batch 16;文章里是 CPU 缩小版 30 4 10
```

`spec_gpu.py` 截断缓存时用 `cache.crop(-删几个)`,因为有的 transformers 版本的 `crop` 只收负数;`spec.py` 用的是正数参数,在云服务器的 transformers 5.14.1 上能正常截断,所以没改。

### 生成的文件

| 文件 | 由谁生成 | 内容 |
| --- | --- | --- |
| `input.txt` | `get_data.sh` | tinyshakespeare,1,115,394 字节 |
| `bench_kv.json` | `bench_kv.py` | 各长度的 3 次计时、每一步的计时 |
| `spec.json` | `spec.py` | 各提示词、各 k 的计时、前向次数、接受率 |

这些文件都不提交到仓库(`results/` 下写文章时的两份除外,见上)。

### 预期输出的关键行

`check_kv.py`:

```text
生成的字符相同: True  长度 207
前 60 个字符: 'ROMEO:\nFFFFFFFFFFFFFFFFFFFFFFFQQQQQQQQQQQQQQQQQQQQQQQQ,,,,,,'
200 步里 logits 的最大差: 2.29e-06  平均每步最大差: 1.25e-06
缓存形状(第 1 块的 K): (1, 6, 207, 64)
generate_kv 与 generate(top_k=1)相同: True True
温度 1.0 随机抽样(种子 1)相同: True
```

`bench_kv.py`(写文章时那次;计时每次运行都不同):

```text
n=255 有缓存    2.73 秒 每字   10.7 毫秒 | 没缓存   20.72 秒 每字   81.3 毫秒 | 快   7.6 倍
生成完 256 个位置后,缓存一共 1179648 个数, 4718592 字节 = 4.5 MiB;每块 K 的形状 (1, 6, 256, 64)
```

`gpt2_quant.py`(困惑度部分):

```text
== float32: 损失 4.4331 困惑度 84.188 缩放系数个数 0 相对误差 0.0000 线性层权重推算 339.7 MB 全模型推算 497.8 MB 前向一段用时 5.551 s
== int8 按通道: 损失 4.4200 困惑度 83.096 缩放系数个数 82944 相对误差 0.0112 线性层权重推算 85.1 MB 全模型推算 243.1 MB 前向一段用时 5.395 s
== int4 按组(128): 损失 4.5102 困惑度 90.942 缩放系数个数 663552 相对误差 0.1282 线性层权重推算 43.8 MB 全模型推算 201.8 MB 前向一段用时 5.644 s
== int4 按通道: 损失 4.9853 困惑度 146.252 缩放系数个数 82944 相对误差 0.1847 线性层权重推算 42.6 MB 全模型推算 200.7 MB 前向一段用时 5.512 s
== int4 按张量: 损失 8.6314 困惑度 5604.829 缩放系数个数 48 相对误差 0.7675 线性层权重推算 42.5 MB 全模型推算 200.5 MB 前向一段用时 5.385 s
```

`sim_sampling.py`:

```text
模拟 1000000 次,接受比例 0.6994
模拟最终分布: {'A': 0.5007, 'B': 0.2991, 'C': 0.2001}
```

`sample_gpt2.py`(10 个种子的重复 3-gram 占比):

```text
贪心	种子数 1	平均 0.579	最小 0.579	最大 0.579	逐个 [0.579]
温度 0.7	种子数 10	平均 0.029	最小 0.000	最大 0.158	逐个 [0.053, 0.0, 0.0, 0.026, 0.0, 0.0, 0.0, 0.0, 0.158, 0.053]
贪心 + 重复惩罚 1.3	种子数 1	平均 0.000	最小 0.000	最大 0.000	逐个 [0.0]
```

## 和文章对照

整理时在云服务器 CPU 上把 12 个文件都跑了一遍(后来补的 demos/kv_same.py、demos/kv_one_step.py 单独跑过)(gpt2、distilgpt2 读本机缓存),退出码都是 0。计时类的数字每次运行都会变(机器上还有别的程序),下面只把非计时的结果当作「一致」的依据。

推理与采样:
- `hand.py`:输出和写文章时逐字一致(概率、top-p 留下的 token、重复惩罚后的分数、0.778 毫秒、0.0038 毫秒、203 倍)。
- `sample_gpt2.py`:六种方法生成的文字、重复 3-gram 占比(贪心 22/38 = 57.9% 等)、10 个种子的逐个占比、两条「手写 == generate: True」都和文章逐字一致。不同的只有计时:每种方法的用时这次是 10.2~11.7 秒(文章 10.3~13.1 秒);一次前向输入 1 个 token 这次 40.5 毫秒、64 个 token 422.4 毫秒(文章是 56.3 和 456.2 毫秒)。

KV 缓存:
- `demos/kv_same.py`:输出和文章逐字一致(四步里位置 0 的 k 前 4 个数相同,最大差 1.5e-06;'JOME' 最大差 1.5;设备 cpu)。打印格式后来改成每行一项,数字和改前相同。
- `demos/kv_one_step.py`:输出和文章逐字一致(4 个权重 0.3042、0.2517、0.2017、0.2424,缓存形状 (1, 6, 3, 64) → (1, 6, 4, 64),True)。
- `check_kv.py`:输出和文章逐字一致(207 个字符相同,logits 最大差 2.29e-06,缓存形状 (1, 6, 207, 64),后两项 True)。
- `bench_kv.py`:缓存大小 4,718,592 字节和形状 (1, 6, 256, 64) 一致。计时不同:255 个字符这次有缓存 2.85 秒、不缓存 20.36 秒、快 7.1 倍(文章 2.73、20.72 秒、7.6 倍);100 个字符这次 0.96 秒和 4.07 秒(文章 1.12 和 5.02 秒)。趋势(不缓存每字越写越慢、有缓存基本不变、倍数随长度增大)一致。
- `bench_hf.py`:「两种输出相同: True」和生成开头一致。计时这次有缓存 5.38 秒、不缓存 28.08 秒(文章 5.24 和 26.75 秒)。
- 1.6 文章写过「CPU 上不缓存生成 100 个字符 28.18 秒」,那次是在同一脚本里先跑了几步训练后测的;这里两次单独测分别是 5.02 秒(写文章时)和 4.07 秒(整理时)。

量化:
- `toy.py`:输出和文章逐字一致。2026-12-28 把 float 读回那一行的打印格式改短(去掉 `torch.` 和列表括号),数字不变。
- `gpt2_quant.py`:五种方案的损失、困惑度、缩放系数个数、相对误差、推算大小、生成文字都和文章逐字一致。只有「前向一段用时」不同:这次 5.38~5.80 秒(文章 5.39~5.64 秒),结论「几种方案用时没有差别」不变。
- 和写文章时的原始脚本比,删了 `os.environ["HF_HUB_OFFLINE"] = "1"` 一行,`input.txt` 从写作机器上的路径改成读当前目录。

量化(4.3,2026-12-28 重新优化时新增):
- `quant_scope.py`:按张量 31 个数变成 0、按通道 9 个、按组 4 个,平均绝对误差 0.2325、0.0710、0.0402,和文章逐字一致。

投机解码:
- `prefill_verify.py`:2026-12-28 新增,文章 1.2 和 5.2 的输出就是这次运行的原样输出(5 个位置一次前向和逐个喂全部 True,logits 最大差 4.20e-04;草稿接受 1 个,和大模型自己贪心相同 True)。
- `sim_sampling.py`、`mm_scan.py` 的非计时部分(分布、接受比例、9.4 MB、FLOPs)逐字一致;`mm_scan.py` 的计时这次 m = 1 是 325 微秒、m = 2 是 1748 微秒(文章 415 和 1755 微秒),「1 行特别快、2~8 行几乎不变」的现象一致。
- `spec.py`:9 组「和普通贪心逐 token 相同」全部 True,HF 带草稿和不带草稿也都和手写贪心相同;每组的大模型前向次数、每次产出、接受率(例如提示词 1、k = 2 是 61/82 = 0.744)和文章逐字一致。计时不同:普通贪心这次 5.17~5.33 秒(文章 5.06~5.88 秒),投机解码 6.72~11.02 秒(文章 7.25~11.31 秒),仍然都比普通贪心慢。HF 自带版本在提示词 3 上这次带草稿 5.58 秒、不带 6.66 秒,带草稿反而快(文章那次是 6.05 对 5.57 秒,带草稿慢);其余两个提示词带草稿仍慢约 1.7~1.9 倍。这说明在这台 CPU 上差距接近时,快慢会被计时波动翻过来。gpt2 一次前向喂 1 个 token 这次 55.2 毫秒(文章 44.9 毫秒)。另外这次多打印了两行 transformers 的弃用提示(关于 `generation_config` 和 `MinNewTokensLengthLogitsProcessor`),不影响结果。
- `fwd_scan.py`:计时这次是 47.5、152.9、145.6、148.8、144.2、206.3、272.9、419.2 毫秒(文章 47.4、146.8、140.0、186.3、275.3、210.4、274.9、430.6 毫秒)。「喂 2 个就跳到约 3 倍、要到 16 个以上平均每个才明显变便宜」一致。文章里 8 个比 16 个还慢(275 对 210 毫秒),这次 8 个是 144 毫秒,说明那一点是计时波动。
- `results/spec.json`、`results/bench_kv.json` 是写文章时那次的结果,文章的图用的是它们,不是上面整理时的数。

上线服务时的加速(第六节,2026-12-28 重新优化时新增):
- `batch_sim.py`:4 个请求、2 个位置时静态 13 步空闲 8 格、连续 10 步空闲 2 格;1000 个请求空闲 42.6% 和 0.7%,和文章逐字一致。
- `paged_calc.py`:预留浪费 85.4%、分页 1.3%,Llama 2 7B 一个请求 1024 MiB 和 152.0 MiB,和文章逐字一致。
- `online_softmax.py`:分块 softmax 最大差 1.1e-16、分块注意力 2.5e-16,和文章逐字一致。

投机解码 GPU 部分(5.1,2026-12-28 重新优化时新增,Colab T4,只跑了提示词 2、k = 4):
- `fwd_scan_gpu.py`:喂 1 个 8.96 ms、16 个 14.49 ms。
- `spec_gpu.py`:gpt2 + distilgpt2 普通贪心 0.98 s、投机解码 0.88 s(1.11 倍),gpt2-large 2.68 s 和 2.67 s(1.01 倍),两组都和普通贪心逐 token 相同。
