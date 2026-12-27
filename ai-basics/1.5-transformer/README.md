# 1.5 Transformer 块:残差、LayerNorm、前馈层、位置编码,最后自己写一个 GPT-2

文章:https://edgeever.jklands.com/share/ai-1-5-transformer

把 GPT-2 一层里除了注意力以外的部件(残差连接、Pre-LN、前馈层、位置编码)逐个拆开测,最后用约 60 行 PyTorch 写出整个 GPT-2,装进 OpenAI 公开的权重,和 Hugging Face 的官方实现逐个数字对账。全部代码在一台没有 GPU 的云服务器(2 核 ARM CPU,约 11 GB 内存)上运行。

## 文件

| 文件 | 内容 | 对应文章 |
| --- | --- | --- |
| `gpt2_mini.py` | 自写 GPT-2:`Attn`、`MLP`、`Block`、`GPT2` 和装权重的 `load_gpt2` | 第六节「完整代码」 |
| `demos/` | 文章里各节实验的原始脚本,见下表 | |

`gpt2_mini.py` 的模型部分和文章代码块一字不差。唯一改动是 `load_gpt2` 的默认路径:原来写死成写文章时那台机器上的权重文件,现在 `path=None` 时用 `huggingface_hub` 从 Hugging Face 下载 `gpt2` 的 `model.safetensors`。文件头有说明。

### demos

所有脚本都是写文章时实际运行的原始脚本。改动只有三类:去掉加本机包路径的 `sys.path.insert` 一行;结果文件从绝对路径改成写到当前目录;加文件头。计算逻辑、种子、打印格式都没改。

| 文件 | 对应文章 | 原始脚本 | 需要什么 |
| --- | --- | --- | --- |
| `sec2_hand_grad.py` | 第二节「为什么加法能让梯度"直通"」:10 层 `0.05x` 的导数、`x + tanh(x)` 的导数 | `hand_grad.py` | 无 |
| `sec2_toy_deep.py` | 第二节「一个 50 层的实验」,第三节「再看没有 LN 会怎样」 | `toy_deep.py` | 无,约 2 分钟 |
| `sec2_gpt2_resid.py` | 第二节「在真实的 GPT-2 上看」,第三节 γ/β 取值、Pre-LN 对账、残差流长度 | `gpt2_resid.py` | Hugging Face `gpt2` |
| `sec4_ffn.py` | 第四节:手算小前馈层、两层合并、拟合 sin(2x)、GELU 表与近似误差、参数账、激活分布、单元表、「不看别的词」 | `b_exp.py` | Hugging Face `gpt2`、tiktoken |
| `sec5_position.py` | 第五节:位置破坏实验、狗咬人、`hidden_states[0]` 对账、位置表结构、正弦编码、RoPE | `c_exp.py` | Hugging Face `gpt2`、tiktoken |
| `sec5_extra.py` | 第五节 `cat` 前 3 维的相加表、位置向量长度、位置表置零后狗咬人的分数 | `c_exp2.py` | Hugging Face `gpt2`、tiktoken |
| `sec6_check_ablation.py` | 第一节形状与数据流表、第 6 步 top5;第六节对账一、对账二、消融实验、计时 | `run_all.py` | `gpt2_mini.py`、Hugging Face `gpt2`、tiktoken |
| `sec6_gelu_check.py` | 第六节「GELU 用的是哪一种」,对账一的分数范围和概率最大差 | `extra.py` | 同上 |
| `sec6_ln_probe.py` | 第六节消融里去掉 ln_f、去掉块内 LN 时逐层的向量长度和 NaN | `ln_probe.py` | `gpt2_mini.py`、Hugging Face `gpt2`、tiktoken |

文章里另外两处代码块不单独成文件:

- 4.4 节 GELU 近似公式那一行,是 Hugging Face transformers 里 `NewGELUActivation` 的源码,`sec4_ffn.py` 和 `sec6_gelu_check.py` 通过 `ACT2FN["gelu_new"]` 调用它。
- 第五节「用代码验证:第 0 层的输入就是两者之和」的 5 行,摘自 `sec5_position.py` 第 1 段。

## 运行

依赖:`torch`、`numpy`、`transformers`、`safetensors`、`huggingface_hub`、`tiktoken`。`torch`、`numpy` 在仓库根目录的 `requirements.txt` 里,其余四个需要另装:

```bash
pip install -r ../../requirements.txt
pip install transformers safetensors huggingface_hub tiktoken
```

在本目录(`ai-basics/1.5-transformer/`)下运行。第一次运行会从 Hugging Face 下载 GPT-2 小号(约 550 MB),之后用缓存。

```bash
python demos/sec2_hand_grad.py
python demos/sec2_toy_deep.py            # 约 2 分钟
python demos/sec2_gpt2_resid.py
python demos/sec4_ffn.py
python demos/sec5_position.py
python demos/sec5_extra.py
PYTHONPATH=. python demos/sec6_check_ablation.py
PYTHONPATH=. python demos/sec6_gelu_check.py
PYTHONPATH=. python demos/sec6_ln_probe.py
```

`sec6_*` 要 `import gpt2_mini`,所以要把本目录加进 `PYTHONPATH`。单独加载自写模型:

```bash
PYTHONPATH=. python -c "from gpt2_mini import load_gpt2; m = load_gpt2(); print(sum(p.numel() for p in m.parameters()))"
```

整理时在云服务器 CPU 上,每个脚本 3 秒到 2 分钟(最慢的是 `sec2_toy_deep.py` 114 秒、`sec6_check_ablation.py` 91 秒)。

### 生成的文件

| 文件 | 由谁生成 | 内容 |
| --- | --- | --- |
| `toy_deep.json` | `sec2_toy_deep.py` | 每层标准差、梯度、训练损失曲线 |
| `gpt2_resid.json`、`gb_ln1.npy` | `sec2_gpt2_resid.py` | 每层修改量和余弦、残差流长度、γ/β |
| `b_results.json`、`b_act.npy` | `sec4_ffn.py` | 第四节全部数字、第 6 层激活值 |
| `c_exp.json`、`wpe_cos.npy`、`wpe_sel.npy`、`wpe_pca.npy`、`rope_rel.npy` | `sec5_position.py` | 第五节全部数字和作图数据 |
| `c_exp2.json` | `sec5_extra.py` | 补充数字 |
| `results.json` | `sec6_check_ablation.py` | 形状、参数个数、对账、消融、计时 |
| `extra.json`、`d_scatter.pt` | `sec6_gelu_check.py` | GELU 核对、对账散点数据 |
| `ln_probe.json` | `sec6_ln_probe.py` | 去掉各个 LN 时逐层的向量长度 |

这些文件都不提交到仓库。文章里的图是用这些文件另外画的,作图脚本没有收进来。

### 预期输出的关键行

`sec2_hand_grad.py`(完整输出):

```text
plain out=1.95313e-13 dout/dx=9.76563e-14
resid out=3.25779 dout/dx=1.62889
d(x+tanh x)/dx at 0.5 = 1.7864 tanh'(0.5)= 0.7864
```

`sec2_gpt2_resid.py` 开头几项:`"d_ln1": 0.0`、`"d_res1": 0.0`、`"d_res2": 0.0`、`"d_raw12": 370.2138366699219`、`"d_post_guess": 13.245615005493164`、`"cos_in0_out11": 0.01549102645367384`。

`sec6_ln_probe.py` 每项的交叉熵:

```text
full ce 2.815105676651001 nan False logit_absmax 226.69808959960938
no_block_ln ce nan nan True logit_absmax nan
no_ln1 ce 12.993914604187012 nan False logit_absmax 98.11123657226562
no_ln2 ce 8.910592079162598 nan False logit_absmax 183.8409881591797
no_ln_f ce 281.77593994140625 nan False logit_absmax 1076.98779296875
```

其余脚本打印的是整份结果字典,文章里用到的数见下一节。

## 和文章对照

整理时把每个脚本在云服务器 CPU 上重跑了一遍,把生成的 json 和写文章时留下的 json 逐项比较(数值按相对差 1e-4 判断),再抽查文章里的数。

| 文件 | 结果 | 文章里的数(抽查) |
| --- | --- | --- |
| `sec2_hand_grad.py` | 一致 | 9.77e-14、1.629、1.7864 |
| `sec2_toy_deep.py` | 3106 项全部相同 | 第二节 0.50→0.081、梯度 1.7e-12、损失 0.5206;第三节 48,283、0.000033 |
| `sec2_gpt2_resid.py` | 337 项全部相同 | Pre-LN 三项最大差 0.0、Post-LN 猜测差 13.2、`hidden_states` 最后一项差 370、余弦 0.015、残差流平均长度 470、`ln_f` 的 γ 均值 1.51 最大 17.4 |
| `sec4_ffn.py` | 1286 项全部相同 | 合并两层差 2.8e-13、放回 GELU 差 375.9、拟合损失 0.436/0.048/9.4e-6、GELU 最大误差 0.00047 在 −2.70、最低点 −0.170 在 −0.75、前馈层占 45.5%、83.1% 小于 0、`it` 位置前馈层差 0.0 而注意力差 6.91 |
| `sec5_position.py` | 160 项全部相同 | `hidden_states[0]` 差 0.0 和 4.538;交叉熵 2.52/7.50/7.65/8.90,恢复后 2.52;RoPE 点积 2.696831 三次、4.948410、8.063104;加法式 43.16/42.69/42.69/44.69/45.33;PCA 33.7%/32.6%/24.8%;正弦线性误差 1.0e-13 |
| `sec5_extra.py` | 16 项全部相同 | |
| `sec6_check_ablation.py` | 除计时外 148 项全部相同 | 总参数 124,439,808、一块 7,087,872;top5 `\n` 0.1978、` It` 0.1138;第一名 11/11、生成 20/20 相同;消融 2.82/7.09/5.94/8.83/13.12/281.78/NaN |
| `sec6_gelu_check.py` | 16 项全部相同 | 4.8e-7、4.7e-4、最大差 0.000416、概率差 4.7e-6、分数 −164.6 到 −31.9、精确 GELU 时差 0.075 |
| `sec6_ln_probe.py` | 210 项全部相同 | 去掉 ln1 12.99、去掉 ln2 8.91、去掉 ln_f 281.78 |

不一致的地方:

- 计时(第六节「计时」)和机器有关。文章是自写 648 毫秒、HF 971 毫秒(T = 11),自写 3351、HF 3137(T = 256)。整理时同一台云服务器上重跑是 272、178、1390、1378 毫秒。文章自己也说只看趋势。
- 文章里有几组数没有对应的脚本,原始生成脚本已经找不到,所以没有收进来:第五节位置表余弦缩小版(第 100 行和第 200 行余弦 0.35、相差 100 的 923 对平均 0.47)、正弦编码相距 100 的余弦 0.4369、傅里叶变换小例子和第 724 维频谱、第三节 `it` 进第 6 层前的前 5 个数和长度 78.04、4.5 节卡片 #1460 的打开分数和关闭实验、第五节 `The cat saw the cat` 的余弦 0.88、GPT-2 四个尺寸的位置表形状。这些数的图在文章里,本目录的脚本复现不了。
