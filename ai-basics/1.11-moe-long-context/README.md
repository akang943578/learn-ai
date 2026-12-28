# 1.11 MoE 与长上下文

文章:https://edgeever.jklands.com/share/ai-1-11-moe-long-context

第一节算稠密模型和 MoE 的参数账;第二节手算一个 token 过一层 MoE、路由器怎么靠梯度学会分工、坍缩和负载均衡损失;第三节在 1.6 的字符级 GPT 上训练稠密、MoE、MoE 加均衡损失三组,再测 MoE 为什么反而变慢、多大才划算;第四节算长上下文的三个难点;第五节手算 RoPE、位置插值和滑动窗口。训练和测速在 Colab T4 上跑,其余都在云服务器 CPU(2 核 ARM,约 11 GB 内存,没有 GPU)上跑过。

## 文件

| 文件 | 内容 | 对应文章 | 需要什么 |
| --- | --- | --- | --- |
| `m1_calc.py` | 稠密模型每 token 运算;GPT-2 小号一层前馈换成 8 专家 top-2 的参数账,含半宽专家 | 1.1、1.3 | 几秒 |
| `fig/m1_dense_vs_moe.py` | 图 m1_dense_vs_moe(稠密和 MoE 对比示意) | 1.2 | matplotlib |
| `a_calc.py` | 一个 token 的 top-2 路由手算(末尾的参数账新版由 `m1_calc.py` 负责) | 2.1 | numpy,几秒 |
| `fig/a_moe.py` | 图 a_moe(手设路由的示意图) | 2.1 | matplotlib |
| `m2_specialize.py` | 手算一步梯度;两类输入、2 个专家的分工小模拟;4 个专家的坍缩和负载均衡损失;写出 `m2_specialize.json` | 2.2、2.3 | numpy,几秒 |
| `fig/m2_specialize_fig.py` | 图 m2_specialize | 2.2 | 先跑 `m2_specialize.py` |
| `moe.py` | MoE 层(逐专家循环)和 `make_model`;被下面两个脚本导入 | 2.1、3.1 | 先有 `../1.6-gpt-from-scratch` |
| `train_moe.py` | 三组训练、验证损失、路由统计,输出 `moe_res_<设备>.json` | 2.4、3.1 | tinyshakespeare(自动下载);GPU 约 11 分钟 |
| `colab_bundle.py` | 把 gpt_clean、moe、train_moe 合成一个文件,方便上传 Colab | 2.4、3.1 | Colab T4 |
| `fig/b_plot.py` | 图 b_route(每个专家的名额占比)和 b_curve(三组验证损失曲线) | 2.4、3.1 | `moe_res_cuda.json` |
| `m3_bench.py` | 前馈层测速:小稠密、MoE 朴素循环、MoE 批量矩阵乘、大稠密,d=128~2048;再测整模型(加大稠密)每步耗时 | 3.2、3.3 | GPU(Colab T4 约 3 分钟);没有 1.6 目录时自动 git clone 本仓库;CPU 上加 `small` 跑缩小版 |
| `colab_bench.out` | `m3_bench.py` 在 T4 上的原始输出 | 3.3 | |
| `m3_util.py` | 用 T4 耗时算每秒实际运算量、一层专家权重大小和读取时间、一批 token 用到几个专家 | 3.2 | 几秒 |
| `fig/m3_speed.py` | 图 m3_speed | 3.3 | `colab_bench.out` |
| `c_tok.py` | GPT-2 分词器数三份文本的 token 数 | 4.1 | `input.txt`、一份中文文本 `zh.txt`、gpt2 分词器 |
| `c_cost.py` | 注意力格子数、字节数、占一层算量的比例,画 c_cost 图 | 4.2 | numpy、matplotlib,几秒 |
| `c_sdpa.py` | CPU 上 `scaled_dot_product_attention` 的耗时 | 4.2 | torch,约 1 分钟 |
| `fig/kv.py` | 图 kv(KV 缓存随长度) | 4.3 | matplotlib |
| `c_wpe.py` | 1.6 的 wpe 只有 256 行;GPT-2 按位置段的损失;1025 个 token 报错 | 4.4 | `input.txt`、gpt2 权重、先有 1.6 目录,内存留 3 GB |
| `fig/lim.py` | 图 lim(Lost in the Middle 的 U 形曲线,数字抄自论文附录表 6) | 4.5 | matplotlib |
| `rope_hand.py` | RoPE 手算表 | 5.1 | numpy,几秒 |
| `fig/d_figs.py` | 图 d_rope(另两张 d_interp、d_window 是上一版文章用的) | 5.1 | matplotlib |
| `pi_calc.py` | 位置插值前后最慢一对维度的角度 | 5.2 | numpy,几秒 |
| `window_calc.py` | 滑动窗口的格子数和 KV 缓存 | 5.3 | 几秒 |
| `reach.py` | 滑动窗口一层层往回能看多远 | 5.3 | 几秒 |
| `fig/l2_figs.py` | 图 l2_interp、l2_stack | 5.2、5.3 | matplotlib |
| `fig/p_map.py` | 开头的全篇路线图 p_map | 开头 | matplotlib |
| `fig/base.py`、`fig/chk.py` | 画图的公共样式和文字重叠检查 | | |

`c_wpe.py`、`c_tok.py`、`moe.py` 把写文章时的绝对路径改成了相对路径,其余脚本只加了文件头注释。

## 运行

在本目录(`ai-basics/1.11-moe-long-context`)下:

```bash
pip install -r ../../requirements.txt
python m1_calc.py
python a_calc.py
python m2_specialize.py
python m3_util.py
python c_cost.py          # 生成 fig/c_cost.png
python c_sdpa.py
python rope_hand.py
python pi_calc.py
python window_calc.py
python reach.py
bash ../1.6-gpt-from-scratch/get_data.sh   # 得到 input.txt
python c_tok.py zh.txt    # zh.txt 换成任意一份中文文本
python c_wpe.py           # 约几分钟,gpt2 第一次运行自动下载
```

训练 MoE 和测速要用 GPU。在 Colab T4 上:

```bash
colab run --gpu T4 colab_bundle.py 4000
colab run --gpu T4 m3_bench.py > colab_bench.out
```

也可以把 `colab_bundle.py` 的内容贴进 Colab 笔记本运行。会生成 `moe_res_cuda.json`,放到本目录后在 `fig` 下 `python b_plot.py` 画图。其余图在 `fig` 下直接 `python 文件名.py`。

### 生成的文件

| 文件 | 由谁生成 |
| --- | --- |
| `moe_res_<设备>.json` | `train_moe.py`、`colab_bundle.py` |
| `m2_specialize.json` | `m2_specialize.py` |
| `fig/*.png` | 各画图脚本 |
| `input.txt` | `get_data.sh` |

这些文件都不提交。`colab_bench.out` 是文章用的那次 T4 输出,提交了,`fig/m3_speed.py` 读它。

### 预期输出的关键行

`m1_calc.py`:

```text
dense 4722432 router 6144
moe total 37785600 active 9451008
total/dense 8.001 active/dense 2.001
half expert 2361600 total 18898944 active 4729344
total/dense 4.002 active/dense 1.001
```

`m2_specialize.py` 开头:

```text
== 手算一步 ==
权重 wA=0.500 wB=0.500
输出 y=0.200 损失 L=0.320
```

`train_moe.py 4000` 的最后几行(文章 3.1 的表):稠密 val 1.5673,MoE 无均衡损失 1.6124,加均衡损失 1.6169。

## 和文章对照

- `m1_calc.py`、`m2_specialize.py`、`m3_util.py`、`pi_calc.py`、`reach.py`、`rope_hand.py`、`window_calc.py`:在云服务器上重跑,输出和文章用的 `.out` 逐字节一致。所有画图脚本重跑成功;`fig/b_plot.py` 画出的 b_route、b_curve 和文章用的图逐字节一致。
- `c_tok.py`:莎士比亚和中文两行和文章一致(338025 个 token、3.3;38896 个、0.52)。仓库 .py 那行会随仓库变:文章写时是 306,466 字符、191,780 token、1.6,本次提交后重跑是 339,440 字符、214,222 token、1.58,因为本次加入了新脚本。
- `c_wpe.py`、`c_sdpa.py`、`c_cost.py`:沿用上一版的核对(c_wpe 各位置段损失 5.767、5.865、4.832、4.599、4.263、4.266、4.108,1025 个 token 报错;c_sdpa 耗时随机器负载变,倍数约 4 倍)。
- `train_moe.py`、`m3_bench.py`:正式结果来自写文章时在 Colab T4 上的一次运行,只有一个随机种子;没有在 CPU 上重跑完整配置。
- 上一版文章用的 `time_cpu.py`(CPU 上稠密和 MoE 每步耗时)和 `rope_range.py`(角度范围实验)新版不再引用,已从本目录删除,需要时看 git 历史。新版对应的内容是 `m3_bench.py`(T4 测速)和 `pi_calc.py`。
