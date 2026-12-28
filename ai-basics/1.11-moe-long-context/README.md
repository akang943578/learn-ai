# 1.11 MoE 与长上下文

文章:https://edgeever.jklands.com/share/ai-1-11-moe-long-context

第一节手算 MoE 一层的路由和参数账;第二节在 1.6 的字符级 GPT 上把前馈层换成 MoE,训练稠密、MoE、MoE 加均衡损失三组,看验证损失和路由分布;第三节算注意力算量、KV 缓存、位置表的上限;第四节手算 RoPE、位置插值和滑动窗口。除第二节的训练在 Colab T4 上跑,其余都在云服务器 CPU(2 核 ARM,约 11 GB 内存,没有 GPU)上跑过。

## 文件

| 文件 | 内容 | 对应文章 | 需要什么 |
| --- | --- | --- | --- |
| `a_calc.py` | 一个 token 的 top-2 路由手算;GPT-2 小号一层前馈换成 8 专家的参数账 | 1.1、1.2 | numpy,几秒 |
| `fig/a_moe.py` | 图 a_moe(手设路由的示意图) | 一 | matplotlib |
| `moe.py` | MoE 层(按专家分组计算)和 `make_model`;被下面两个脚本导入 | 2.1、2.2 | 先有 `../1.6-gpt-from-scratch` |
| `train_moe.py` | 三组训练、验证损失、路由统计,输出 `moe_res_<设备>.json` | 2.3~2.6 | tinyshakespeare(自动下载);GPU 约 11 分钟 |
| `colab_bundle.py` | 把 gpt_clean、moe、train_moe 合成一个文件,方便上传 Colab | 二 | Colab T4 |
| `fig/b_plot.py` | 图 b_curve、b_route | 2.4、2.5 | `moe_res_cuda.json` |
| `time_cpu.py` | CPU 上稠密和 MoE 的每步耗时 | 2.7 | 先有 1.6 目录,约 3 分钟 |
| `c_cost.py` | 注意力格子数、字节数、占一层算量的比例,画 c_cost 图 | 3.1 | numpy、matplotlib,几秒 |
| `c_sdpa.py` | CPU 上 `scaled_dot_product_attention` 的耗时 | 3.1 | torch,约 1 分钟 |
| `c_wpe.py` | 1.6 的 wpe 只有 256 行;GPT-2 按位置段的损失;1025 个 token 报错 | 3.3 | `input.txt`、gpt2 权重、先有 1.6 目录,内存留 3 GB |
| `rope_hand.py` | RoPE 手算表 | 4.1 | numpy,几秒 |
| `rope_range.py` | 直接外推和插值的角度范围 | 4.3 | numpy,几秒 |
| `window_calc.py` | 滑动窗口的格子数和 KV 缓存 | 4.4 | 几秒 |
| `fig/d_figs.py` | 图 d_rope、d_interp、d_window | 4.1、4.2、4.4 | matplotlib |
| `fig/base.py`、`fig/chk.py` | 画图的公共样式和文字重叠检查 | | |

`c_wpe.py` 把路径改成相对路径、`input.txt` 读当前目录;`moe.py` 把 1.6 的路径改成相对路径。其余脚本只加了文件头注释。

## 运行

在本目录(`ai-basics/1.11-moe-long-context`)下:

```bash
pip install -r ../../requirements.txt
python a_calc.py
python rope_hand.py
python rope_range.py
python window_calc.py
python c_cost.py          # 生成 fig/c_cost.png
python c_sdpa.py
bash ../1.6-gpt-from-scratch/get_data.sh   # 得到 input.txt
python c_wpe.py           # 约几分钟,gpt2 第一次运行自动下载
python time_cpu.py        # 约 3 分钟
```

训练 MoE 要用 GPU。在 Colab T4 上:

```bash
colab run --gpu T4 colab_bundle.py 4000
```

也可以把 `colab_bundle.py` 的内容贴进 Colab 笔记本运行。会生成 `moe_res_cuda.json`,放到本目录后在 `fig` 下 `python b_plot.py` 画图。

### 生成的文件

| 文件 | 由谁生成 |
| --- | --- |
| `moe_res_<设备>.json` | `train_moe.py` |
| `fig/*.png` | 各画图脚本 |
| `input.txt` | `get_data.sh` |

这些文件都不提交。

### 预期输出的关键行

`a_calc.py`:

```text
ffn 4722432 router 6144
dense layer 4722432 moe total 37785600 moe active 9451008
total/dense 8.001 active/dense 2.001
```

`train_moe.py 4000` 的最后几行(文章 2.4 的表):稠密 val 1.5673,MoE 无均衡损失 1.6124,加均衡损失 1.6169。

## 和文章对照

- `a_calc.py`、`rope_hand.py`、`rope_range.py`、`window_calc.py`、`c_cost.py`:在云服务器上重跑,输出和文章用的 `.out` 逐字节一致(`c_cost.py` 多一行画图时的「文字 重叠」检查输出)。`fig/a_moe.py`、`fig/d_figs.py` 重跑成功。
- `c_wpe.py`:重跑结果一致(256 正常、257 报 IndexError,各位置段损失 5.767、5.865、4.832、4.599、4.263、4.266、4.108,1025 个 token 报错)。为了冒烟把文本缩短过,每段 1024 个 token 的前 8 段不变,所以数字相同。
- `c_sdpa.py`:能跑,耗时和文章不同(256 到 2048 约 4 到 292 毫秒,文章 9 到 549 毫秒),两次跑时机器上别的程序占用不同,倍数仍约 4 倍。
- `train_moe.py`、`time_cpu.py`:完整训练在 Colab T4 上做,没有在 CPU 上重跑。冒烟:CPU 上稠密 20 步能跑完,val 3.2727;moe_aux 2 步能跑完,并输出路由统计;`time_cpu.py` 缩小到 7 步,稠密约 1494 毫秒,MoE 约 2196 毫秒(比例 1.5 倍,文章 2628 对 4425 是 1.7 倍,耗时随机器负载变)。这些冒烟数字和文章不可比。
- 文章第二节的验证损失、路由占比来自写文章时的一次完整运行,只有一个随机种子。
