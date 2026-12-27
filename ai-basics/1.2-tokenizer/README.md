# 1.2 分词与 tokenizer:模型看到的不是字,也不是词

文章:https://edgeever.jklands.com/share/ai-1-2-tokenizer

从零写一个 BPE(字节对编码)分词器,在莎士比亚文本上训练 2000 次合并,看它学到了什么;加上 GPT-2 的预切分正则;再用 OpenAI 的 tiktoken 看真实 tokenizer 怎么切数字、大小写、空格,以及同一段内容换成 20 种语言要多花几倍 token。全部代码只用 CPU,在一台云服务器(2 核 ARM CPU,约 11 GB 内存)上跑过。

## 文件

| 文件 | 内容 | 对应文章 |
| --- | --- | --- |
| `bpe.py` | 最小版 BPE:`get_pair_counts`、`merge`、`train`、`encode`、`decode` | 第二节「40 行代码」 |
| `bpe2.py` | 带 GPT-2 预切分正则的 BPE:`PAT`、`merge_word`、`train`、`encode_chunk`、`encode`、`decode`。第三、七节的实验和图都用它 | 第四节 |
| `bpe_article.py` | 第四节贴出的版本(文章只贴了 `train`,这里是完整文件),和 `bpe2.py` 只差注释 | 第四节 |
| `get_data.sh` | 下载 `input.txt`(tinyshakespeare)和 FLORES-200 | 第三、六、七节 |
| `demos/` | 文章里各个实验和图,见下表 | |

文章第四节说「完整的 `merge_word`、`encode`、`decode` 没有全部贴出来」,它们就在 `bpe2.py` 和 `bpe_article.py` 里。

### demos

| 文件 | 对应文章 | 需要什么 | 云服务器 CPU 上实测 |
| --- | --- | --- | --- |
| `sec1_word_level.py` | 第一节词级方案的统计、第一节图右半边、第八节嵌入矩阵大小表 | `input.txt`、`M2000.pkl` | 和文章一致 |
| `sec3_shakespeare_bpe.py` | 第三节词表大小与 token 数的表 | `input.txt` | 和文章一致,约 85 秒 |
| `sec4_presplit.py` | 第四节「44 / 300 和 4 / 300」 | `input.txt` | 和文章一致 |
| `sec5_tiktoken_basic.py` | 第五节 tiktoken 代码块 | tiktoken | 和文章一致 |
| `sec5_tiktoken_cases.py` | 第五节数字、大小写、末尾空格、缩进、strawberry 等切分 | tiktoken | 和文章一致 |
| `sec6_languages.py` | 第六节 20 种语言的 token 倍数表和图 | FLORES-200 devtest、tiktoken | 和文章一致 |
| `sec7_train.py` | 第七节对照实验:训练 A(只英语)、B(6 种语言) | FLORES-200 dev | 见下文 |
| `sec7_eval.py` | 第七节对照实验的表 | `M5_A.pkl`、`M5_B.pkl`、FLORES-200 devtest | 见下文 |
| `check_article_snippets.py` | 第二节手算例子和往返、第四节两个实现一致和正则切分例子、第五节 tiktoken 片段、第六节几种语言倍数 | `input.txt`、FLORES-200、tiktoken | 和文章一致 |
| `make_figures.py` | 文章全部 6 张图 | 上面几个脚本生成的 `M2000.pkl`、`x1.json`、`x3.json`、`x5.json`、`x7.json` | 见下文 |
| `fig_base.py` | 画图的中文字体和颜色设置,被 `make_figures.py` import | | |

demos 都来自写文章时实际运行的原始脚本,只改了数据路径,每个文件头写了改动。脚本都要从本目录运行,并把本目录加进 `PYTHONPATH`,因为它们 `import bpe` 或 `bpe2`。

## 运行

依赖:Python 3.11、`regex`、`tiktoken`,画图另需 `matplotlib` 和 Noto Sans CJK 字体。

```bash
pip install -r ../../requirements.txt   # 包含 regex、tiktoken、matplotlib
bash get_data.sh
export PYTHONPATH=.
python demos/sec5_tiktoken_basic.py
python demos/sec5_tiktoken_cases.py
python demos/sec6_languages.py           # 写出 x1.json
python demos/check_article_snippets.py
python demos/sec4_presplit.py
python demos/sec3_shakespeare_bpe.py     # 约 2 分钟,写出 M2000.pkl、x3.json
python demos/sec1_word_level.py          # 需要 M2000.pkl,写出 x7.json
python demos/sec7_train.py A             # 写出 M5_A.pkl
python demos/sec7_train.py B             # 写出 M5_B.pkl
python demos/sec7_eval.py                # 写出 x5.json
PYTHONPATH=.:demos python demos/make_figures.py   # 6 张 png
```

tiktoken 第一次调用某个编码时会联网下载词表文件并缓存。

### 生成的文件

| 文件 | 由谁生成 | 内容 |
| --- | --- | --- |
| `input.txt` | `get_data.sh` | tinyshakespeare,1,115,394 字节 |
| `flores200_dataset/` | `get_data.sh` | FLORES-200,204 种语言的 dev 和 devtest |
| `M2000.pkl` | `sec3_shakespeare_bpe.py` | 莎士比亚前 90% 上训练的 2000 次合并 |
| `M5_A.pkl`、`M5_B.pkl` | `sec7_train.py` | 第七节两个 tokenizer 的合并表 |
| `x1.json`、`x3.json`、`x5.json`、`x7.json` | 各实验脚本 | 画图用的统计数字 |
| `b1_bpe.png` … `b6_num.png` | `make_figures.py` | 文章里的 6 张图 |

这些文件都不提交到仓库。

### 预期输出的关键行

`sec3_shakespeare_bpe.py` 的最后一行(第三节表的最后一行,测试集每 token 2.61 字节):

```text
{'merges': 2000, 'vocab': 2256, 'train_tokens': 340179, 'test_tokens': 42809, 'train_bytes_per_tok': 2.950958172021201, 'test_bytes_per_tok': 2.6055268751897964} 2.4 s
```

`sec4_presplit.py` 的前两行:

```text
无预切分 跨词块的合并(含字母和标点/换行): 44 / 300
有预切分 同类统计: 4 / 300
```

`sec6_languages.py` 里缅甸语那一行(第六节:gpt2 16.8 倍,cl100k_base 11.62 倍,o200k_base 3.16 倍):

```text
缅甸语      mya_Mymr   164180  466539 |  454689  315796   85029 |  16.81  11.62   3.16
```

## 和文章对照

- 所有脚本的输出数字都和文章一致。整理时重跑生成的 `M2000.pkl`、`M5_A.pkl`、`M5_B.pkl`、`x1.json`、`x3.json`、`x5.json`、`x7.json` 和 6 张图,都和写文章时的文件逐字节一致。
- `make_figures.py` 的文字重叠检测在图 3、图 4 各报 1 处:图 3 是左图横轴刻度 `-250` 和右图纵轴刻度挨得近,图 4 是两个 `1.0` 数值标签上下贴边(重叠 2 像素)。写文章时的图也是这样,文章里用的就是这两张图。
- 第三节「在 100 万字符上训练 2000 次合并花了约 85 秒」:写文章时是 84.6 秒,整理时重跑是 76.7 秒,和机器忙不忙有关。合并表 `M2000.pkl` 和写文章时的逐字节一致。
- 第三节表里的「训练集压缩率 2.95」「前 100 次合并减少 37.5%」等百分比,是文章作者用 `sec3_shakespeare_bpe.py` 打印的 token 数手算的,脚本本身不打印。
- 第六节第二点「128,000 token 的窗口里能装下的句数」(英语约 4,765 句等)不是脚本打印的,是用 `sec6_languages.py` 的 cl100k_base token 数除以 1,012 句再除 128,000 算的:英语 128000 / (27182 / 1012) = 4765.4(文章取 4,765),中文 2,549,印地语 1,001,缅甸语 410。
- 第五节里 tiktoken 的几处细节(`the`、` the`、`The`、` The`、`THE` 的编号 1820、279、791、578、17673,编号 0、1、10000、50000 对应的 token,三个编码的词表大小,`encoding_for_model` 的映射,第九节 `<|endoftext|>` 的三种调用结果)写文章时是在交互环境里直接查的,没有留下脚本。整理时用 tiktoken 0.14.0 重查了一遍,和文章一致,这些没有单独做成文件。
- 第四节「三个版本的正则确实不同」也是交互环境里看的(读各编码的 `_pat_str`),没有脚本。
- `sec4_presplit.py` 还会多打印测试 token 数和 `dog.` 等的切法,文章没有用到这几行。`sec5_tiktoken_cases.py` 里的中文和 emoji 两组、`sec1_word_level.py` 里保留 1000、5000 个词时的未见比例,文章也没有用到。
