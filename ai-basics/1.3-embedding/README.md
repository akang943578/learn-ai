# 1.3 嵌入:一个编号怎么变成能表示意思的向量

文章:https://edgeever.jklands.com/share/ai-1-3-embedding

从零写一个 skip-gram 加负采样,在 text8 前 200 万个词上训练 64 维词向量;再拿 gensim 的 word2vec(完整 text8,100 维)和 GPT-2 的真实嵌入矩阵(50,257 × 768)做对照:近邻、余弦相似度、类比、标准类比题准确率。全部代码在一台没有 GPU 的云服务器(2 核 ARM CPU,约 11 GB 内存)上运行。

## 文件

| 文件 | 内容 | 对应文章 | 需要什么 |
| --- | --- | --- | --- |
| `skipgram.py` | 完整的 skip-gram 训练代码:读 text8、造训练对、两张嵌入表、负采样、Adam 训练 2 轮、找最近邻 | 第三节「完整代码」 | `text8`,2 核 CPU 约 7 分钟 |
| `get_data.sh` | 下载 text8 和 GPT-2 权重 `gpt2.safetensors` | 第十二节「数据与模型」 | 联网 |
| `demos/` | 其他演示代码,见下表 | | |

文章第三节「负采样」里的两行 `p_neg = freq ** 0.75` 和 `p_neg /= p_neg.sum()` 是从 `skipgram.py` 第 4 部分摘出来的,不单独成文件。

### demos

| 文件 | 对应文章 | 需要什么 | 云服务器 CPU 上实测 |
| --- | --- | --- | --- |
| `sec2_nn_embedding.py` | 第二节 `nn.Embedding(5, 3)` 示例 | 无 | 和文章一致 |
| `sec5_gensim_w2v.py` | 第五节 gensim word2vec 训练和近邻表 | `text8`,约 7~9 分钟 | 词表一致,近邻部分不同(多线程),见「和文章对照」 |
| `sec5_cluster_diffvec.py` | 第五节「成片聚类」86.8%、差向量余弦 0.35 / 0.38 / 0.52 | `w2v_sg.model` | 和文章一致,随机基线那几个数不是这个脚本算的,见下文 |
| `sec5_analogy_cases.py` | 第五节六道类比题表、多义词和反义词近邻 | `article_W.npy`、`w2v_sg.model` | 和文章一致 |
| `sec5_eval_questions.py` | 第五节同一批 8,995 题上的准确率,第三节自写模型三道类比题 | `article_W.npy`、`w2v_sg.model`、联网 | 和文章一致 |
| `sec5_eval_all.py` | 第五节「gensim 在全部 17,827 道题上 28.5%」 | `article_W.npy`、`w2v_sg.model`、联网 | 和文章一致 |
| `sec6_gpt2_wte.py` | 第六节从权重文件里取出 `wte.weight` | `gpt2.safetensors` | 形状和文章一致 |
| `sec6_gpt2_neighbors.py` | 第六节 token 对的余弦、随机基线 0.27、近邻表 | `gpt2_wte.npy` | 和文章一致 |
| `sec6_gpt2_checks.py` | 第二节 one-hot 乘矩阵等于查表,第四节三种量法的 king 近邻,第六节 10 道类比题 | `gpt2_wte.npy` | 和文章一致 |

所有 demos 都依赖前面生成的文件(`article_W.npy`、`w2v_sg.model`、`gpt2_wte.npy`),要按「运行」一节的顺序跑。

依赖:`torch`、`numpy`、`gensim`(文章用 4.3.0)、`tiktoken`(文章用 0.14.0)、`safetensors`。gensim、tiktoken、safetensors 不在仓库根目录的 `requirements.txt` 里,需要另装:

```bash
pip install gensim tiktoken safetensors
```

## 运行

在 `ai-basics/1.3-embedding/` 目录下:

```bash
bash get_data.sh                          # text8(解压后 100 MB)和 gpt2.safetensors(548 MB)
python skipgram.py                        # 约 7 分钟,生成 article_W.npy
python demos/sec2_nn_embedding.py
python demos/sec5_gensim_w2v.py           # 约 7~9 分钟,生成 w2v_sg.model
python demos/sec5_cluster_diffvec.py
python demos/sec5_analogy_cases.py
python demos/sec5_eval_questions.py       # 下载 questions-words.txt,几分钟
python demos/sec5_eval_all.py             # 同上
python demos/sec6_gpt2_wte.py             # 生成 gpt2_wte.npy
python demos/sec6_gpt2_neighbors.py
python demos/sec6_gpt2_checks.py
```

### 生成的文件

| 文件 | 由谁生成 | 内容 |
| --- | --- | --- |
| `text8` | `get_data.sh` | 训练数据,100,000,000 字节 |
| `gpt2.safetensors` | `get_data.sh` | GPT-2 权重,548,105,171 字节 |
| `article_W.npy` | `skipgram.py` | 自写 skip-gram 的嵌入矩阵,21,681 × 64,约 5.5 MB |
| `w2v_sg.model` | `demos/sec5_gensim_w2v.py` | gensim 模型,约 60 MB(另有同名的 `.npy` 附属文件) |
| `gpt2_wte.npy` | `demos/sec6_gpt2_wte.py` | GPT-2 嵌入矩阵,50,257 × 768,约 154 MB |
| `x_eval3.json`、`x_eval.json` | 两个 `sec5_eval_*.py` | 类比题各类别的题数和答对数 |

这些文件都不提交到仓库。

### 预期输出的关键行

`skipgram.py`(整理时在云服务器上重跑的输出,和文章一致;生成的 `article_W.npy` 和写文章时那份逐字节相同):

```text
词表 21681 训练对 19100470 最后损失 2.148
king [('consort', 0.83), ('navarre', 0.82), ('conqueror', 0.81), ('macedon', 0.8), ('urraca', 0.79), ('prince', 0.79)]
france [('spain', 0.8), ('germany', 0.73), ('belgium', 0.73), ('paris', 0.72), ('italy', 0.72), ('portugal', 0.72)]
monday [('friday', 0.89), ('sunday', 0.73), ('april', 0.71), ('falcons', 0.71), ('weekend', 0.71), ('easter', 0.71)]
one [('four', 0.89), ('eight', 0.86), ('nine', 0.86), ('five', 0.86), ('six', 0.85), ('seven', 0.85)]
```

`demos/sec2_nn_embedding.py`:

```text
tensor([[ 0.4033,  0.8380, -0.7193],
        [ 1.5410, -0.2934, -2.1788],
        [ 0.4033,  0.8380, -0.7193]], grad_fn=<EmbeddingBackward0>)
```

`demos/sec5_eval_questions.py`:

```text
总题 19544 同批 8995 自写(文章脚本) 707 7.9 % gensim 3789 42.1 %
man king woman ['navarre', 'consort', 'pherae', 'daughter']
france paris italy ['cairo', 'prague', 'lahore', 'interred']
walk walked run ['clock', 'microphone', 'boot', 'sideline']
```

`demos/sec6_gpt2_neighbors.py` 的最后几行:

```text
' king' 'king' 0.353
' king' ' King' 0.696
' king' ' queen' 0.657
' king' ' banana' 0.256
' cat' ' dog' 0.55
' cat' ' the' 0.206
随机 token 对的余弦 均值 0.269
```

## 和文章对照

- `skipgram.py`:词表 21,681、最后损失 2.148、四个词的近邻表,全部和文章一致。第一步损失 4.1589 是另一个带日志的原始脚本打印的,`skipgram.py` 不打印每步损失。
- `sec5_gensim_w2v.py`:整理时用的 `w2v_sg.model` 是写文章时训练好的那一份,后面几个 sec5 脚本的数字因此和文章一致。gensim 用 2 个线程训练,重新训练的结果和文章不会逐位一致。整理时重训的结果见下一条。
- 整理时在同一台云服务器上重新训练了一次 gensim(417 秒,文章是 551 秒,当时还有别的任务在跑):词表 71,290,和文章一致;`one` 的 5 个近邻和文章完全相同,`good` 的第一名也是 `bad`(0.798)。其余近邻有变化:`king` 是 prince、canute、haakon、valdemar、sobieski(文章:prince、pretender、canute、haakon、queen),`paris` 是 marseille、nantes、conservatoire、montparnasse、boulogne(文章:universelle、conservatoire、marseille、nantes、rodin)。原因是上一条说的多线程训练不确定。
- `sec5_cluster_diffvec.py`:48 个词、125 / 144 = 86.8%、差向量余弦 0.35、0.38、0.52 和文章一致。文章里「随机抽 2000 组词对,平均 -0.008,标准差 0.125,99% 小于 0.29,最大 0.47」这组数,在原始脚本里没有找到对应代码;这个脚本里只有一行抽 300 组、只打印平均值的旧版本,整理时它输出 `nan`(抽到的 4 个词有重复时差向量是零向量,除以 0)。这行按规范原样保留,不能用来复现文章里的那组数。
- `sec5_analogy_cases.py`:原始脚本读的是写文章前另一次训练的 `small_W.npy`,这里改成读 `skipgram.py` 生成的 `article_W.npy`,所以「自写」那几行和文章第三节的类比表一致。gensim 部分和第五节六道题的表、`man : king :: woman` 前五名(queen 0.69、consort、sigismund、prince、princess)、`python`、`bank`、`good` 的近邻都一致。脚本还多打印了几道文章没放的题和几对相似度。
- `sec5_eval_all.py`:gensim 17,827 道题、5,083 道答对、28.5%,和文章一致。自写部分改读 `article_W.npy` 后是 707 道,和文章一致(原脚本读旧的 `small_W.npy` 时是 701 道)。
- `sec6_gpt2_neighbors.py`、`sec6_gpt2_checks.py`:余弦 0.70 / 0.66 / 0.55 / 0.35 / 0.26 / 0.21、随机基线 0.27、` Monday` ` 1999` ` Paris` ` python` 的近邻、查表和 one-hot 乘矩阵一致(`True`)、余弦和欧氏距离给出同样的 5 个近邻、点积排名不同、10 道类比 9 道首位正确(` Rome` 排第 5),全部和文章一致。` Monday` 和 ` Tuesday` 的 0.89、` 1999` 和 ` 1998` 的 0.89 来自近邻表那几行。
- 下面这些文章里的数在原始脚本里没有找到对应代码,本目录不能复现:
  - 第六节「不排除输入词时,`man→king :: woman` 第一名是 ` king`(0.74)、`big→bigger :: small` 第二名是 ` small`(0.74)」;
  - 第六节「权重文件里没有单独的 `lm_head`」;
  - 第七节参数量表(词表 × 维度的乘法);
  - 第三节 sigmoid 的几个值和第四节 (3, 4)、(5, 1) 的余弦手算,这些只出现在画图脚本里。文章里的图不在本目录,画图脚本依赖写文章时的本机路径和字体设置,没有整理进来。
