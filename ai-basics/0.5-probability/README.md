# 0.5 概率与信息论:从期望、方差到交叉熵、KL 散度和困惑度

文章:https://edgeever.jklands.com/share/ai-0-5-probability

文章从期望、方差、高斯分布讲到对数、熵、交叉熵、KL 散度、最大似然和困惑度,每个概念先手算再用代码验证。这个目录收的是文章正文里的全部 Python 代码块。写文章时在一台没有 GPU 的云服务器(2 核 ARM CPU,约 11 GB 内存)上用 PyTorch 2.13(CPU)运行。

写文章时没有留下单独的计算脚本,所以代码只来自文章正文的代码块。文章里的图和图上的数字(例如方差手算图、高斯曲线、68-95-99.7 那张表、规则 1 和规则 2 的大样本表、输出方差随 n 变化的表、熵和困惑度的图)没有对应的代码块,这里不收。

## 文件

都在 `demos/` 里,不需要数据,也不需要 GPU。

| 文件 | 对应文章 | 做什么 |
| --- | --- | --- |
| `demos/sec2_variance.py` | 二、「方差:一堆数有多分散」 | 2、4、4、4、5、5、7、9 的均值、方差、标准差 |
| `demos/sec2_law_of_large_numbers.py` | 二、「大数定律」 | 掷骰子 60、6000、600000 次的均值和方差 |
| `demos/sec5_scale_by_sqrt_n.py` | 五、「层层叠加会爆炸」 | 一层线性层不缩放和除以 √n 后的输出方差 |
| `demos/sec6_log_sum.py` | 六、「为什么概率里一定要用对数」 | 200 个 0.1 直接连乘和取对数相加 |
| `demos/sec8_one_hot.py` | 八、「one-hot(独热)」 | `F.one_hot` 示例 |
| `demos/sec8_one_hot_ce.py` | 八、「它怎么让交叉熵只剩一项」 | one-hot 乘 ln q 后只剩正确答案一项 |
| `demos/sec8_cross_entropy.py` | 八、「完整流程:从打分到损失」「真实分布不是 one-hot 的情况」 | softmax、-ln q[0]、`F.cross_entropy`(编号目标和概率目标) |
| `demos/sec9_kl.py` | 九、「手算一个完整例子」 | 手写 KL 公式和 `F.kl_div` 对照 |
| `demos/sec12_pitfalls.py` | 十二、坑 1 和坑 2 | log(0)、先 softmax 再 log、`log_softmax` |

## 运行

在本目录(`ai-basics/0.5-probability/`)下运行:

```bash
pip install -r ../../requirements.txt
python demos/sec2_variance.py
python demos/sec2_law_of_large_numbers.py
python demos/sec5_scale_by_sqrt_n.py
python demos/sec6_log_sum.py
python demos/sec8_one_hot.py
python demos/sec8_one_hot_ce.py
python demos/sec8_cross_entropy.py
python demos/sec9_kl.py
python demos/sec12_pitfalls.py
```

每个文件在 CPU 上几秒内跑完,不生成任何文件。

## 预期输出的关键行

下面是整理时在云服务器 CPU 上的实际输出。

`sec2_variance.py`:

```text
5.0 4.0 2.0
```

`sec2_law_of_large_numbers.py`(没有固定种子,每次不同):

```text
tensor(3.4000) tensor(2.4400)
tensor(3.5263) tensor(2.9546)
tensor(3.4994) tensor(2.9175)
```

`sec5_scale_by_sqrt_n.py`(没有固定种子,每次略有不同):

```text
tensor(1000.2532)
tensor(1.0003)
```

`sec6_log_sum.py`:

```text
tensor(0.)
tensor(-460.5171)
```

`sec8_one_hot.py`:

```text
tensor([[1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 1, 0, 0]])
```

`sec8_one_hot_ce.py`:

```text
[-0.4493130147457123, -0.0, -0.0, -0.0]
0.4493130147457123 0.4493130019638002
```

`sec8_cross_entropy.py`:

```text
[0.6590011715888977, 0.24243298172950745, 0.09856589138507843]
0.4170299666528373
0.4170299470424652
tensor(0.9070)
tensor(0.9070)
```

`sec9_kl.py`:

```text
0.022730235010385513
0.022730201482772827
```

`sec12_pitfalls.py`:

```text
tensor(-inf)
tensor([1., 0., 0.])
tensor([0., -inf, -inf])
tensor([    0., -1000., -2000.])
```

## 和文章对照

文章里的输出块大多是把数字四舍五入、加上中文标签后排成的表,不是 `print` 的原样输出。下面按数值对照。

| 文件 | 结果 | 说明 |
| --- | --- | --- |
| `sec2_variance.py` | 一致 | 文章 `5.0 4.0 2.0`,逐字相同 |
| `sec2_law_of_large_numbers.py` | 不一致(随机) | 文章没有给随机种子,片段里的 `n` 也没定义,这里用循环依次取 60、6000、600000。文章 n=60 是均值 3.6333、方差 3.0656,整理时是 3.4000、2.4400;n=600000 时两边都接近理论值 3.5 和 2.9167(文章 3.5035、2.9168,整理时 3.4994、2.9175) |
| `sec5_scale_by_sqrt_n.py` | 接近(随机) | 文章不缩放 1002.997、除以 √n 0.9986,整理时 1000.2532、1.0003,都约等于 n 和 1。文章输出块里的「输入方差」和「十层的方差」两行不是这段代码打印的,文章没有给那部分代码 |
| `sec6_log_sum.py` | 一致 | 连乘 0.0,取对数相加 -460.517 |
| `sec8_one_hot.py` | 一致 | 逐字相同 |
| `sec8_one_hot_ce.py` | 一致 | 文章四舍五入到 0.4493 |
| `sec8_cross_entropy.py` | 一致 | 文章 q = [0.659, 0.2424, 0.0986]、0.41703、0.41703、0.90703、0.90703 |
| `sec9_kl.py` | 一致 | 文章四舍五入到 0.02273 |
| `sec12_pitfalls.py` | 一致 | 和文章代码注释里的值相同。文章是交互式写法,脚本里给每个表达式外面套了 `print()` |

文章十二节坑 3 的表(传 logits 损失 0.4170,传 softmax 后的概率损失 0.8021)没有对应代码块,这里不收。
