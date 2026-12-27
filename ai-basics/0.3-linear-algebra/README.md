# 0.3 线性代数:向量、矩阵乘法和神经网络的一层

文章:https://edgeever.jklands.com/share/ai-0-3-linear-algebra

用很小的向量和矩阵演示长度、点积、余弦相似度、矩阵乘法的两种读法、"线性"的两条规则、转置、行列式、逆矩阵,最后落到神经网络的一层 `Y = X @ W + b` 和激活函数的作用。所有代码都只用 CPU,几秒内跑完,不需要数据。

写这篇文章时没有留下单独的原始脚本,这里的代码全部来自文章正文的 ```python 代码块。

## 文件

全部放在 `demos/`,不需要任何输入文件。

| 文件 | 对应文章 | 内容 |
| --- | --- | --- |
| `sec2_vectors.py` | 第二节 | 向量加法、数乘、减法 |
| `sec3_norm.py` | 第三节 | L2、L1、最大范数,单位向量,两点距离 |
| `sec4_dot.py` | 第四节 | 点积的三种写法;a = (3, 1)、b = (1, 2) 的夹角 |
| `sec5_cosine.py` | 第五节 | 玩具词向量"猫""狗"的点积,猫放大 10 倍后的点积 |
| `sec6_matrix_columns.py` | 第六节 | A 乘两个基向量,等于 A 的两列 |
| `sec7_matvec.py` | 第七节 | A @ w 的行视角和列视角 |
| `sec8_linear.py` | 第八节 | 矩阵乘法满足两条线性规则;加偏置后不再满足 |
| `sec9_matmul.py` | 第九节「手算」 | M @ N、N @ M、M * N,结合律 |
| `sec10_1_transpose.py` | 第十节「转置」到「向量的转置」 | 转置的形状和位置、方阵翻折、`X.T @ X` 对称、列向量与行向量、一维张量 `.T` 的警告 |
| `sec10_1_product_transpose.py` | 第十节「乘积的转置」 | `(M@N).T == N.T@M.T`,`M.T @ N.T` 报错 |
| `sec10_1_transpose_dl.py` | 第十节「高维张量」「它在深度学习里用在哪」「一个陷阱」 | 只交换最后两维、`nn.Linear` 的权重转置、`Q @ K.T`、转置共享内存 |
| `sec10_2_det.py` | 第十节「行列式」的「先用一个例子看懂」「三维」 | 2×2 和 3×3 行列式、秩 |
| `sec10_3_inverse.py` | 第十节「逆矩阵」 | A 的逆;奇异矩阵求逆报错 |
| `sec11_layer.py` | 第十一节 | `X @ W + b` 的形状,`nn.Linear` 内部等价于 `X @ weight.T + bias` |
| `sec12_relu.py` | 第十二节 | 两层之间加 ReLU 后不能再合并成一层 |
| `sec13_pitfalls.py` | 第十三节代码块前三行 | 一维向量 `@`、外积形状,两个 (2, 3) 矩阵相乘报错 |
| `sec13_mul_vs_matmul.py` | 第十三节代码块最后一行 | `*` 和 `@` 的结果对比 |

文章里只给了结果、没有给代码块的部分没有做成文件,包括:第四节"五种情形"的点积表、第五节两两余弦相似度的热力图、第六节旋转 30° 的长度、第十节行列式的几张表(八种变换、圆的面积、ε 与逆矩阵、解方程、几条性质、200 维的 `slogdet`)、第十一节 4096×4096 层的参数个数、第十二节 `x @ W1 @ W2` 和 `x @ (W1 @ W2)` 相等的那次实测。整理规范不允许自己补写这些代码。

### 合并时补的变量

文章的代码块之间共用变量,单独运行需要补上。补的都是正文写明的值,每个文件头里也写了:

- `sec4_dot.py`、`sec7_matvec.py`、`sec8_linear.py`、`sec10_3_inverse.py`、`sec13_mul_vs_matmul.py` 补了前面小节定义的 `a`、`b`、`A`、`w`、`M`。
- `sec5_cosine.py` 补了 `Et`:按第五节表格建的四个玩具词向量。
- `sec10_3_inverse.py` 补了 `Sing = [[1, 2], [2, 4]]`,就是「行列式等于 0」那一小节的矩阵 S。
- `sec12_relu.py` 补了 `xx`、`W1`、`W2`。W1、W2 的形状 (3, 5)、(5, 2) 是正文写的;`xx` 的样本数文章没写,取了 4 个样本。
- 第十三节的代码块中间有一行故意报错,报错后最后一行不会执行,所以拆成了 `sec13_pitfalls.py` 和 `sec13_mul_vs_matmul.py` 两个文件。

## 运行

在本目录(`ai-basics/0.3-linear-algebra/`)下:

```bash
pip install -r ../../requirements.txt
python demos/sec2_vectors.py
for f in demos/*.py; do echo "== $f"; python "$f"; done
```

`sec10_1_product_transpose.py`、`sec10_3_inverse.py`、`sec13_pitfalls.py` 的最后一行是文章故意演示的报错,运行结果是一段 Traceback,退出码 1,这是正常的。`sec10_1_transpose.py` 会在标准错误里打印一条 `UserWarning`,也是文章要演示的。

运行不生成任何文件。

### 预期输出的关键行

整理时在云服务器 CPU 上(Python 3.11,torch 2.13.0)的实际输出:

```text
== demos/sec4_dot.py
手算 32 x@y 32.0 (x*y).sum() 32.0
cos 0.7071067690849304 角度 45.00000098057549
== demos/sec9_matmul.py
M@N [[19.0, 22.0], [43.0, 50.0]] N@M [[23.0, 34.0], [31.0, 46.0]] MN==NM False
M*N 逐元素 [[5.0, 12.0], [21.0, 32.0]]
True
== demos/sec10_2_det.py
5 5.0
24.0
0.9999990463256836
0.0 2
== demos/sec10_3_inverse.py
[[0.5, -0.5], [0.0, 1.0]] [[1.0, 0.0], [0.0, 1.0]]
torch._C._LinAlgError: linalg.inv: The diagonal element 2 is zero, the inversion could not be completed because the input matrix is singular.
== demos/sec11_layer.py
X (4, 3) W (3, 2) b (2,) Y (4, 2)
(2, 3) (2,)
True
```

## 和文章对照

17 个文件全部在云服务器 CPU 上运行过。除下面几条,输出和文章紧跟代码的输出块逐字一致。

- `sec5_cosine.py`:实际打印 `点积 1.3849999904632568  猫放大10倍后: 13.84999942779541`,文章写的是 `1.385` 和 `13.85`。两者是同一个 float32 数,差别只在打印位数,文章贴输出时做了取整。
- `sec10_3_inverse.py`:数值和文章一致。文章输出里的 `A@A逆 =` 标签和中间的空格是贴文章时加的,代码本身不打印这个标签。报错信息文章截到了 `could not be completed`,实际还有后半句 `because the input matrix is singular.`,类名实际显示为 `torch._C._LinAlgError`。
- `sec13_pitfalls.py`、`sec13_mul_vs_matmul.py`:数值和文章一致。文章输出里两组结果之间是两个空格,实际 `print` 用一个空格分隔;文章的 `RuntimeError mat1 ...` 实际是 `RuntimeError: mat1 ...`。这些都是贴文章时的排版。
- `sec10_1_transpose.py`:`UserWarning` 实际全文比文章长,文章用 `...` 截掉了后半句和 PyTorch 源码位置。
- `sec10_1_transpose_dl.py`、`sec11_layer.py`、`sec12_relu.py`:用了没设种子的随机数,但打印的只有形状和 True/False,每次运行结果都和文章一样。`sec12_relu.py` 理论上可能因为随机出的 `xx @ W1` 恰好全是正数而打印 True,概率极小,整理时运行打印的是 False,和文章一致。
