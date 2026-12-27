# 0.2 张量:形状、广播、einsum、softmax 和归一化

文章:https://edgeever.jklands.com/share/ai-0-2-tensors

这一篇讲怎么不写循环:把整批数据当成一个整体(张量)来运算。内容包括形状、`reshape`/`permute`、广播、矩阵乘法和 `einsum`、softmax 和归一化,以及几个会悄悄改坏数据的陷阱。所有代码只用 CPU,几秒钟就跑完,不需要数据,也不需要 GPU。

## 文件

这一篇没有找到写文章时的原始脚本,所有文件都来自文章正文里的 python 代码块。同一节里接连出现的几个代码块合成一个文件,只补了 `import`。

| 文件 | 对应文章 | 内容 | 需要什么 |
| --- | --- | --- | --- |
| `demos/sec1_tensor_basics.py` | 第一节 | 创建张量、`shape`/`dtype`/`ndim`/`numel`、数据类型、索引与切片 | 无 |
| `demos/sec2_shapes.py` | 第二节 | `reshape`、`.T` 和 `permute`、图片张量的变形、沿某一维求和和 `keepdim` | 无 |
| `demos/sec3_broadcast.py` | 第三节 | 广播的几个例子,最后一行故意演示 (2,3) + (2,) 的报错 | 无 |
| `demos/sec4_matmul_einsum.py` | 第四节 | `A @ B`、三重循环 `mm_loop`、广播再求和、`einsum` 的几种写法、批量注意力分数 | 无 |
| `demos/sec5_1_softmax.py` | 5.1 | softmax 的计算、两个性质、按行 softmax、直接写公式出 nan、先减最大值 | 无 |
| `demos/sec5_2_normalize.py` | 5.2 | 身高体重的标准化和最小最大缩放、用广播标准化 (1000,3) 的数据 | 无 |
| `demos/sec7_traps.py` | 第七节 1~3 | 切片是视图、`from_numpy` 共享内存、`view` 遇到不连续张量报错 | numpy |

文章里还有一些数字只出现在图、表格或正文里,没有对应的代码块,所以仓库里没有它们的代码(规范不允许另写):第一节的维度示意图、5.1 的 `[-1, 0, 3]` 对比、exp 溢出临界点 88.72、softmax 和 sigmoid 的 5 个点、温度表,5.2 的标准化前后对比表和直方图、年龄收入的距离、梯度下降对比实验,第三节 (4,1,5) + (3,1) 的形状,LayerNorm 的核对,第六节的速度对比,第七节第 5 条的 `torch.cuda.is_available()`。

## 运行

在本目录(`ai-basics/0.2-tensors/`)下运行:

```bash
pip install -r ../../requirements.txt
python demos/sec1_tensor_basics.py
python demos/sec2_shapes.py
python demos/sec3_broadcast.py        # 最后一行故意报错,退出码 1
python demos/sec4_matmul_einsum.py
python demos/sec5_1_softmax.py
python demos/sec5_2_normalize.py
python demos/sec7_traps.py            # 最后一行故意报错,退出码 1
```

每个文件在 2 核 CPU 上都在几秒内跑完。

### 生成的文件

这些脚本只打印到屏幕,不生成任何文件。

### 预期输出的关键行

整理时在云服务器 CPU 上实测(Python 3.11.5,torch 2.13.0,numpy 1.24.3),下面的行原样摘自运行输出,和文章一致:

`sec1_tensor_basics.py` 的随机数(`torch.manual_seed(0)`):

```text
tensor([[ 1.5410, -0.2934, -2.1788],
        [ 0.5684, -1.0845, -1.3986]])
```

`sec3_broadcast.py` 的最后一行:

```text
RuntimeError: The size of tensor a (3) must match the size of tensor b (2) at non-singleton dimension 1
```

`sec4_matmul_einsum.py`:

```text
torch.Size([2, 4]) tensor([[20., 23., 26., 29.],
        [56., 68., 80., 92.]])
True
True
True
```

`sec5_1_softmax.py` 的 nan 和减最大值之后的结果:

```text
tensor([[0.0900, 0.2447, 0.6652],
        [   nan,    nan,    nan]])
tensor([[0.0900, 0.2447, 0.6652],
        [0.3333, 0.3333, 0.3333]]) tensor([1., 1.])
True
```

`sec7_traps.py`:

```text
tensor([ 0, -1,  2,  3])
tensor([ 0, -1,  2,  3]) tensor([ 7, -1,  2,  3])
[99  1  2] tensor([99,  1,  2])
True False
```

## 和文章对照

| 文件 | 退出码 | 对照结果 |
| --- | --- | --- |
| `sec1_tensor_basics.py` | 0 | 四段输出和文章逐字一致 |
| `sec2_shapes.py` | 0 | 四段输出和文章逐字一致 |
| `sec3_broadcast.py` | 1(故意报错) | 输出一致。文章只摘了报错的最后一行,写成 `RuntimeError The size ...`(少了冒号,没贴 Traceback);实际报错是 `RuntimeError: The size ...`,措辞相同 |
| `sec4_matmul_einsum.py` | 0 | 输出和文章逐字一致。`Q`、`K` 没设随机种子,但只打印形状和 `True`,不受影响 |
| `sec5_1_softmax.py` | 0 | 数值一致,有两处是文章改写了打印格式,见下 |
| `sec5_2_normalize.py` | 0 | 第一段一致,第二段数值不同,见下 |
| `sec7_traps.py` | 1(故意报错) | 输出一致。文章把 `view` 的报错截在 `(at least one dimension sp`,实际是完整的一句,后面还有 `Use .reshape(...) instead.` |

`sec5_1_softmax.py` 和文章的差别:

- 第一段代码打印的是 `tensor([7.3891, 2.7183, 1.1052]) tensor(11.2125)` 和 `tensor([0.6590, 0.2424, 0.0986])`。文章的输出块把它改写成了 `exp: [7.3891, 2.7183, 1.1052]   总和: 11.2125` 和 `概率: [0.659, 0.2424, 0.0986]   加起来: 1.0`。数值相同,只是格式不同。
- `torch.softmax(z*10, 0)` 实际打印 `tensor([9.9995e-01, 4.5398e-05, 5.6025e-09])`。文章写的是 `tensor([1.0000, 0.0000, 0.0000])   (四舍五入后)`,也就是文章自己做了四舍五入。

`sec5_2_normalize.py` 和文章的差别:

- 第一段打印 `tensor([170.,  68.]) tensor([15.8114, 19.8746])`,和文章正文里的均值、标准差一致。`Xs`、`Xm` 在代码块里只计算不打印,文章表格里的数没有对应的输出。
- 第二段用 `torch.randn` 造数据,文章的代码块没有设随机种子,所以每次运行的数都不同。整理时一次运行的结果是 `tensor([-3.1585e-02,  4.8927e+00, -5.0382e+01]) tensor([ 0.9962,  9.9384, 95.2950])` 和 `tensor([ 3.8147e-09,  3.0518e-08, -3.3379e-08]) tensor([1., 1., 1.])`,文章是 `tensor([-7.1344e-03,  4.9848e+00, -5.0279e+01]) tensor([ 0.9915, 10.0393, 99.8432])`。两者都是均值接近 (0, 5, -50)、标准差接近 (1, 10, 100),标准化后均值在 1e-08 量级、标准差为 1,结论相同。
