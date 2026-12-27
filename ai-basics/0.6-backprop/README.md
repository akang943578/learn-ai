# 0.6 反向传播:手写一个迷你自动求导引擎

文章:https://edgeever.jklands.com/share/ai-0-6-backprop

用"旋钮机器"L = (w × x + b − y)² 手算梯度,再写一个 69 行的标量自动求导引擎 `Value`,和 PyTorch 的 autograd 对答案。所有代码都只要 CPU,几秒内跑完,不需要数据。

写这篇时的原始脚本已经找不到了,这里的代码全部来自文章正文的 ```python 代码块。

## 文件

| 文件 | 对应文章 | 内容 | 需要什么 |
| --- | --- | --- | --- |
| `engine.py` | 第六节「手写一个迷你自动求导引擎」 | 69 行的 `Value` 类:加、乘、幂、tanh、ReLU 的前向和反向,`backward()` 做拓扑排序 | 无 |
| `demos/sec2_linear_layers.py` | 第二节「为什么必须有这一步」 | 两层线性等于一层,中间加 ReLU 就不同 | 无 |
| `demos/sec4_torch_backward.py` | 第四节「把整个例子手算一遍」 | 用 PyTorch 的 `retain_grad()` 和 `backward()` 验证手算的 7 个梯度 | 无 |
| `demos/sec5_reuse.py` | 第五节 | L = x*x + x 在 x = 3 处梯度是 7,多条路径要累加 | 无 |
| `demos/sec6_run_engine.py` | 第六节「跑一下」 | 用 `engine.py` 算旋钮机器的例子,再测 L = x*x + x | `engine.py` |
| `demos/sec8_nonleaf_grad.py` | 第八节 | 访问中间量的 `.grad` 得到 None 和一条警告 | 无 |
| `demos/sec11_1_backward_twice.py` | 第十一节第 1 条 | 故意 `backward()` 两次,触发 RuntimeError | 无 |
| `demos/sec11_2_inplace.py` | 第十一节第 2 条 | 原地修改 exp 的输出,触发 RuntimeError | 无 |
| `demos/sec11_3_no_grad.py` | 第十一节第 3 条 | `torch.no_grad()` 和 `.detach()` | 无 |

没有单独做成文件的代码:

- 第六节「逐段读懂」里的 `__mul__` 是为讲解摘出来的片段(带 ①②③ 注释,还省掉了 `other` 的类型转换那一行),完整版本在 `engine.py` 里。
- 第七节(tanh 神经元、两层小网络、数值梯度检查、用引擎训练 100 步)、第九节(耗时对比)、第十节(30 层网络的梯度消失)和第二节激活函数的数值表,文章只给了结果表和图,没有给代码,所以仓库里没有对应文件。这些结果没有在整理时复现。
- 第十一节第 2 条末尾"对叶子节点原地修改也会报错"只给了报错信息,没有代码块。

## 运行

在本目录(`ai-basics/0.6-backprop/`)下运行,只需要 PyTorch:

```bash
pip install -r ../../requirements.txt
python demos/sec2_linear_layers.py
python demos/sec4_torch_backward.py
python demos/sec5_reuse.py
PYTHONPATH=. python demos/sec6_run_engine.py
python demos/sec8_nonleaf_grad.py
python demos/sec11_1_backward_twice.py   # 故意报错,退出码 1
python demos/sec11_2_inplace.py          # 故意报错,退出码 1
python demos/sec11_3_no_grad.py
```

`engine.py` 只定义 `Value` 类,直接运行没有输出。`sec6_run_engine.py` 要 `import engine`,所以要加 `PYTHONPATH=.`。

### 生成的文件

这些脚本不写任何文件。

### 预期输出的关键行

整理时在云服务器 CPU 上的实际输出:

`sec4_torch_backward.py`:

```text
前向:  z=6.0  u=7.0  e=-3.0  L=9.0
梯度:  dL/dL=1.0  dL/de=-6.0  dL/du=-6.0  dL/dz=-6.0  dL/dw=-12.0  dL/db=-6.0  dL/dx=-18.0
```

`sec5_reuse.py`:

```text
12.0 7.0
```

`sec6_run_engine.py`:

```text
6.0 7.0 -3.0 9.0
-6.0 -6.0 -6.0 -12.0 -6.0 -18.0
12.0 7.0
```

`sec2_linear_layers.py`(没有种子,每次的数不同,这是其中一次):

```text
0.43222883343696594
0.4322288930416107
0.3768497407436371
```

`sec8_nonleaf_grad.py`:stdout 打印 `None`,stderr 有一条 `UserWarning: The .grad attribute of a Tensor that is not a leaf Tensor is being accessed. ...`。

`sec11_3_no_grad.py`:

```text
False None
False
```

`sec11_1_backward_twice.py` 退出码 1,最后一行:

```text
RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of the graph are freed when you call .backward() or autograd.grad(). ...
```

`sec11_2_inplace.py` 退出码 1,最后一行:

```text
RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [2]], which is output 0 of Exp, is at version 1; expected version 0 instead. ...
```

## 和文章对照

- `sec4_torch_backward.py`、`sec5_reuse.py`、`sec11_3_no_grad.py`、`sec8_nonleaf_grad.py`、两个报错脚本:和文章一致。文章第四节的代码块里没有 print,输出块是另外打印的;文件末尾两行 print 是整理时补的,只为按文章的格式打印。
- `sec6_run_engine.py`:数值和文章一致。文章输出块每行前面有"前向""梯度"和 z、u、e 这些标签,文章代码块里的 print 不带标签,所以实际输出只有数字。最后一行 `12.0 7.0` 对应正文"L = 12.0,`x.grad` = 7.0"。
- `sec2_linear_layers.py`:文章代码没有设随机种子,文章里的 -0.6427、-0.6427、-0.4626 无法复现。现象一致:前两个数相等(只差 float32 的末几位,两种乘法顺序的舍入不同),第三个数不同。
- `sec8_nonleaf_grad.py`:文章片段没有定义 w、x、b,整理时按第四节补成 w = 3、x = 2、b = 1。
- `sec11_3_no_grad.py`:文章片段没有定义 x,整理时用同一节第 2 条的 `x = torch.tensor([1., 2.], requires_grad=True)`。
- 文章第七、九、十节和第二节激活函数数值表的结果,文章没有附代码,原始脚本也找不到,整理时没有复现。
