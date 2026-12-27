# 0.1 Python 环境和最小集:搭环境、读懂代码、读报错

文章:https://edgeever.jklands.com/share/ai-0-1-python-env

文章讲三件事:选一个能跑代码的环境(Colab、本机 venv、云 GPU),学深度学习最少要会的 Python,以及怎么读报错。本目录是文章里全部代码。只用 Python 标准库,不需要数据,不需要 GPU,Python 3.10 以上都能跑(文章和整理时都用 Python 3.11.5)。

## 文件

| 文件 | 对应文章 | 内容 | 需要什么 |
| --- | --- | --- | --- |
| `demos/sec1_venv.sh` | 第一节「本机搭环境的完整过程」 | 建 venv、激活、`pip list`、装 tqdm、`pip freeze`、退出 | Linux 或 macOS;装 tqdm 要联网 |
| `demos/sec2_python_basics.py` | 第二节 1~9 小节 | 值和类型、f-string、数字运算、字符串切片、列表元组字典集合、enumerate 和 zip、函数、推导式、类、import 和读写文件 | 无 |
| `demos/sec3_pitfalls.py` | 第三节坑 1、坑 2 | 变量是标签(`b = a` 不复制)、可变的默认参数 | 无 |
| `demos/sec4_err.py` | 第四节「读报错」 | 故意触发 `KeyError: 'lr'`,用来练习读 Traceback | 无 |
| `demos/sec5_speed.py` | 第五节「为什么要在意速度」 | 1000 万个整数求和:for 循环、`sum()`、推导式再 `sum` 的耗时对比 | 约 400 MB 内存 |

文章里没有单独成文件的内容:

- 第三节坑 3(除法和浮点数)和坑 4(缩进)没有新代码,坑 3 的例子在 `sec2_python_basics.py` 第 2 小节里。
- 第二节第 5 小节提到的 `IndentationError`、第四节表格里的 IndexError、ValueError、NameError、TypeError,文章只写了一行触发代码(如 `[1,2,3][5]`),没有代码块,可以在 Python 交互环境里直接敲。
- 第五节文章里的三行代码块是从 `sec5_speed.py` 里摘的,完整代码就在这个文件里。

`demos/sec4_err.py` 和写文章时的原始脚本 err.py 逐字节一致,没有加文件头注释。原因是加了注释会让行号变化,Traceback 里的 `line 6`、`line 5`、`line 2` 就和文章对不上了。其余文件的开头都写了来源和运行方法。

## 运行

在本目录(`ai-basics/0.1-python-env/`)下:

```bash
python demos/sec2_python_basics.py
python demos/sec3_pitfalls.py
python demos/sec4_err.py          # 故意报错,退出码是 1
python demos/sec5_speed.py
```

venv 演示建议在一个空目录里跑,看完删掉:

```bash
mkdir venv-try && cd venv-try
bash ../demos/sec1_venv.sh
cd .. && rm -rf venv-try
```

### 生成的文件

| 文件 | 由谁生成 | 说明 |
| --- | --- | --- |
| `hi.txt` | `sec2_python_basics.py` 第 9 小节 | 两行文字,在当前目录 |
| `demo-env/` | `sec1_venv.sh` | 虚拟环境目录,删掉就等于卸载 |

这些都不提交。

### 预期输出的关键行

`sec2_python_basics.py`(节选):

```text
0.30000000000000004 False 0.3
DEEP LEARNING ['deep', 'learning'] 13 d g deep gninrael peed
15 16
0.8444218515250481 4
```

`sec3_pitfalls.py`:

```text
[1, 2, 3, 4] True
[1, 2, 3, 4] [1, 2, 3, 4, 5]
[1, 2] [1, 2]
[1] [2]
```

`sec4_err.py` 最后一行:

```text
KeyError: 'lr'
```

`sec5_speed.py`(整理时在云服务器上的一次结果,用时和机器有关):

```text
3.11.5 True for循环 0.383s  sum() 0.062s  推导式再sum 0.333s  比值 6.2x
```

## 和文章对照

整理时在写文章用的同一台云服务器上(Python 3.11.5)逐个运行。

| 文件 | 退出码 | 对照结果 |
| --- | --- | --- |
| `sec2_python_basics.py` | 0 | 27 行输出和文章第二节 1~9 小节的输出块逐行一致,包括 `random.seed(0)` 之后的 `0.8444218515250481 4` |
| `sec3_pitfalls.py` | 0 | 和文章坑 1、坑 2 的输出逐行一致 |
| `sec4_err.py` | 1(故意报错) | 行号、`^^^^` 标记、`KeyError: 'lr'` 都和文章一致;只有 `File "..."` 里的路径不同,它显示的是你自己机器上文件所在的位置 |
| `sec5_speed.py` | 0 | 三种写法结果一致(打印 `True`)。用时是 0.383 / 0.062 / 0.333 秒,比值 6.2 倍;文章两次是 5.3 倍和 4.8 倍。耗时和机器当时忙不忙有关,量级一致(`sum()` 快约 5~6 倍) |
| `demos/sec1_venv.sh` | 0 | 整理时按规定不联网装包,跑的是去掉 `pip install tqdm` 那一行的副本。`ls demo-env` 的 5 项、`pip list` 的 `pip 23.2.1`、`setuptools 65.5.0` 和文章一致;激活前后 `which` 的变化和文章一致,具体路径因目录不同而不同。新版 pip 还会多打印两行 `[notice] A new release of pip is available`,文章里没有。`pip install tqdm` 和 `pip freeze` 没有在整理时跑,tqdm 的版本以你安装时为准 |
