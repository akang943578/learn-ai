# AI 基础 3.1★ · 自编码器与 VAE

同一个二维 MNIST VAE，从测试图的编码中心重建，从标准正态分布生成。网络不接收标签。测试标签只给散点图着色。

## 运行

在本目录执行。实测 Python 3.11.5、PyTorch 2.13.0（CPU）、NumPy 1.24.3、matplotlib 3.7.2。需安装 Noto Sans CJK JP 字体（Ubuntu 对应 `fonts-noto-cjk`）。

```bash
python -m pip install torch numpy matplotlib
python train.py --data mnist.npz --images images
```

脚本首次下载 [Keras MNIST 数据](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz)，检查 SHA-256；再次运行或离线时用 `--data` 指向已有的同一文件。使用原版划分：训练集前 12,000 张、测试集前 1,000 张；每轮随机打乱训练图。重建项对 784 像素求和，KL 对两维求和，再对图像取平均。所有测试轮次共用一份固定噪声，每张图一次采样。训练种子 31，评估采样种子 99，生成种子 7；其他环境下浮点结果可能不同。

`output.txt` 是实际标准输出。`train.py` 运行后调用 `figures.py` 绘制流程 `routes.png`、样本 `digits.png`、潜空间 `latent.png`；绘图函数检查文字边界和相互重叠。数字图是解码器给出的像素均值，没有逐像素抽样。不同分辨率环境建议另外人工检查图中文字与图形。
