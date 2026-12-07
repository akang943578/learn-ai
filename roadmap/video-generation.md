# 视频生成模型学习路线图(从基础开始)

起点:会写代码,深度学习的数学和概念基础需要重新打牢。
终点:能读懂并自己实现一个小型视频扩散模型,能看懂 Wan、HunyuanVideo、CogVideoX 等模型的技术报告。

总时长估算:约 9 到 10 个月,每周约 8 小时。这是估算,按自己进度调整。
资源名称和链接请以官网为准,除 MIT 6.S184 外我没有逐个核对最新状态。

## 总原则

1. 每学一个概念,先关掉资料,自己写一遍或推一遍。
2. 数学和编程并行,不要先花几个月只学数学。
3. 每个阶段有"完成标准",达不到就不进入下一阶段。
4. 每周节奏:2 次学新内容,1 次从零复写,1 次复习和自测。
5. 每个阶段结束时,重做摸底的 6 道题(见文末)。

## 阶段总览

| 阶段 | 内容 | 时间 |
|---|---|---|
| 0 | Python、NumPy、PyTorch 张量基础 | 2 周 |
| 1 | 数学:线性代数、微积分、概率 | 与阶段 0 到 2 并行,共 8 周 |
| 2 | 深度学习基础:从零写网络和反向传播 | 6 周 |
| 3 | CNN、优化、正则化 | 4 周 |
| 4 | Transformer | 4 周 |
| 5 | 生成模型:VAE、扩散、flow matching | 8 周 |
| 6 | 视频生成 | 6 周以上 |

## 阶段 0:张量和 PyTorch 基础(2 周)

目标:熟练操作张量,不再被形状困扰。

- 内容:张量的创建、索引、切片、广播、`reshape`、`permute`、`@`、`einsum`。
- 资料:《Deep Learning for Coders》第 4 章和第 17 章前半部分(你已读过,这次动手做);PyTorch 官方 Tutorials 里的 Tensors 部分。
- 练习:不用循环,实现矩阵乘法、softmax、均值方差归一化。
- 完成标准:任意给出两个张量形状,能说出广播结果或报错原因。

## 阶段 1:数学(8 周,与其他阶段并行)

只学扩散模型和 Transformer 用得到的部分。

### 1A 线性代数(2 周)
- 内容:向量、点积、矩阵乘法的含义、线性变换、矩阵转置、范数。
- 资料:3Blue1Brown "Essence of Linear Algebra"。
- 完成标准:能解释"矩阵乘法是线性变换的复合",能手算小矩阵相乘。

### 1B 微积分(3 周)
- 内容:导数、偏导数、链式法则、梯度、梯度下降。
- 资料:3Blue1Brown "Essence of Calculus";《The Matrix Calculus You Need For Deep Learning》;Khan Academy 微积分;3Blue1Brown 神经网络系列。
- 练习:手算一个两层网络的梯度,再用 PyTorch 的 `autograd` 对照。
- 完成标准:能回答摸底第 1、2 题。

### 1C 概率(3 周)
- 内容:随机变量、期望、方差、高斯分布、条件概率、联合分布与边缘分布、贝叶斯公式、KL 散度。
- 资料:StatQuest(轻量),或《Mathematics for Machine Learning》的概率章节(较系统),或 Harvard Stat 110(最深,选修)。
- 练习:用代码采样高斯分布,验证 `aX+b` 的均值和方差。
- 完成标准:能回答摸底第 5 题,能解释 KL 散度衡量什么。

## 阶段 2:深度学习基础(6 周)

目标:不看资料,从零写出完整的训练代码。

1. 手写线性回归和逻辑回归,不用 `nn.Module`。
2. 手写两层神经网络,手写反向传播(第 17 章的做法),在 MNIST 上训练。
3. 用 `nn.Module` 重写,加验证集和学习率调度。
4. 看 Karpathy 的 micrograd,边看边写,做一个自己的自动求导引擎。
5. 看 Karpathy 的 makemore 前几讲,理解语言模型、初始化、批归一化。

资料:Karpathy "Neural Networks: Zero to Hero";fast.ai Part 1 第 3 和第 5 讲;《Dive into Deep Learning》(d2l.ai)。

完成标准:
- 能回答摸底的第 1、2、3、4、6 题。
- 能不看资料写出手写反向传播的两层网络。

## 阶段 3:CNN、优化和正则化(4 周)

- 内容:卷积、池化、残差连接、批归一化、SGD、动量、Adam、权重衰减、dropout、数据增强。
- 资料:这本书的第 13、14、16 章,这次配合代码实验;d2l.ai 对应章节。
- 练习:从零写一个小 ResNet,在 CIFAR-10 上训练,对比有无残差连接、有无批归一化。
- 完成标准:能向别人解释每个组件为什么有用,并能在代码里改动它。

## 阶段 4:Transformer(4 周)

- 内容:自注意力、位置编码、多头注意力、层归一化、GPT 结构。
- 资料:Karpathy "Let's build GPT"(及 nanoGPT);fast.ai Part 2 第 24 讲(可选)。
- 练习:从零写一个字符级 GPT,在小文本上训练出能生成文字的模型。
- 完成标准:能不看资料写出多头自注意力,能解释注意力矩阵的形状。

## 阶段 5:生成模型(8 周)

### 5A VAE(2 周)
- 内容:自编码器、变分自编码器、潜空间、重参数化、ELBO。
- 资料:Lilian Weng 的博客关于自编码器的文章;MIT 6.S184 第 4 讲的 VAE 部分;PyTorch 官方 VAE 示例。
- 练习:在 MNIST 上训练 VAE,可视化潜空间。

### 5B 扩散和 flow matching(6 周)
- 资料:MIT 6.S184(2026 版),`https://diffusion.csail.mit.edu/2026/index.html`。
  - 讲义:`https://diffusion.csail.mit.edu/2026/docs/lecture_notes.pdf`
  - 实验:`https://github.com/eje24/iap-diffusion-labs/tree/2026`
- 学法:读讲义,看视频,做实验,每讲写一页总结。
- 补充:Lilian Weng "What are Diffusion Models?";Hugging Face `diffusers` 的文档和 Diffusion Models 课程。
- 完成标准:做完 3 个实验,自己训练出一个小的潜空间扩散模型,能解释 flow matching 的训练目标和 CFG。

## 阶段 6:视频生成(6 周以上)

1. 读 Lilian Weng 的 "Diffusion Models for Video Generation"。
2. 读 DiT 论文(arXiv 2212.09748)。
3. 读 CogVideoX、HunyuanVideo、Wan、LTX-Video 的技术报告,重点看:视频 VAE 的时间压缩、时空 token 的组织方式、文本和图像条件、长视频训练。
4. 用 `diffusers` 或 ComfyUI 跑一个开源视频模型,读它的 pipeline 源码。
5. 综合项目:在 Moving MNIST 这类小数据集上,自己写一个小型视频 VAE 加小型 DiT,训练并采样。

完成标准:能画出一个主流视频生成模型的整体流程图,并解释每个模块的作用。

## 硬件

- 阶段 0 到 4 用免费的 Colab 就够。
- 阶段 5 和 6 的实验,有 GPU 更方便。没有的话,可以按小时租云 GPU。

## 摸底题(每阶段结束时重做)

1. 梯度是什么?为什么沿着梯度的反方向走,损失会下降?
2. 链式法则在反向传播里怎么用?举一个两层网络的例子。
3. 为什么权重初始化的尺度会影响训练?
4. 什么是过拟合?怎么发现?
5. 均值 0、方差 1 的高斯随机变量,乘以 3 再加 2,均值和方差各是多少?
6. `[64,128]` 和 `[128,10]` 的矩阵相乘,输出形状是什么?每个输出元素怎么算?

## 进度记录

| 阶段 | 开始日期 | 完成日期 | 摸底题得分 | 备注 |
|---|---|---|---|---|
| 0 | | | | |
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |
| 5 | | | | |
| 6 | | | | |
