# 2.3 CLIP:图文对齐

文章:https://edgeever.jklands.com/share/ai-2-3-clip

全篇用同一组图片(长颈鹿、CIFAR-10 的猫狗汽车、熊猫、苹果)和描述它们的英文句子当例子。第一节看固定类别分类器认不出类别表以外的东西,再看 CLIP 两个编码器和投影矩阵的形状;第二节手算 3×3 的对比损失和温度,然后手写对比损失训练一个只有两个投影矩阵的玩具 CLIP;第三节下载 OpenAI 训练好的 CLIP(openai/clip-vit-base-patch32),在 CIFAR-10 测试集前 1000 张上做零样本分类、以文搜图,再看数猫和苹果贴字两个例子。所有脚本都在云服务器 CPU(2 核 ARM,约 11 GB 内存,没有 GPU)上跑过,不需要 GPU。

## 文件

| 文件 | 内容 | 对应文章 | 需要什么 |
| --- | --- | --- | --- |
| `giraffe.jpg` | 长颈鹿照片(Giles Laurent 摄,Wikimedia Commons,CC BY-SA 4.0,960 像素宽缩略图) | 开头、1.1、1.3 | |
| `fixed_class.py` | ImageNet 预训练 ResNet-18(torchvision)对一张图的前 3 名;检查 1000 类里有没有 giraffe | 开头、1.1 | CPU 几秒;首次下载约 45 MB 权重 |
| `shapes.py` | CLIP ViT-B/32 两个编码器、两个投影矩阵的形状,两句话的余弦相似度,参数量 | 1.3 | CPU 十几秒;首次下载约 600 MB 模型 |
| `hand2.py` | 3×3 相似度表在温度 1 时每行、每列的 softmax 和损失,逐步打印 | 2.2 | 几毫秒 |
| `grad.py` | 对比损失对 3×3 每格相似度的负梯度 | 2.2 | 几秒 |
| `hand.py` | 同一张 3×3 表在温度 1、0.5、0.1、0.07、0.01 下的概率和总损失 | 2.3 | 几秒 |
| `bound.py` | 由单个余弦范围推出的单行损失下界(N=3、32、32768),不是整批可达的最小值 | 2.3 | 几毫秒 |
| `toy.py` | 手写对比损失,训练玩具 CLIP(只训两个投影矩阵和温度);参数 `N 噪声 [温度] [末次迭代编号]`,温度 0 表示可学习、从 0.07 起。编号从 0 起且含末次 | 2.3~2.5 | CPU 每组约 16 秒 |
| `clip_zeroshot.py` | 零样本分类(一张猫、CIFAR-10 前 1000 张、三种句子写法、每类准确率)、熊猫和苹果、以文搜图、数数、印刷攻击;写 `clip_out.json`、`search.npz`、`data/apple_ipod.jpg` | 第三节 | CPU 约 6 分钟;要先下载 CIFAR-10 测试集和三张图(见下) |
| `data/panda.jpg`、`data/apple.jpg`、`data/cats.jpg` | 熊猫(Wikimedia Commons「File:Grosser Panda.JPG」)、红苹果(「File:Red Apple.jpg」)、两只猫(COCO val2017 #39769) | 3.3、3.5 | |
| `fig/p_map.py` | 开头的全篇路线图 | 开头 | matplotlib |
| `fig/f_s1.py` | 图 s1_giraffe、s1_space、s1_two_towers | 第一节 | `giraffe.jpg` |
| `fig/f_s2.py` | 图 s2_matrix(训练前后相似度)、s2_batch(N=8 和 N=64) | 2.4、2.5 | 先跑 `toy.py 32 1` 生成 `toy_mat_N32_noise1.pt` |
| `fig/f_new.py` | 图 s1_proj(1.3 手算的投影和余弦)、s2_pairs(2.1)、s2_loss(2.2)、s2_temp(2.3)、s2_toy(2.4)、s3_flow(3.1) | 1.3、2.1~2.4、3.1 | s3_flow 读 `clip_zeroshot.out` |
| `fig/f_onecat.py`、`fig/f_search.py`、`fig/f_ipod.py` | 图 s3_onecat、s3_panda、s3_search、s3_ipod | 第三节 | 先跑 `clip_zeroshot.py` |
| `fig/base.py`、`fig/chk.py` | 画图的公共样式和文字重叠检查 | | |
| `*.out` | 文章用的那次运行的原始输出 | | |

`toy.py` 各次运行和输出文件的对应:

| 命令 | 输出 | 对应文章 |
| --- | --- | --- |
| `python toy.py 32 1` | `toy_N32.out` | 2.4 |
| `python toy.py 32 1 1.0` | `toy_N32_T1.out` | 2.3,固定温度 1 |
| `python toy.py 32 2`、`python toy.py 32 2 1.0` | `toy_N32_noise2.out`、`toy_N32_noise2_T1.out` | 2.3,噪声 2 时可学习温度和固定温度 1 |
| `python toy.py 8 2` | `toy_N8_noise2.out` | 2.5 |
| `python toy.py 8 2 0 4000` | `toy_N8_noise2_4000.out` | 2.5,与 N=64 处理的训练总量接近,更新次数不同 |
| `python toy.py 64 2` | `toy_N64_noise2.out` | 2.5 |

## 运行

在本目录(`ai-basics/2.3-clip`)下:

```bash
pip install -r ../../requirements.txt
# 第一节
python fixed_class.py giraffe.jpg > fixed_class.out
python shapes.py giraffe.jpg > shapes.out
# 第二节
python hand2.py > hand2.out
python grad.py > grad.out
python hand.py > hand.out
python bound.py > bound.out
python toy.py 32 1 > toy_N32.out
python toy.py 8 2 > toy_N8_noise2.out
python toy.py 8 2 0 4000 > toy_N8_noise2_4000.out
python toy.py 64 2 > toy_N64_noise2.out
# 第三节:先下载 CIFAR-10 测试集
cd data
curl -LO https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
tar xzf cifar-10-python.tar.gz
cd ..
python clip_zeroshot.py > clip_zeroshot.out
# 画图
cd fig
python p_map.py && python f_s1.py && python f_s2.py
python f_onecat.py && python f_search.py && python f_ipod.py
python f_new.py
```

三张图片已在 `data/` 里。要重新下载:

```bash
cd data
curl -L -o cats.jpg http://images.cocodataset.org/val2017/000000039769.jpg
curl -L -A "learn-ai" -o panda.jpg "https://thumb.wikimedia.org/wikipedia/commons/thumb/0/0f/Grosser_Panda.JPG/960px-Grosser_Panda.JPG"
curl -L -A "learn-ai" -o apple.jpg "https://thumb.wikimedia.org/wikipedia/commons/thumb/1/15/Red_Apple.jpg/960px-Red_Apple.jpg"
```

### 生成的文件

| 文件 | 由谁生成 |
| --- | --- |
| `toy_mat_N*_noise*.pt` | `toy.py` |
| `clip_out.json`、`search.npz`、`data/apple_ipod.jpg` | `clip_zeroshot.py` |
| `data/cifar-10-batches-py/` | 上面的下载命令 |
| `fig/*.png` | 各画图脚本 |

这些文件不提交。

### 预期输出的关键行

`fixed_class.py`(开头):1000 类里没有 giraffe,前 3 名是 rock python 0.253、peacock 0.130、ruffed grouse 0.108。

`shapes.py`(1.3):图像编码器输出 `(1, 768)`,图像投影 `(768, 512)`,文本投影 `(512, 512)`;长颈鹿照片和「a photo of a giraffe.」余弦 0.324,和「a photo of a cat.」0.207。

`hand.py`(2.3):3×3 表总损失,温度 1 是 0.754,0.5 是 0.499,0.1 是 0.018,0.07 是 0.004。

`toy.py 32 1`(2.4):编号 0 和 500 的当批损失在各自更新前测得,分别为 8.118 和 0.012。随后打印的是第 1 次和第 501 次更新后的 100 选 1 准确率(0.012、0.998)和温度(0.071、0.049)。图 10 的左矩阵在任何更新前就已保存,右矩阵在 501 次更新后保存。

`toy.py` 噪声 2(2.5):N=8 更新 501 次(4,008 对)得 0.825,N=8 更新 4,001 次(32,008 对)得 0.900,N=64 更新 501 次(32,064 对)得 0.923。后两组训练候选数和更新次数同时变化。

`clip_zeroshot.py`(第三节):本次未用 CIFAR-10 带标签训练样本拟合参数。测试集前 1000 张准确率:只写类名 0.876,单模板 0.895,8 个模板平均 0.915。同一张熊猫照片和狗句子的余弦都是 0.2269;仅 10 句时狗分到 0.6139,同时加入熊猫、红苹果、浣熊后狗分到 0.0002,熊猫分到 0.9997。这些概率只在当前候选间分配。数猫的四句中「two cats」最高(0.5384);苹果贴字前后 iPod 的份额从 0.0026 变成 0.9818。

`clip_zeroshot.out` 只更正了 100.00 那行的名称。该数值是 **`exp(logit_scale)`**;为兼容旧数据,`clip_out.json` 的 `logit_scale` 字段仍存放倍数。模型参数本身是 `ln(1/T)`,约 4.605。

## 和文章的对应

| 文章 | 文件 |
| --- | --- |
| 开头、1.1 固定类别分类器 | `fixed_class.py` |
| 1.3 两个编码器和投影矩阵 | `shapes.py`、图 5 `fig/f_new.py` |
| 2.1 一个 batch、2.2 损失手算、梯度 | `hand2.py`、`grad.py`,图 6、图 7 `fig/f_new.py` |
| 2.3 温度 | `hand.py`、`bound.py`、`toy.py`(固定温度 1 对照),图 8 `fig/f_new.py` |
| 2.4 玩具 CLIP | `toy.py`,图 9 `fig/f_new.py` |
| 2.5 batch 大小 | `toy.py` |
| 3.1~3.5 预训练 CLIP | `clip_zeroshot.py`,图 12 `fig/f_new.py` |
| 3.2 和 2.1 CNN 的对比 | 2.1 的 CNN 数字(49.8%,141,354 个参数)来自 `../2.1-cnn-resnet` 第二节的缩小版(训练集前 1 万张、3 轮、CPU) |

文章里的图按出现顺序编号:图 1~4 来自 `p_map.py`、`f_s1.py`(图 2 是路线图),图 5~9、12 来自 `f_new.py`,图 10、11 来自 `f_s2.py`,图 13~16 来自 `f_onecat.py`、`f_search.py`、`f_ipod.py`。
