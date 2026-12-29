# 2.2 ViT:把图片当作 token 序列

文章:https://edgeever.jklands.com/share/ai-2-2-vit

第一节拿一张 224×224 的猫的照片,手算切块、投影、加 [CLS] 和位置向量每一步的形状,并验证「拉平乘矩阵」和「步长 16 的卷积」是同一件事。第二节从零写一个小 ViT,在 CIFAR-10 上和参数量相同(约 81 万)的小 ResNet 比,再比 patch 4 和 8。第三节加载 Google 训练好的 `google/vit-base-patch16-224`,分类 3 张真实图片,画注意力热力图和位置向量相似度。所有脚本都在云服务器 CPU(2 核 ARM,约 11 GB 内存,没有 GPU)上跑过。第二节原计划在 GPU 上训完整版,写作时分配不到 GPU,文章用的是 CPU 缩小版。

## 文件

| 文件 | 内容 | 对应文章 | 需要什么 |
| --- | --- | --- | --- |
| `patch.py` | 按像素和按块的 token 数;切块拉平加线性层与步长 16 卷积的等价验证;[CLS] 和位置向量的形状;打乱块顺序的实验;数 ViT-B/16 参数 | 第一节 | CPU 几秒,torch、torchvision、Pillow |
| `cat224.png` | 第一节示意用的 224×224 图片(Wikimedia Commons,Von.grzanka,CC BY-SA 3.0,裁成正方形缩放) | 第一节 | |
| `train_vit.py` | 从零写的小 ViT(patch 4、patch 8)和同样参数量的小 ResNet,在 CIFAR-10 上按同样设置训练,每轮打印损失、训练集和测试集准确率、耗时;有 GPU 用 GPU,没有就用 CPU | 第二节 | 自动下载 CIFAR-10 到 `./data` |
| `toy.py` | 改稿时补的手设小例子:4×4 小图按像素和按 2×2 块的 token 数;2×2 块拉平乘矩阵,和核 2、步长 2 的卷积逐块相等;位置向量相加;3 个 token 的 rollout | 1.1、1.3、1.5、3.3 | CPU 几秒,torch、numpy |
| `vit_infer.py` | 加载 google/vit-base-patch16-224,对 `img/` 里 3 张图打印前 3 名;保存最后一层 [CLS] 注意力、rollout、位置向量相似度到 `vit_out.npz` | 3.2~3.4 | CPU,首次下载约 330 MB 权重 |
| `img/` | 3.2 用的猫、狗、自行车 3 张图(Wikimedia Commons,授权见文章 3.2) | 第三节 | |
| `fig/p_map.py` | 开头的全篇路线图 | 开头 | matplotlib |
| `fig/fig_s1.py` | s1_patch、s1_shuffle、s1_vit | 1.2、1.5、1.6 | 读 `../cat224.png` |
| `fig/fig_s2.py` | s2_curve、s2_gap | 2.2、2.3 | 读 `../train_vit_cpu.out` |
| `fig/fig_s3.py` | s3_data、s3_attn、s3_pos | 3.1、3.3、3.4 | 读 `vit_out.npz` |
| `fig/fig_new.py` | 改稿时补的 g_pix、g_embed、g_stride、g_cls、g_pos、g_cifar、g_bias、g_roll(文章图 2、4、5、6、8、10、13、15) | 1.1、1.3、1.4、1.5、2.1、2.3、3.3 | 读 `../../2.1-cnn-resnet/cats.npy`(可用环境变量 CATS 指定) |
| `fig/base.py`、`fig/chk.py` | 画图的公共样式和文字重叠检查 | | |
| `*.out` | 文章用的那次运行的原始输出 | | |

## 运行

在本目录(`ai-basics/2.2-vit`)下:

```bash
pip install -r ../../requirements.txt
# 第一节
python patch.py > patch.out
python toy.py > toy.out
# 第二节:文章里的缩小版(1 万张训练、2 千张测试、4 轮),CPU 上 ResNet 一轮约 6~8 分钟,全部跑完要 50 分钟以上
python train_vit.py 4 10000 2000 > train_vit_cpu.out
# 第二节完整版(5 万张训练、1 万张测试、20 轮),要 GPU,没有实测
python train_vit.py 20
# 第三节
python vit_infer.py > vit_infer.out
# 画图
cd fig
python p_map.py
python fig_s1.py
python fig_s2.py
python fig_new.py
cp ../vit_out.npz . && python fig_s3.py
```

### 生成的文件

| 文件 | 由谁生成 |
| --- | --- |
| `data/` | `train_vit.py` 下载的 CIFAR-10 |
| `vit_out.npz` | `vit_infer.py` |
| `fig/*.png` | 各画图脚本 |

这些文件不提交。

### 预期输出的关键行

`patch.py`(1.3、1.5):

```text
最大差 2.62e-06
不加位置: 打乱前后 CLS 输出最大差 1.43e-06
加位置: 打乱前后 CLS 输出最大差 1.45e-02
```

`train_vit_cpu.out`(2.2,第 3 轮):

```text
vit4 ep  3 loss 1.692 tr 0.3995 te 0.3890 197.0s
vit8 ep  3 loss 1.746 tr 0.3675 te 0.3565 78.9s
resnet ep  3 loss 1.320 tr 0.5510 te 0.5210 488.7s
```

`vit_infer.out`(3.4):

```text
(7,7) 与 (7,8) 相邻:0.800
同行或同列平均 0.455
不同行也不同列 -0.062
```

## 和文章对照

- `*.out` 是写文章时在云服务器 CPU 上的原始输出。`vit_infer.out` 去掉了 Hugging Face 的下载提示和进度条。
- `train_vit_cpu.out`:写文章时外面套了 `timeout` 限时 45 分钟(脚本本身不限时),ResNet 第 4 轮没跑完就被停掉,所以没有 ResNet 第 4 轮和最后的汇总行。文章的对比表统一用第 3 轮。训练时机器上还有别的程序在跑,每轮耗时有波动,只看大致比例。
- 文章 2.1 的 ViT 代码为了排版把几行长代码折成了两行,逻辑和 `train_vit.py` 一样。
- `vit_infer.py` 在包括 [CLS] 的 197 个位置上做注意力归一化,去掉 [CLS] 列后不再归一化。因此均分基准是 `1/197`。旧输出 `vit_infer.out` 中的 0.0051 保留四位小数,修正分母后打印值相同。`s3_attn` 的每幅热图单独调色,只表示该面板内各块权重的相对高低;rollout 估计跨层路径权重,没有计算类别贡献。
- `toy.py`、`fig/fig_new.py` 是读者反馈「先用后讲、图太少」后补的:1.3、1.5、3.3 的手算例子原来只有文字和表,现在配了图,图里的数字由脚本现算,和 `toy.out` 一致。文章图下的「图 N」编号是改稿时统一加的。
- 换机器、换库版本后,训练的准确率和耗时会有出入。
