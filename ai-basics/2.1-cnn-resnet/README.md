# 2.1 卷积与 ResNet

文章:https://edgeever.jklands.com/share/ai-2-1-cnn-resnet

新版跟着 CIFAR-10 测试集第 0 张猫图读：先把猫右移 4 像素，观察哪些像素和局部响应变了；再算一组权重怎样学出来、几个局部响应怎样合成类别分数。第三节用保存的三轮训练权重，实际比较这张猫图移动前后的十类输出。接下来用 20 层、56 层模型研究近路，最后比较分类、检测和图块间的信息传递。

## 新版正文配图

安装仓库根目录的 `requirements.txt` 和 Noto Sans CJK JP 字体后，从本章的 `fig/` 目录运行：

```bash
python story_pixels.py
python story_features.py
python story_feedback.py
python story_learned_kernel.py
python story_shift_result.py
python story_residual.py
python story_today.py
```

`story_pixels.py` 画一个神经元、滑窗和一次权重更新；`story_features.py` 画彩色输入、两条边合成角和类别打分；`story_feedback.py` 画一个整图目标怎样同时影响两处共享的权重。`story_residual.py` 从 `res.json` 读取短训练的结果；`story_today.py` 的检测框和注意力连线是示意，并非模型预测。

`story_learned_kernel.py` 从 `story_first_kernel.json` 取训练好的第一层第一个卷积核，重新计算原猫图的响应。`story_shift_result.py` 用本章的 `cats.npy` 和 `story_shift_result.json` 重画右移前后的实测结果，无需权重文件。若已用 `python train_cnn.py 3 10000` 得到同次训练的权重和日志，可在 `fig/` 下运行 `python story_shift_result.py --weights ../cnn_small.pt --history ../cnn_result.json` 复测。程序会把原图的十项结果与这次训练的记录逐项核对。

下面保留原实验清单，便于对照历史日志。清单、脚本注释和 `.out` 中的旧小节编号沿用实验当时的写法；新版正文请按实验名称找文件。

运行环境:开头、第一节、第二节在云服务器 CPU(2 核 ARM,约 11 GB 内存,没有 GPU)上跑过。第二节写作时 GPU 排不上,文中是缩小版(训练集前 1 万张、3 轮)。第三节在 Kaggle 免费 T4 GPU 上用全部 5 万张训练 8 轮。

## 文件

| 文件 | 内容 | 对应文章 | 需要什么 |
| --- | --- | --- | --- |
| `get_cats.py` | 从 Hugging Face 数据集 uoft-cs/cifar10 下载测试集,取前 12 张猫存成 `cats.npy` | 全篇 | 联网,约 24 MB |
| `cats.npy` | `get_cats.py` 的输出(12×32×32×3,uint8),已附上 | 全篇 | |
| `open_demo.py` | 猫右移 4 像素,3072 个数变了多少、去均值余弦相似度、全连接第一层参数量 | 开头 | 几秒 |
| `fc_demo.py` | 4 个输入、2 个输出的 `nn.Linear`:手设权重,打印 weight/bias 形状、参数个数、输出,再数 3072→1000 的参数 | 1.2 | 几秒 |
| `s1_conv.py` | 像素形状、平移后余弦相似度、手算卷积核对、先移再卷 vs 先卷再移、形状和参数表 | 1.1~1.6 | CPU 几秒 |
| `s1_resnet18.py` | torchvision ImageNet 预训练 ResNet-18:第 1 层核、各段特征图、感受野;写 `feats.npz` | 1.7 | CPU 约 10 秒;首次下载约 45 MB 权重 |
| `bn_demo.py` | BatchNorm 小例子:一批 4 个数 2、4、6、8 拉回均值 0、标准差 1 | 2.2 | 几秒 |
| `prep_npz.py` | 把 CIFAR-10 的两个 parquet 转成 `data/train.npz`、`data/test.npz` | 第二节 | 先下载 parquet(见下) |
| `train_cnn.py` | 训练小 CNN、同参数量 MLP、大 MLP;参数 `[轮数,默认 20] [训练张数,默认全部]`;写 `cnn_result.json`、`cnn_small.pt` | 2.2~2.5 | 文中 `3 10000` 在 CPU 上约 5 分钟;有 GPU 自动用 |
| `cnn_result.json` | 文章用的那次 `train_cnn.py` 的结果(画图用) | 第二节 | |
| `hand.py` | 两层「乘一个权重」的小网络,有无近路时的梯度 | 3.3 | 几秒 |
| `deep_vs_resnet.py` | plain-20、plain-56、ResNet-20、ResNet-56 各训练 8 轮,记录每轮误差、训练完的训练误差、前 100 步每层梯度范数 | 3.1、3.2、3.5 | GPU;Kaggle T4 上训练约 5 分钟,另加约 4 分钟下载数据 |
| `kernel-metadata.json` | 在 Kaggle 上运行 `deep_vs_resnet.py` 用的配置(T4、联网、私有);`id` 换成自己的用户名 | 第三节 | |
| `res.json` | 文章用的那次 `deep_vs_resnet.py` 的结果(画图用) | 第三节 | |
| `fig/p_shift.py`、`fig/p_map.py` | 开头的平移对比图、全篇路线图 | 开头 | `cats.npy` |
| `fig/f_fc.py` | 图 s1_fc(全连接层 4 → 2 的连线和权重) | 1.2 | |
| `fig/f_slide.py`、`fig/f_map.py` | 图 s1_slide(3×3 窗口在 5×5 图上滑)、s1_map(输出格和原图窗口的对应、竖边和高分格的走向) | 1.3 | |
| `fig/f_pad.py`、`fig/f_pool.py`、`fig/f_shape.py` | 图 s1_pad(填充和步长)、s1_pool(最大池化)、s1_shape(5 层形状变化) | 1.6 | |
| `fig/f_rf.py` | 图 s1_rf(两层 3×3 的感受野 5×5) | 1.7 | |
| `fig/f_kernels.py` | 图 s1_pixels、s1_kernels、s1_shift | 1.1、1.4、1.5 | `cats.npy` |
| `fig/f_features.py` | 图 s1_features | 1.7 | 先跑 `s1_resnet18.py` |
| `fig/f_aug.py` | 图 s2_aug(数据增强:翻转、补 0、随机裁剪) | 2.1 | `cats.npy` |
| `fig/f_arch.py` | 图 s2_arch(SmallCNN 流程和各步形状,实跑得到) | 2.2 | |
| `fig/f_params.py` | 图 s2_params(全连接连线 vs 卷积核重复用) | 2.5 | |
| `fig/f_hand.py` | 图 s3_hand(两层小网络有无近路,数值用 autograd 算) | 3.3 | |
| `fig/f_samples.py`、`fig/f_curve.py`、`fig/f_errors.py` | 图 s2_samples、s2_curve、s2_errors | 第二节 | `data/train.npz`、`cnn_result.json` |
| `fig/f_block.py`、`fig/f_grad.py`、`fig/f_curves.py` | 图 s3_block、s3_grad、s3_plain(`python f_curves.py plain`)、s3_resnet(`python f_curves.py res`) | 第三节 | `res.json` |
| `fig/base.py`、`fig/chk.py` | 画图的公共样式和文字重叠检查 | | |
| `*.out` | 文章用的那次运行的原始输出 | | |

## 运行

在本目录(`ai-basics/2.1-cnn-resnet`)下:

```bash
python get_cats.py          # 已附 cats.npy,可跳过
python open_demo.py > open_demo.out
python fc_demo.py > fc_demo.out
python s1_conv.py > s1_conv.out
python s1_resnet18.py > s1_resnet18.out

mkdir -p data
curl -L -o data/train.parquet https://huggingface.co/api/datasets/uoft-cs/cifar10/parquet/plain_text/train/0.parquet
curl -L -o data/test.parquet https://huggingface.co/api/datasets/uoft-cs/cifar10/parquet/plain_text/test/0.parquet
python prep_npz.py
python train_cnn.py 3 10000 > train_cnn.out     # 文中的缩小版;有 GPU 可直接 python train_cnn.py

python hand.py > hand.out
python bn_demo.py > bn_demo.out
cd fig && python p_shift.py && python p_map.py && python f_fc.py && python f_kernels.py
python f_slide.py && python f_map.py && python f_pad.py && python f_pool.py && python f_shape.py && python f_rf.py
python f_aug.py && python f_arch.py && python f_params.py && python f_hand.py && python f_features.py
python f_samples.py && python f_curve.py && python f_errors.py
python f_block.py && python f_grad.py && python f_curves.py plain && python f_curves.py res
```

第三节要 GPU。文中是在 Kaggle 上跑的(Kaggle 官方命令行工具 `kaggle`,先把 `kernel-metadata.json` 的 `id` 改成自己的用户名):

```bash
mkdir kg && cp deep_vs_resnet.py kernel-metadata.json kg/
kaggle kernels push -p kg
kaggle kernels status 你的用户名/s3-plain-vs-resnet
kaggle kernels output 你的用户名/s3-plain-vs-resnet -p kg_out
```

第三节的脚本在 Kaggle 将 CIFAR-10 缓存在 `/kaggle/working/data`,结果写入 `/kaggle/working/res.json`。在 Colab 或有 CUDA 的本机直接运行 `python deep_vs_resnet.py 8`,数据和结果分别写到当前目录的 `resnet_run/data` 和 `resnet_run/res.json`。训练结束后会保留数据,下次运行复用缓存;再次运行会更新同一份结果文件。

第二节的 `python train_cnn.py 3 10000` 无论读取本地 npz 还是由 torchvision 下载,都只取训练集前 1 万张,测试集始终用全部 1 万张。

## 原实验的数值与出处

- 1.2 全连接层小例子(weight 形状 (2, 4)、10 个参数、输出 2.0 和 1.5、3072→1000 共 3,073,000 个参数)来自 `fc_demo.out`。
- 2.2 BatchNorm 小例子(均值 5、标准差 2.2361、输出 ±0.4472 和 ±1.3416)来自 `bn_demo.out`。
- 1.3、1.6、2.2、3.3 的新图里的数字都在画图脚本里用 PyTorch 现算(卷积输出、池化输出、各层形状、梯度),和正文表格一致。
- 开头和 1.2 的平移数字(98.5%、0.200、3,073,000)来自 `open_demo.out` 和 `s1_conv.out`。
- 第二节 CNN 141,354 个参数、测试准确率 49.8%,MLP-小 31.9%、MLP-大 36.4%,来自 `train_cnn.out`;这是缩小版(训练集前 1 万张、3 轮、CPU、单次运行、种子 0),不是这个网络的上限。
- 第三节的训练误差有两种:`deep_vs_resnet.out` 每轮的 `err` 是边训练边统计(做了数据增强),最后汇总行的 `trainerr` 是训完后用原图重测 5 万张。文章表格用 `trainerr`,曲线图用 `err`。
- 第三节只训 8 轮、一个随机种子;论文训练约 164 轮。ResNet-56 比 ResNet-20 测试准确率只高 0.21 个百分点,可能是噪声。
