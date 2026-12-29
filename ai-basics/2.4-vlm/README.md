# 2.4 视觉语言模型

文章:https://edgeever.jklands.com/share/ai-2-4-vlm

全篇用同一张图(COCO val2017 第 1000 号,一群人在网球场合影,CC BY 2.0)和同一个问题「图里有几个人,他们在做什么?」。开头把图交给纯文本模型 Qwen2.5-1.5B-Instruct,看它收不到图;第一节用 Qwen2-VL-2B-Instruct 的分词器和处理器,看图片怎么变成占位 token、占多少个;第二节读 LLaVA 两阶段训练数据的第一条;第三节在 CPU 上真实跑 Qwen2-VL-2B-Instruct,看图问答、打印内部形状、测耗时和内存。所有脚本都在云服务器 CPU(2 核 ARM,约 11 GB 内存,没有 GPU)上跑过。第三节原计划用 Colab T4,当天分配不到,改成 CPU 版:max_pixels 设为 448×448,权重用 bfloat16 存。只有输入为 bfloat16 且超过四个位置的线性运算,以及查询为 bfloat16 的缩放点积注意力,临时转 float32 算。

## 文件

| 文件 | 内容 | 对应文章 | 需要什么 |
| --- | --- | --- | --- |
| `coco1000.jpg` | COCO val2017 000000001000.jpg,640×480,CC BY 2.0 | 全篇 | |
| `open_demo.py` | 把图片和问题交给 Qwen2.5-1.5B-Instruct 的分词器:聊天模板报错、问题 8 个 token、图片字节硬切成 344,276 个 token | 开头 | CPU 几秒,只下载分词器和配置 |
| `fc_toy.py` | 玩具全连接层 2→3 用 `nn.Linear` 对账,再接 GELU 和 3→4,打印 LLaVA-1.5 投影层参数量 | 1.2、1.3 | CPU 1 秒 |
| `tpl.py` | Qwen2-VL-2B-Instruct 的聊天模板、三个视觉特殊 token 的编号、占位展开成 391 个、不同尺寸图片的图像 token 数 | 1.4、1.5 | CPU,只下载分词器和处理器,不下载权重 |
| `cnt.py` | 主线输入为 391 个图像占位 + 29 个非占位位置;后者含两个边界符 | 1.4 | CPU 几秒 |
| `swap.py` | 玩具例子:把占位 token 的位置整行换成图像向量 | 1.4 | CPU 1 秒 |
| `samples.py` | 用 HTTP Range 只取 LLaVA-Pretrain 和 LLaVA-Instruct 数据文件开头几 KB,打印两阶段各一条样本;打印投影层参数量 | 2.1~2.3 | 联网,几秒 |
| `params.py` | 只读权重文件头,统计 ViT、投影层、LLM 的参数量 | 3.1 | 需要先下载好 Qwen2-VL-2B-Instruct 权重 |
| `bf16_speed.py` | 单线程测 64×1536 乘 1536×1536 在 float32、bfloat16、float16 下的耗时 | 3.5 | CPU 约 15 秒 |
| `vlm_cpu.py` | Qwen2-VL-2B-Instruct 看图问答 6 问(3 张 COCO 图)、打印输入和投影层前后的形状、每问耗时和内存峰值 | 3.1~3.5 | 首次下载约 4.5 GB 模型和约 253 MB 的 COCO 标注压缩包(用完删除);2 核 CPU 约 13 分钟,内存峰值约 6.1 GB |
| `fig/p_map.py`、`fig/p_photo.py` | 开头的照片和全篇路线图 | 开头 | matplotlib |
| `fig/f_s1.py` | 图 s1_arch、s1_seq、s1_tokens | 1.3~1.5 | matplotlib、`coco1000.jpg` |
| `fig/s2_stages.py` | 图 s2_stages(两阶段训练,哪些冻结、哪些在训) | 2.1 | matplotlib |
| `fig/f_fc.py` | 图 s1_ideas(三种接图办法的 token 数)、s1_fc(小 MLP 的连线和数值)、s2_mask(第二阶段哪些位置算损失)、s3_shapes(主线照片在 Qwen2-VL 里的形状变化) | 1.1、1.2、2.3、3.3 | matplotlib、torch、transformers(只下载 Qwen2.5-1.5B 分词器)、`coco1000.jpg` |
| `fig/base.py`、`fig/chk.py` | 画图的公共样式和文字重叠检查 | | |
| `*.out` | 文章用的那次运行的原始输出 | | |

## 运行

在本目录(`ai-basics/2.4-vlm`)下:

```bash
pip install -r ../../requirements.txt
python open_demo.py > open_demo.out
python fc_toy.py > fc_toy.out
python tpl.py > tpl.out
python cnt.py > cnt.out
python swap.py > swap.out
python samples.py > samples.out
python vlm_cpu.py > vlm_cpu.out     # 会下载模型
python params.py > params.out       # 要在 vlm_cpu.py 下载好权重之后
python bf16_speed.py > bf16_speed.out
python fig/p_map.py
python fig/p_photo.py
cd fig && python f_s1.py && python s2_stages.py && python f_fc.py
```

文章只在 CPU 上测过,没有 GPU 的数字。第三节的另外两张 COCO 图(2153、39769 号,CC BY-SA 2.0)由 `vlm_cpu.py` 自己下载,文章里的图就是原图。

`swap.py` 固定了随机种子 0。CPU 耗时受同机其他任务影响,波动很大。

## 和文章对照

| 文章 | 文件 | 关键输出 |
| --- | --- | --- |
| 开头 | `open_demo.out` | `把字节硬当文字切, token 数: 344276`,`上下文上限: 32768` |
| 1.2、1.3 | `fc_toy.out` | `nn.Linear 结果 [1.0, 2.0, -1.0]`,`输出 4 维 [0.683, 1.954, 2.796, -0.317]` |
| 1.4 | `tpl.out`、`cnt.out` | `序列总长 420 其中 image_pad 391 其余 29` |
| 1.5 | `tpl.out` | 640×480 → 391,1920×1080 → 2691,4032×3024 → 15552 |
| 2.2、2.3 | `samples.out` | 两阶段各一条样本,`投影层参数 = 20,979,712` |
| 3.1 | `params.out` | ViT 631.2M、投影层 34.1M、LLM 1543.7M(词向量表 233.4M + 28 层等 1310.3M) |
| 3.2、3.4 | `vlm_cpu.out` | 网球照人数、戴帽人数和棒球照人数都答错,网球照的动作也错。猫照两问全对;按整问计共 2/5。第六问另测图里没有的狗 |
| 3.3 | `vlm_cpu.out` | `seq len 263 image_pad 234 other 29`,`merger in (936, 1280)`,`merger out (234, 1536)` |
| 3.5 | `bf16_speed.out`、`vlm_cpu.out` | 单次矩阵乘法:float32 12 ms、bfloat16 782 ms、float16 2536 ms。六问全输入 261~266 个位置,生成 7~40 个 token,整次 `generate` 耗时 52.7~116.7 秒,`rss=6.12GiB`;未单独计视觉编码或 prefill 用时 |
