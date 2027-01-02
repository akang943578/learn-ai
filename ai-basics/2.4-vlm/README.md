# 2.4 视觉语言模型

[文章：视觉语言模型](https://edgeever.jklands.com/share/ai-2-4-vlm)

新版先用一张网球合影走完输入、生成和验答，再用 LLaVA 的公开样本解释训练。第一节组装图像行和问题行、第四节更新一个权重的两个手设例子，用 `python lesson_steps.py` 即可复现，只用 Python 标准库。中间的实际模型回答来自 `vlm_cpu.out`，生成程序为 `vlm_cpu.py`。

## 重画图片输入、训练和看图问答示例

从仓库根目录运行。六张 PNG 都能在 CPU 上离线重画；无需下载 Qwen、LLaVA、COCO 标注或准备本地模型缓存。除下列 Python 库外，请安装 `Noto Sans CJK JP` 中文字体（Ubuntu 软件包 `fonts-noto-cjk`）。以下命令为本次输出新建本地目录，不覆盖仓库中的日志或照片。

```bash
cd ai-basics/2.4-vlm
python -m pip install matplotlib numpy Pillow
out=$(mktemp -d)
python fig/story_vlm_input.py "$out"
python fig/story_vlm_training.py "$out"
python fig/story_vlm_generate.py "$out/story_vlm_generate.png"
python fig/story_vlm_answer.py "$out/story_vlm_answer.png"
echo "$out"
```

| 输出 PNG | 输入及含义 |
| --- | --- |
| `story_regions.png`、`story_seats.png` | 输入脚本读 `coco1000.jpg`，在网球合影上标出六个示意区域；第二张用手设矩阵演示怎样把视觉向量填进两个预留位置。 |
| `train_stages.png`、`train_targets.png` | 训练脚本画 LLaVA-1.5 两阶段各更新哪些参数，以及如何用已给出的词预测标准答案中的下一个词。两张均为示意图，不读权重、样本或训练日志。 |
| `story_vlm_generate.png` | 读 `vlm_cpu.out` 中网球合影的完整回答，按回答文本重新分词的结果示意逐步生成。日志没有保存每步实际选中的编号或概率。 |
| `story_vlm_answer.png` | 问答脚本读 `coco1000.jpg` 和相邻章节的 `../2.3-clip/data/cats.jpg`，从原始 `vlm_cpu.out` 核对两段回答，用照片对照模型说对和说错的地方。 |

网球场合影为 COCO val2017 #1000（640×480），o0bsessed 摄，CC BY 2.0；猫照为 #39769，DocChewbacca 摄，CC BY-SA 2.0。问答合成图采用 CC BY-SA 2.0。原始问答还使用 #2153 棒球照，CC BY-SA 2.0。

## 原始实验索引

处理器输出、模型回答和耗时均来自原稿在 2 核 ARM CPU（约 11 GB 内存）上的实测。这次改稿没有重训模型。LLaVA 部分展示训练样本和训练方法，实际看图问答使用的是预训练的 `Qwen/Qwen2-VL-2B-Instruct`。原脚本名、日志标题保留旧编号，查数据可按以下主题定位。

| 主题 | 脚本、原始输出 | 可核对的结果 |
| --- | --- | --- |
| 纯文本模型先看到什么 | `open_demo.py`、`open_demo.out` | Qwen2.5-1.5B-Instruct 的分词器把问题切为 8 个 token；将图片字节硬当文字切成 344,276 个，超过配置里的上限 32,768。只需分词器和配置。 |
| 把视觉输出接进语言模型 | `fc_toy.py`、`fc_toy.out`、`swap.py`、`swap.out` | 玩具全连接层输出 `[1.0, 2.0, -1.0]`，经 GELU 再接一层得到 `[0.683, 1.954, 2.796, -0.317]`。替换占位行的例子固定随机种子 0。 |
| 输入占位和分辨率 | `tpl.py`、`cnt.py` 及同名 `.out` | 默认处理器下，640×480 合影占 391 个图像位置，另有 29 个位置（含两个视觉边界符），序列总长 420。1920×1080 和 4032×3024 分别占 2,691 和 15,552 个图像位置。只需分词器和处理器。 |
| LLaVA 训练样本 | `samples.py`、`samples.out` | 联网读取两阶段数据文件开头的少量字节，各打印一条；投影层参数为 20,979,712。 |
| Qwen2-VL 参数 | `params.py`、`params.out` | 读权重文件头，不把整套模型载入内存。ViT 631.2M，投影层 34.1M，语言模型 1543.7M。 |
| Qwen2-VL 推理输入和内部形状 | `vlm_cpu.py`、`vlm_cpu.out` | CPU 推理把 `max_pixels` 限为 448×448，同一张照片只占 234 个位置，完整输入 263 个。合并层输入 `(936, 1280)`，输出 `(234, 1536)`。 |
| 答案和核对依据 | `vlm_cpu.out` | 网球人数、戴帽人数和棒球人数均错；网球照是在合影，模型却答打网球。猫照两问都对，有明确答案的前五问按整问计为 2/5。第六问另测照片里没有的狗。日志也保留 COCO 标注中的对象数。 |
| 速度与内存 | `bf16_speed.py`、`bf16_speed.out`、`vlm_cpu.out` | 原 ARM CPU 上，单线程矩阵乘法 float32 为 12 ms，bfloat16 为 782 ms，float16 为 2,536 ms。问答整次 `generate` 耗时 52.7～116.7 秒，进程峰值 6.12 GiB；未单独计视觉编码或 prefill。 |
| 原稿配图 | `fig/p_map.py`、`fig/p_photo.py`、`fig/f_s1.py`、`fig/s2_stages.py`、`fig/f_fc.py` | 分别画路线图、合影、结构与占位、两阶段训练、全连接层等手算与形状图。`fig/base.py`、`fig/chk.py` 提供样式和文字检查。 |

## 复跑原始实验（可选）

从本章目录 `ai-basics/2.4-vlm` 运行。`open_demo.py`、`tpl.py` 和 `cnt.py` 首次下载分词器、配置或处理器，不下载模型权重。`vlm_cpu.py` 首次需约 4.5 GB 模型，且每次都联网取三张 COCO 照片及约 253 MB 标注压缩包。它会写当前目录的 `vlm_cpu.out` 并删除用完的 `ann.zip`，因此下面专门在新的本地目录运行它，保留仓库原始日志。`params.py` 可复用刚下载的权重缓存。

```bash
python -m pip install -r ../../requirements.txt
python open_demo.py
python fc_toy.py
python tpl.py
python cnt.py
python swap.py
python samples.py
chapter="$PWD"
out=$(mktemp -d)
(cd "$out" && python "$chapter/vlm_cpu.py")
python params.py
python bf16_speed.py
(cd fig && python p_map.py && python p_photo.py && python f_s1.py && python s2_stages.py && python f_fc.py)
```

原问答脚本读取 Linux 的 `/proc/meminfo`，并用 `wget` 下载标注。原机器上用 CPU 跑了约 13 分钟，没有 GPU 测速。模型权重以 bfloat16 存储；仅对输入为 bfloat16 且位置数超过四个的线性层，以及查询为 bfloat16 的缩放点积注意力，临时转为 float32 计算。CPU 型号、库版本和同机负载都会影响耗时。原稿绘图脚本在 `fig/` 写本地 PNG，其中 `f_fc.py` 还用到 Qwen2.5-1.5B 的分词器。
