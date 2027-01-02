# 3.2 GAN 简史：八团二维点

[文章](https://edgeever.jklands.com/share/ai-3-2-gan) · [前篇 VAE](https://edgeever.jklands.com/share/ai-3-1-vae)

| 文件 | 对应正文及用途 | 输入 |
| --- | --- | --- |
| `gan.py` | “一轮分两步”、“画得像一团”：创建随机真点、两组训练、统一评估 | CPU；脚本生成全部数据，无检查点 |
| `figures.py` | 两幅插图：交替更新、实测散点；含文字边界与重叠检查 | `gan.py --images` 传入结果，需中文字体 Noto Sans CJK JP |
| `results.txt` | 两组训练与一组真点对照的原始标准输出 | 无 |

在本目录使用 Python 3.11，`python -m pip install numpy==1.24.3 matplotlib==3.7.2`。只训练时不需要 Matplotlib。运行：

```bash
python gan.py
python gan.py --images figures
```

第一条命令只输出终端结果；第二条重新训练，再生成 `figures/updates.png` 和 `figures/samples.png`，无需提交生成目录。复现环境为 Linux ARM64，NumPy 单线程；换到其他数值库实现或 CPU，长时间交替训练的轨迹可能不同。

预期输出（全部见 `results.txt`）：

```
baseline: coverage=8/8 near=73.0% counts=[421, 485, 357, 352, 353, 448, 269, 304]
fast_G: coverage=4/8 near=40.2% counts=[21, 37, 784, 5, 110, 16, 573, 101]
```

和文章对照：正文代码摘自 `one_round`，完整脚本另含判别器更新、手写两层隐藏网络与 Adam 参数更新。图只画前 512 个点，计数用全部 4,096 个点；计数从正右中心开始逆时针，仅计距离不超过 0.25 的点。本环境两次运行与正文输出一致。
