# 1.12 应用层:RAG、工具调用、Agent、评测

文章:https://edgeever.jklands.com/share/ai-1-12-applications

全篇用一份虚构的「青禾科技员工手册」(25 条)当例子。第一节做一个最小 RAG,对比查资料和不查资料;第二节给模型一个计算器和一个查手册工具,走一次工具调用往返;第三节把工具调用放进最多 6 轮的循环,做多步任务;第四节为手册写 28 道题,给三种系统打分,再比较规则打分和模型当裁判。模型(Qwen2.5-1.5B / 3B / 7B-Instruct)都在 Colab T4 上跑,`scores_cpu.py` 和画图脚本在云服务器 CPU(2 核 ARM,约 11 GB 内存,没有 GPU)上跑过。

## 文件

| 文件 | 内容 | 对应文章 | 需要什么 |
| --- | --- | --- | --- |
| `docs/handbook.md` | 青禾科技员工手册,25 条(H01~H25),全篇共用 | 全篇 | |
| `docs/facts.json` | 每条的关键事实和几道跨条目的例题,出题时用 | 四 | |
| `docs/eval_set.json` | 28 道带标准答案、关键词和依据条目的题,由 `eval/make_eval_set.py` 生成 | 1.7、四 | |
| `rag_min.py` | 最小 RAG:按条切块、bge-small-zh-v1.5 嵌入、余弦相似度 top-3、Qwen2.5 生成;对比不查资料和查资料。可传模型名参数 | 1.1、1.5、1.6 | GPU 推荐;首次下载约 3.5 GB 模型 |
| `rag_exp.py` | 检索分数、真实提示词、12 种口语问法、块大小和 top-k 的命中率表 | 1.4、1.5、1.7 | 从 `rag_min.py` 导入,GPU |
| `rag_exp2.py` | 要求模型只给数字(开头的例子);换 Qwen2.5-3B-Instruct 对比 | 开头、1.1、1.5 | GPU |
| `scores_cpu.py` | 只用嵌入模型,算「在家上班」和「远程办公」对 25 块的分数,写 `scores_cpu.json` | 1.7 | CPU,几十秒 |
| `rag_trace.py` | 用一个问题把最小 RAG 从头走一遍,打印每一步的中间结果(向量前 4 个数、25 个分数的前 5 名、提示词 token 数、回答) | 1.8 | GPU 推荐;`docs/handbook.md` 不在时自动下载 |
| `tools_lib.py` | 两个工具 calculator(ast 白名单求值)和 search_handbook(按两字片段重合查手册)、工具说明 `TOOLS`、带校验的 `run_tool` | 2.5、2.8 | `docs/handbook.md` |
| `tools_min.py` | 不给工具直接问 3 题;打印模板渲染后的提示词;带工具问 6 题,每题一次完整往返 | 2.1、2.3、2.5 | GPU;Qwen2.5-1.5B-Instruct 约 3 GB |
| `make_bundle.py` | 把 `tools_lib.py`、`tools_min.py`、`docs/handbook.md` 打包成 `colab_bundle.py`,方便 colab run 上传 | 2.5 | |
| `tool_decide.py` | 只做前向,量下一个 token 是 `<tool_call>` 的概率(5 个问题 × 不给工具 / 清楚说明 / 模糊说明,1.5B 和 3B);几张写错的便条交给格式检查;expression 参数的约束解码演示 | 2.6、2.8 | GPU;单文件,工具说明内嵌 |
| `pow_check.py` | 用 `tool_decide.py` 的 `run_tool` 重算约束解码里的乘方表达式,不加载模型 | 2.8 | CPU,不到 1 秒 |
| `agent_min.py` | Agent 循环(最多 6 轮)、两个工具、3 个多步任务;`--v2`、`--v3`、`--v4` 是 3.4 的第二到四版(第三、四版查手册用向量检索,第四版用 7B 4bit 并加格式检查) | 3.3~3.5、3.7 | GPU、`docs/handbook.md`;`--v4` 需要 bitsandbytes |
| `colab_bundle_agent.py` | `agent_min.py` 和手册合成的单文件;参数 `v1` 跑 1.5B 和 3B 第一版,`v2`、`v3` 跑 3B 第二、三版,`v4` 跑 7B 4bit(缺 bitsandbytes 时自动安装) | 3.4 | Colab T4 |
| `eval/make_eval_set.py` | 28 道题的原文,写 `../docs/eval_set.json` | 4.3 | 几秒 |
| `eval/eval_min.py` | 第四节的评测:最小 RAG + Qwen2.5-1.5B,三种系统(不查、top-1、top-3),精确匹配、关键数字、1.5B 和 3B 两个裁判 | 4.4 | GPU;T4 上约 3 分钟加下载 |
| `eval/make_bundle.py` | 把手册和题集塞进 `eval_min.py`,生成 `eval_min_colab.py` | 4.4 | |
| `eval/split_out.py` | 把 colab 输出 `eval_min.raw` 拆成 `eval_min.out` 和 `eval_min.json` | 4.4 | |
| `fig/p_map.py` | 开头的全篇路线图 | 开头 | matplotlib |
| `fig/rag_flow.py`、`fig/rag_scores.py` | 图 rag_flow(RAG 五步)、rag_scores(25 块的相似度) | 1.2、1.7 | `rag_scores.py` 读 `../scores_cpu.json` |
| `fig/t_loop.py`、`fig/a_loop.py` | 图 t_loop(一次工具调用往返)、a_loop(Agent 循环) | 2.2、3.2 | matplotlib |
| `eval/fig/e_plot.py` | 图 e_acc(三种系统在四种打分方式下的分数) | 4.4 | `eval/eval_min.json` |
| `fig/base.py`、`fig/chk.py` | 画图的公共样式和文字重叠检查(`eval/fig` 下有同样一份) | | |
| `*.out`、`eval/eval_min.json` | 文章用的那次运行的原始输出 | | |

两份 RAG 的关系:第一节的 `rag_min.py` 是讲解用的最小 RAG;第四节的 `eval/eval_min.py` 为了能单独上传 Colab,用同样的做法(按条切 25 块、bge-small-zh-v1.5、余弦相似度取前 k 块)另写了一份,没有导入 `rag_min.py`。两份的生成提示词不同,所以同一道题的回答可能不一样。

## 运行

在本目录(`ai-basics/1.12-applications`)下。`colab run` 是 Google Colab 的命令行工具,会自动开一台带 T4 的机器、跑完脚本、关机;`colab run` 只上传一个文件,所以需要手册的脚本要么打包成单文件,要么像 `rag_min.py` 那样在远端从本仓库下载手册。有自己的 GPU 就直接 `python 脚本名`。

```bash
pip install -r ../../requirements.txt
# 第一节
colab run --gpu T4 rag_min.py > rag_min.out
colab run --gpu T4 rag_exp.py > rag_exp.out
colab run --gpu T4 rag_exp2.py > rag_exp2.out
colab run --gpu T4 rag_exp2.py Qwen/Qwen2.5-3B-Instruct
python scores_cpu.py > scores_cpu.out
colab run --gpu T4 rag_trace.py > rag_trace.out
# 第二节
python make_bundle.py
colab run --gpu T4 colab_bundle.py > tools_min.out
colab run --gpu T4 --timeout 0 tool_decide.py > tool_decide.out
python pow_check.py > pow_check.out
# 第三节
colab run --gpu T4 colab_bundle_agent.py v1 > agent_v1.out
colab run --gpu T4 colab_bundle_agent.py v2 > agent_v2.out
colab run --gpu T4 colab_bundle_agent.py v3 > agent_v3.out
colab run --gpu T4 colab_bundle_agent.py v4 > agent_v4.out
# 第四节
cd eval
python make_eval_set.py
python make_bundle.py
colab run --gpu T4 --timeout 600 eval_min_colab.py > eval_min.raw
python split_out.py
python fig/e_plot.py
```

`rag_exp.py`、`rag_exp2.py` 要从 `rag_min.py` 导入、读 `docs/`,单独上传时找不到这些文件。写文章时我把它们和 `docs/` 打包成一个文件在 Colab 上跑,逻辑不变。画图:`cd fig` 后 `python 文件名.py`。

### 生成的文件

| 文件 | 由谁生成 |
| --- | --- |
| `scores_cpu.json` | `scores_cpu.py` |
| `colab_bundle.py` | `make_bundle.py` |
| `eval/eval_min_colab.py`、`eval/eval_min.raw` | `eval/make_bundle.py`、colab run |
| `fig/*.png`、`eval/fig/*.png` | 各画图脚本 |

这些文件不提交。`*.out` 和 `eval/eval_min.json` 是文章用的那次运行的输出,提交了,画图脚本读它们。

### 预期输出的关键行

`rag_exp2.py`(开头的例子):

```text
问: 青禾科技入职满 4 年的员工,年假有几天?只回答天数。
  12天
```

`rag_exp.py` 命中率表(文章 1.7):

```text
按条       25 3 27/28    271
按条       25 5 27/28    449
```

`eval/eval_min.py` 的汇总(文章 4.4):

```text
none: 精确 0/28 关键数 5/28 裁判1.5B 22/28 裁判3B 4/28 命中 0/28
top1: 精确 0/28 关键数 21/28 裁判1.5B 25/28 裁判3B 21/28 命中 25/28
top3: 精确 0/28 关键数 21/28 裁判1.5B 25/28 裁判3B 19/28 命中 27/28
```

## 和文章对照

- `*.out`、`eval/eval_min.json` 是写文章时在 Colab T4 上的原始输出(去掉了下载进度条),每个设置只跑了一次贪心解码。`agent_min.out` 是 v1~v4 四次运行按顺序拼成的,每段前有一行 `#####`。
- 所有画图脚本在云服务器上重跑成功,p_map、rag_scores、e_acc 和文章用的图逐字节一致。
- `eval/make_eval_set.py` 重跑生成的 `docs/eval_set.json` 和提交的逐字节一致;`eval/make_bundle.py` 改成从 `../docs/` 读手册和题集,其余逻辑不变。
- 跑完后 `rag_min.py` 只改了两处:加上模型名参数、把核心函数的返回拆成两行,计算逻辑不变。
- `tool_decide.out` 由同一个脚本的两次 T4 运行拼成:调用概率表和格式检查来自第一次;约束解码那段来自第二次(修好了收尾引号被屏蔽、停不下来的问题)。两次之间没有改动概率表和格式检查的代码。
- 之后 `tool_decide.py` 里的 `eval_safe` 又补上了乘方。`tool_decide.out` 来自补乘方前的同一脚本,补乘方只影响含 `**` 的表达式,也就是约束解码里 `2**0.5 * 3`、`2**10` 两行的计算结果(补前报「不支持的写法」)。当时 Colab 和 Kaggle 都分配不到 T4,这两行用 `pow_check.py` 在 CPU 上重算,结果在 `pow_check.out`。
- `rag_trace.out` 和 `tool_decide.out` 的第二次运行是在同一次 T4 会话里跑的,只是打包成一个文件上传,逻辑和单独运行相同。
- Colab 上 GPU 浮点和库版本不同,个别回答可能和 `.out` 不一样。
