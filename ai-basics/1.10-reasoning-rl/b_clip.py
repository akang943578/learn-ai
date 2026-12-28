# 对应文章:第三节 3.2、3.3 小节的裁剪手算表和「一组里有对有错」的概率表。
# 来源:写文章时在命令行里算这两张表的片段,整理成文件(逻辑相同,输出和 b_clip.out 逐行一致)。
# 运行:在 ai-basics/1.10-reasoning-rl 下 python b_clip.py
# 输入:无。
eps = 0.2
for ratio, A in [(1.5, 1), (1.5, -1), (0.5, 1), (0.5, -1), (1.1, 1)]:
    clipped = min(max(ratio, 1 - eps), 1 + eps)
    print(ratio, float(A), round(ratio * A, 2), round(clipped * A, 2),
          round(min(ratio * A, clipped * A), 2))
G = 4
for p in [0.02, 0.1, 0.5, 0.9, 0.98]:
    print(p, round(1 - p ** G - (1 - p) ** G, 4))
