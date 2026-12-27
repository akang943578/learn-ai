# 对应文章:第一节 1.4 小节「用 1.6 的真实数字算一遍」。
# 来源:文章 1.4 小节的代码块,原样。
# 运行:在 ai-basics/1.7-pretraining-scaling 下 python ndc.py
# 输入:无。
N = 10_770_816                 # 1.6 数出来的参数量
B, T, steps = 64, 256, 5000    # train.py 的批大小、序列长度、步数
D = steps * B * T              # 训练时一共猜过的字符数
C = 6 * N * D                  # 估算的计算量(次运算)
train_chars = 1_003_854        # 1.6 的训练集长度
print("D =", f"{D:,}")
print("C = 6ND =", f"{C:,}", f"≈ {C:.3e}")
print("每步 6N×B×T =", f"{6*N*B*T:.3e}", " 除以 0.182 秒 =", f"{6*N*B*T/0.182:.3e}", "次/秒")
print("训练集看了", round(D / train_chars, 2), "遍")
