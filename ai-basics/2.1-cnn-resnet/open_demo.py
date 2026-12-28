# 对应文章:2.1 开头,猫图右移 4 像素后展平的 3072 个数变了多少。
# 来源:写文章时的原始脚本。
# 运行:python open_demo.py(先运行 get_cats.py 得到 cats.npy;几秒,CPU)。
# 输入:cats.npy;输出见 open_demo.out。
import numpy as np
a = np.load('cats.npy')[0].astype(float)  # get_cats.py 存的第 0 张猫
b = np.zeros_like(a)
b[:, 4:] = a[:, :-4]                      # 右移 4 像素,左边补黑
x, y = a.reshape(-1), b.reshape(-1)       # 展平成 3072 个数
print("向量长度", x.size)
for t in (0, 10, 30):
    print(f"变化超过 {t:>2}: {np.mean(np.abs(x-y)>t)*100:.1f}%")
print(f"平均每个数变化 {np.abs(x-y).mean():.1f}")
xc, yc = x - x.mean(), y - y.mean()
cos = xc @ yc / np.linalg.norm(xc) / np.linalg.norm(yc)
print(f"去均值后余弦相似度 {cos:.3f}")
print("第一层 1000 个神经元的参数", 3072 * 1000 + 1000)
