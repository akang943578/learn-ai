# 对应文章:第六节 6.2 小节,KV 缓存按最大长度预留和按页分配的浪费。
# 来源:写文章时新写的脚本,只做算术。
# 运行:在 ai-basics/1.8-inference 下 python paged_calc.py
# 输入:无;不到 1 秒。
import math

def per_token(layers, width, nbytes=2):
    return 2 * layers * width * nbytes      # K、V 两份

MAX, REAL, BLOCK = 2048, 300, 16
pages = math.ceil(REAL / BLOCK)
print(f"预留 {MAX} 个位置,实际用 {REAL},"
      f" 浪费 {(MAX - REAL) / MAX:.1%}")
print(f"分页: {pages} 页 x {BLOCK} = {pages * BLOCK} 个位置,"
      f" 浪费 {pages * BLOCK - REAL} 个"
      f" ({(pages * BLOCK - REAL) / (pages * BLOCK):.1%})")
for name, l, w in (("GPT-2", 12, 768), ("Llama2-7B", 32, 4096)):
    b = per_token(l, w)
    print(f"{name}: 每 token {b:,} 字节,"
          f" 预留 {b * MAX / 2**20:.0f} MiB,"
          f" 分页 {b * pages * BLOCK / 2**20:.1f} MiB")
