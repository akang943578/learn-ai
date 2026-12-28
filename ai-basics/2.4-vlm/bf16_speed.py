# 对应文章:2.4 第三节 3.5(为什么 CPU 上要把 bfloat16 转成 float32 再算)。
# 来源:写文章时的原始脚本,在云服务器 CPU(ARM Neoverse-N1)上运行,输出见 bf16_speed.out。
# 运行:python bf16_speed.py(约 15 秒)
# 输入:无,随机矩阵。
import time, torch
torch.set_num_threads(1)
for dt in [torch.float32, torch.bfloat16, torch.float16]:
    a = torch.randn(64, 1536, dtype=dt)
    w = torch.randn(1536, 1536, dtype=dt)
    t = time.time()
    a @ w
    print(f"{str(dt):<15} 64x1536 @ 1536x1536  {(time.time()-t)*1000:6.0f} ms")
