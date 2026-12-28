# 对应文章:第四节 4.2 小节 SFT 预热。
# 来源:写文章时的原始脚本,原样。
# 运行:在 ai-basics/1.10-reasoning-rl 下 python arith_sft.py(CPU 约 2 分钟),写出 sft.pt。
# 输入:无。
import time, torch, random
from arith_data import *
torch.set_num_threads(2); torch.manual_seed(0)
test, sft_pool, rest = make_split()
model = new_model(); opt = torch.optim.AdamW(model.parameters(), 1e-3)
rng = random.Random(1); t0 = time.time()
print("SFT warm-up: 2000 train, 500 test")
for step in range(1, 301):
    loss = sft_step(model, opt, rng.sample(sft_pool, 64))
    if step % 20 == 0:
        acc, c, n = evaluate(model, test)
        print(f"step {step:3d} loss {loss:.3f} acc {acc:.3f}")
        if acc >= 0.35: break
print(f"stop at {step}, {time.time()-t0:.0f}s, acc {acc:.3f}")
torch.save(model.state_dict(), "sft.pt")
