# 对应文章:第五节 5.1 小节,GPU 上 gpt2 一次前向新喂 m 个 token 的耗时。
# 来源:写文章时的补充脚本(在 Colab T4 上运行),原样。
# 运行:在 ai-basics/1.8-inference 下 python fwd_scan_gpu.py [模型名]
# 输入:gpt2 权重;需要 GPU(没有 GPU 时退回 CPU,数字不可比);约 1 分钟。
import sys, time, statistics
import torch
from transformers import AutoModelForCausalLM, DynamicCache
dev = "cuda" if torch.cuda.is_available() else "cpu"
name = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1][0] != "-" else "gpt2"
if dev == "cuda":
    print("设备", torch.cuda.get_device_name(0))
sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
DTS = [torch.float16] if "--fp16" in sys.argv else [torch.float16, torch.float32]
for dt in DTS:
    m_ = AutoModelForCausalLM.from_pretrained(name, dtype=dt)
    m_ = m_.to(dev).eval()
    n = sum(p.numel() for p in m_.parameters())
    print(f"{name} {str(dt)[6:]} 参数 {n:,}")
    g0 = torch.Generator().manual_seed(0)
    base = torch.randint(0, 50000, (1, 50), generator=g0).to(dev)
    with torch.no_grad():
        for m in (1, 2, 4, 8, 16):
            g1 = torch.Generator().manual_seed(1)
            new = torch.randint(0, 50000, (1, m), generator=g1).to(dev)
            ts = []
            for r in range(25):
                c = DynamicCache()
                m_(input_ids=base, past_key_values=c, use_cache=True)
                sync(); t = time.perf_counter()
                m_(input_ids=new, past_key_values=c, use_cache=True)
                sync()
                if r >= 5: ts.append(time.perf_counter() - t)
            md = statistics.median(ts) * 1000
            print(f"  新喂 {m:2d} 个: {md:6.2f} ms, 每个 {md/m:5.2f} ms")
    del m_
    if dev == "cuda": torch.cuda.empty_cache()
