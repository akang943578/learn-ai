# 对应文章:4.2 小节(F.scaled_dot_product_attention 在 CPU 上的耗时)。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 python c_sdpa.py
# 输入:无。约 1 分钟。
import torch,time,torch.nn.functional as F
torch.set_num_threads(2); torch.manual_seed(0)
prev=None
print("T 毫秒 比上一行")
for T in [256,512,1024,2048]:
    q,k,v=[torch.randn(1,8,T,64) for _ in range(3)]
    F.scaled_dot_product_attention(q,k,v,is_causal=False)
    ts=[]
    for _ in range(5):
        t=time.perf_counter();F.scaled_dot_product_attention(q,k,v,is_causal=False);ts.append(time.perf_counter()-t)
    m=sorted(ts)[2]*1000
    print(T,round(m,2),"-" if prev is None else round(m/prev,2));prev=m
