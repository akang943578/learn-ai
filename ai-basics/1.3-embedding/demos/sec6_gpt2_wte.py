# 对应文章:第六节开头,从 GPT-2 权重文件里取出嵌入矩阵 wte.weight(50,257 × 768)。
# 来源:原始脚本 gpt2emb.py。改了两处:删掉原来把本机 tiktoken 目录加进 sys.path 的一行,
# 权重路径从本机绝对路径改成当前目录的 gpt2.safetensors(由 get_data.sh 从 Hugging Face 下载)。
# 运行:在 1.3-embedding 目录下先 bash get_data.sh,再 python demos/sec6_gpt2_wte.py
# 输出 gpt2_wte.npy(约 154 MB,sec6 的另外两个脚本要用)。
import torch, numpy as np, time, tiktoken
from safetensors.torch import load_file
t=time.time()
sd=load_file("gpt2.safetensors")
print({k:tuple(v.shape) for k,v in sd.items() if k in("wte.weight","wpe.weight")})
W=sd["wte.weight"].float().numpy(); np.save("gpt2_wte.npy",W); print("load",round(time.time()-t,1),W.shape)
