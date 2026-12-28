# 对应文章:2.4 第三节 3.1(各部分参数量),只读权重文件头,不加载模型。
# 来源:写文章时的原始脚本,在云服务器 CPU 上运行,输出见 params.out。
# 运行:python params.py(几秒;需要先下载好 Qwen2-VL-2B-Instruct 权重)
# 输入:Hugging Face 缓存里的 *.safetensors。
import glob, os
from huggingface_hub import snapshot_download
from safetensors import safe_open
d = snapshot_download("Qwen/Qwen2-VL-2B-Instruct", allow_patterns=["*.safetensors"])
g = {}
for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
    with safe_open(f, "pt") as s:
        for k in s.keys():
            sh = s.get_slice(k).get_shape()
            n = 1
            for x in sh:
                n *= x
            if k.startswith("visual.merger"):
                grp = "visual.merger (投影层)"
            elif k.startswith("visual"):
                grp = "visual 其余 (ViT)"
            elif "embed_tokens" in k:
                grp = "LLM 词向量表"
            elif k.startswith("lm_head"):
                grp = "lm_head"
            else:
                grp = "LLM 28 层等"
            g[grp] = g.get(grp, 0) + n
            if k.startswith("visual.merger"):
                print(k, tuple(sh))
tot = sum(g.values())
for k, v in g.items():
    print(f"{k:<22} {v/1e6:8.1f}M")
print(f"{'total':<22} {tot/1e6:8.1f}M")
