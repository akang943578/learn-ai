# 对应文章:二、它是怎么训练出来的,2.2、2.3 小节(两阶段各一条真实训练样本)、2.1(投影层参数量)。
# 来源:写文章时的原始脚本;只用 HTTP Range 下载两个 JSON 文件开头几 KB,不下载整个数据集。
# 运行:python samples.py(要联网,几秒钟,CPU 即可)。
# 输入:Hugging Face 数据集 liuhaotian/LLaVA-Pretrain、liuhaotian/LLaVA-Instruct-150K。
import json, textwrap, urllib.request

BASE = "https://huggingface.co/datasets/liuhaotian/"
FILES = {
    "第一阶段": "LLaVA-Pretrain/resolve/main/blip_laion_cc_sbu_558k.json",
    "第二阶段": "LLaVA-Instruct-150K/resolve/main/llava_v1_5_mix665k.json",
}

def first_record(path, nbytes=4000):
    req = urllib.request.Request(BASE + path,
                                 headers={"Range": f"bytes=0-{nbytes}"})
    text = urllib.request.urlopen(req, timeout=60).read().decode()
    rec, _ = json.JSONDecoder().raw_decode(text, text.index("{"))
    return rec

for stage, path in FILES.items():
    r = first_record(path)
    print(f"== {stage} 第 1 条  image={r['image']}")
    for turn in r["conversations"][:4]:
        lines = textwrap.wrap(turn["value"].replace("\n", " ⏎ "), 56)
        print(f"[{turn['from']}] " + "\n        ".join(lines))

# 投影层:Linear(1024→4096) + GELU + Linear(4096→4096)
d_vis, d_llm = 1024, 4096
n = (d_vis * d_llm + d_llm) + (d_llm * d_llm + d_llm)
print(f"投影层参数 = {n:,}")
