# 对应文章:2.4 第三节(3.1 结构表、3.2 看图问答、3.3 图像 token 数和形状、3.4 出错例子、3.5 耗时和内存)。
# 来源:写文章时的原始脚本。原计划在 Colab T4 上跑,当天分配不到 T4,改在云服务器 CPU 上跑,输出见 vlm_cpu.out。
# 运行:python vlm_cpu.py(CPU,权重 bfloat16,内存峰值约 6.1 GB,2 核约 13 分钟;首次下载约 4.5 GB 模型)
# 输入:脚本自己从 images.cocodataset.org 下载 3 张 COCO val2017 图片和标注。
import subprocess, sys, time, io, json, zipfile, textwrap, urllib.request
import resource
import torch, transformers
import torch.nn.functional as F

# 这台 ARM CPU 没有 bfloat16 矩阵指令,bf16 大矩阵乘法比 float32 慢几十倍(见 bf16_speed.py)。
# 权重仍按 bf16 存(省一半内存),多 token 的乘法临时转成 float32 算。
_lin, _sdpa = F.linear, F.scaled_dot_product_attention

def linear32(x, w, b=None):
    if x.dtype == torch.bfloat16 and x.numel() // x.shape[-1] > 4:
        y = _lin(x.float(), w.float(), None if b is None else b.float())
        return y.to(torch.bfloat16)
    return _lin(x, w, b)

def sdpa32(q, k, v, *a, **kw):
    if q.dtype == torch.bfloat16:
        m = kw.get("attn_mask")
        if m is not None and m.dtype == torch.bfloat16:
            kw["attn_mask"] = m.float()
        return _sdpa(q.float(), k.float(), v.float(), *a, **kw).to(q.dtype)
    return _sdpa(q, k, v, *a, **kw)

F.linear, F.scaled_dot_product_attention = linear32, sdpa32
from PIL import Image

import os
OUT = open("vlm_cpu.out", "w")

def p(*a):
    print(*a, flush=True)
    print(*a, file=OUT, flush=True)

def wrap(s, w=32):
    for line in s.split("\n"):
        for seg in textwrap.wrap(line, w) or [""]:
            p("  " + seg)

p("torch", torch.__version__, "transformers", transformers.__version__)
torch.set_num_threads(os.cpu_count())
p("cpu threads", torch.get_num_threads())
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

IDS = [2153, 39769, 1000]
imgs = {}
for i in IDS:
    url = f"http://images.cocodataset.org/val2017/{i:012d}.jpg"
    imgs[i] = Image.open(io.BytesIO(urllib.request.urlopen(url).read())).convert("RGB")
    p("img", i, imgs[i].size)

# ---- 授权和人数(来自 COCO 官方标注) ----
t = time.time()
zurl = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
subprocess.run(["wget", "-q", zurl, "-O", "ann.zip"], check=True)
with zipfile.ZipFile("ann.zip") as z:
    ann = json.loads(z.read("annotations/instances_val2017.json"))
lic = {l["id"]: l for l in ann["licenses"]}
cat = {c["id"]: c["name"] for c in ann["categories"]}
for im in ann["images"]:
    if im["id"] in IDS:
        p("lic", im["id"], lic[im["license"]]["name"])
        p("   flickr", im["flickr_url"])
for i in IDS:
    cnt = {}
    for a in ann["annotations"]:
        if a["image_id"] == i:
            n = cat[a["category_id"]]
            cnt[n] = cnt.get(n, 0) + 1
    p("objs", i, sorted(cnt.items()))
del ann
os.remove("ann.zip")
p(f"ann time {time.time()-t:.0f}s")

def avail_mb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) // 1024

while avail_mb() < 5500:  # 机器和别人共用,内存不够就等
    p("avail", avail_mb(), "MB, wait 60s")
    time.sleep(60)
p("avail", avail_mb(), "MB")

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


# ---- 3.1 加载和结构 ----
MID = "Qwen/Qwen2-VL-2B-Instruct"
t = time.time()
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    attn_implementation="sdpa")
proc = AutoProcessor.from_pretrained(MID, min_pixels=56 * 56,
                                     max_pixels=448 * 448)
p(f"load {time.time()-t:.0f}s")
p(f"rss after load {rss():.2f} GiB")
cfg = model.config
vc = cfg.vision_config
tc = getattr(cfg, "text_config", cfg)
for k in ["depth", "embed_dim", "num_heads", "patch_size",
          "spatial_merge_size", "temporal_patch_size", "hidden_size"]:
    p("vision", k, getattr(vc, k, None))
for k in ["hidden_size", "num_hidden_layers", "num_attention_heads",
          "num_key_value_heads", "intermediate_size", "vocab_size"]:
    p("text", k, getattr(tc, k, None))

def find(m, name):
    for n, mod in m.named_modules():
        if n.split(".")[-1] == name:
            return n, mod
    return None, None

vn, visual = find(model, "visual")
mn, merger = find(visual, "merger")
cnt = lambda m: sum(x.numel() for x in m.parameters())
tot = cnt(model)
p(f"params total {tot/1e6:.0f}M")
p(f"  visual ({vn}) {cnt(visual)/1e6:.0f}M")
p(f"    of which merger {cnt(merger)/1e6:.1f}M")
p(f"  rest (LLM+lm_head) {(tot-cnt(visual))/1e6:.0f}M")
p("merger:", merger)

# ---- 工具:问一个问题 ----
def build(img, q):
    msgs = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": q}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True)
    return text, proc(text=[text], images=[img], return_tensors="pt")

pad_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")

def ask(img, q, max_new=40):
    text, inp = build(img, q)
    t = time.time()
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
    dt = time.time() - t
    new = out[0, inp["input_ids"].shape[1]:]
    ans = proc.decode(new, skip_special_tokens=True)
    n_img = int((inp["input_ids"] == pad_id).sum())
    return dict(ans=ans, dt=dt, n_new=len(new), n_in=inp["input_ids"].shape[1],
                n_img=n_img, peak=rss())

# 热身一次,让后面的计时不含 CUDA 初始化
ask(imgs[39769].resize((224, 168)), "Hi", 2)

# ---- 3.3 打开盖子 ----
p("== 3.3 template ==")
text, inp = build(imgs[1000], "图里有几个人,他们在做什么?")
p("template (pads collapsed):")
for line in text.split("\n"):
    n = line.count("<|image_pad|>")
    if n:
        line = line.replace("<|image_pad|>" * n, f"<|image_pad|>×{n}")
    wrap(line, 60)
for k, v in inp.items():
    p("input", k, tuple(v.shape), v.dtype)
ids = inp["input_ids"][0]
n_img = int((ids == pad_id).sum())
p(f"seq len {len(ids)} image_pad {n_img} other {len(ids)-n_img}")
p("grid_thw", inp["image_grid_thw"].tolist())

# 钩子:看 merger 的输入(视觉编码器 32 层的输出)和输出(投影后)
shapes = {}
def hook(m, a, o):
    shapes["in"] = tuple(a[0].shape); shapes["out"] = tuple(o.shape)
h = merger.register_forward_hook(hook)
with torch.no_grad():
    model(**inp)
h.remove()
p("merger in ", shapes["in"])
p("merger out", shapes["out"])

# ---- 3.2 / 3.4 / 3.5 问答 ----
QS = [
    (1000, "图里有几个人,他们在做什么?"),
    (1000, "图里有几个人戴帽子?"),
    (2153, "图里有几个人,他们在做什么?"),
    (39769, "图里有几只猫,它们在做什么?"),
    (39769, "图里有几个遥控器?"),
    # 3.4 失败探测:图里没有狗
    (39769, "图里的狗是什么颜色的?"),
]
p("== 3.2 QA ==")
for i, q in QS:
    r = ask(imgs[i], q)
    p(f"-- img {i} | {q}")
    wrap(r["ans"])
    p(f"   in={r['n_in']} img_tok={r['n_img']} new={r['n_new']}"
      f" t={r['dt']:.1f}s rss={r['peak']:.2f}GiB")

p("done")
OUT.close()
