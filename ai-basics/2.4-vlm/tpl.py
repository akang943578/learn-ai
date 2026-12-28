# 对应文章:2.4 第一节 1.4(聊天模板里的图片占位)、1.5(图像 token 数)。
# 来源:写文章时的原始脚本;只下载 Qwen2-VL-2B-Instruct 的分词器和预处理配置,不下载权重。
# 运行:python tpl.py(CPU 即可,约 1 分钟)
# 输入:同目录 coco1000.jpg(COCO val2017 第 1000 号图片,640×480)。
from transformers import AutoProcessor
from PIL import Image

M = "Qwen/Qwen2-VL-2B-Instruct"
proc = AutoProcessor.from_pretrained(M)
tok = proc.tokenizer
img = Image.open("coco1000.jpg").convert("RGB")
q = "图里有几个人,他们在做什么?"
msgs = [{"role": "user", "content": [
    {"type": "image"}, {"type": "text", "text": q}]}]
text = proc.apply_chat_template(msgs, add_generation_prompt=True)
print("== 套模板后的文本(图片还没展开)")
print(text)

for t in ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]:
    print(f"{t:18s} 编号 {tok.convert_tokens_to_ids(t)}")

enc = proc(text=[text], images=[img], return_tensors="pt")
ids = enc["input_ids"][0].tolist()
pad = tok.convert_tokens_to_ids("<|image_pad|>")
n_img = ids.count(pad)
print("== 处理 640x480 图片之后")
print("序列总长", len(ids), "其中 image_pad", n_img,
      "其余", len(ids) - n_img)
print("image_grid_thw", enc["image_grid_thw"].tolist())
print("pixel_values 形状", tuple(enc["pixel_values"].shape))
s = tok.decode(ids)
i, j = s.find("<|vision_start|>"), s.find("<|vision_end|>")
print("展开后开头:", s[:i + 16 + 13 * 3] + " ...")
print("展开后结尾: ..." + s[j - 13 * 2:j + 14])
print("在 vision_start 之后、vision_end 之前全是 image_pad:",
      set(ids[ids.index(pad):ids.index(pad) + n_img]) == {pad})

print("== 不同尺寸的图像 token 数")
print(f"{'原图':>10s} {'缩放后':>10s} {'网格':>9s} {'token':>6s}")
for w, h in [(224, 224), (336, 336), (640, 480), (1280, 960),
             (1920, 1080), (4032, 3024)]:
    im = Image.new("RGB", (w, h), "white")
    e = proc(text=["<|vision_start|><|image_pad|><|vision_end|>"],
             images=[im], return_tensors="pt")
    t, gh, gw = e["image_grid_thw"][0].tolist()
    n = e["input_ids"][0].tolist().count(pad)
    print(f"{w:>5d}x{h:<4d} {gw*14:>5d}x{gh*14:<4d} {gh:>4d}x{gw:<4d}"
          f" {n:>6d}")
