# 对应文章:2.3 第一节 1.3(两个编码器各出一个向量,再各乘一个矩阵投到同一个 512 维空间)。
# 来源:写文章时的原始脚本;模型是 Hugging Face 上的 openai/clip-vit-base-patch32(约 600 MB)。
# 运行:python shapes.py giraffe.jpg(CPU 十几秒,不含下载模型)。
# 输入:一张图片;giraffe.jpg 来自 Wikimedia Commons,Giles Laurent 摄,CC BY-SA 4.0。
import sys
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

name = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(name).eval()
proc = CLIPProcessor.from_pretrained(name)
texts = ["a photo of a giraffe.", "a photo of a cat."]
inp = proc(text=texts, images=Image.open(sys.argv[1]).convert("RGB"),
           return_tensors="pt", padding=True)

with torch.no_grad():
    v = model.vision_model(pixel_values=inp["pixel_values"])
    t = model.text_model(input_ids=inp["input_ids"],
                         attention_mask=inp["attention_mask"])
    img = model.visual_projection(v.pooler_output)   # 768 -> 512
    txt = model.text_projection(t.pooler_output)     # 512 -> 512

print("图片输入:", tuple(inp["pixel_values"].shape))
print("图像编码器全部 token:", tuple(v.last_hidden_state.shape))
print("图像编码器输出向量:", tuple(v.pooler_output.shape))
print("图像投影矩阵:", tuple(model.visual_projection.weight.T.shape))
print("图像最终向量:", tuple(img.shape))
print("文字 token 编号:", tuple(inp["input_ids"].shape))
print("文本编码器输出向量:", tuple(t.pooler_output.shape))
print("文本投影矩阵:", tuple(model.text_projection.weight.T.shape))
print("文字最终向量:", tuple(txt.shape))
img = img / img.norm(dim=-1, keepdim=True)
txt = txt / txt.norm(dim=-1, keepdim=True)
for s, c in zip(texts, (img @ txt.T)[0]):
    print(f"余弦相似度 {s:<22s} {c.item():.3f}")
n = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
print(f"参数(百万): 图像 {n(model.vision_model):.1f},"
      f" 文本 {n(model.text_model):.1f}, 全部 {n(model):.1f}")
