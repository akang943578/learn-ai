# 对应文章:2.4 第一节 1.4(序列里文字 token 和图像 token 各占多少)。
# 来源:写文章时的原始脚本,只用 Qwen2-VL-2B-Instruct 的分词器。
# 运行:python cnt.py(CPU,几秒)
# 输入:同目录 coco1000.jpg。
from transformers import AutoProcessor
from PIL import Image
proc = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")
tok = proc.tokenizer
msgs = [{"role": "user", "content": [{"type": "image"},
        {"type": "text", "text": "图里有几个人,他们在做什么?"}]}]
text = proc.apply_chat_template(msgs, add_generation_prompt=True)
img = Image.open("coco1000.jpg").convert("RGB")
ids = proc(text=[text], images=[img])["input_ids"][0]
ids = list(ids)
vs = tok.convert_tokens_to_ids("<|vision_start|>")
ve = tok.convert_tokens_to_ids("<|vision_end|>")
a, b = ids.index(vs), ids.index(ve)
print("vision_start 之前", a, "个 token")
print("两个标记之间", b - a - 1, "个")
print("vision_end 之后", len(ids) - b - 1, "个")
q = tok("图里有几个人,他们在做什么?")["input_ids"]
print("问题本身", len(q), "个:", [tok.decode([i]) for i in q])
