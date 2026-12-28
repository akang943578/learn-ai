# 对应文章:开头(把图片交给纯文本模型 Qwen2.5-1.5B-Instruct)。
# 来源:写文章时的原始脚本;只加载分词器和配置,不加载模型。
# 运行:python open_demo.py,CPU 几秒。
# 输入:coco1000.jpg(COCO val2017 的 000000001000.jpg)。
from transformers import AutoTokenizer
from transformers.utils import logging
logging.set_verbosity_error()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
q = "图里有几个人,他们在做什么?"
msgs = [{"role": "user", "content": [
    {"type": "image", "image": "coco1000.jpg"},
    {"type": "text", "text": q}]}]
try:
    s = tok.apply_chat_template(msgs, tokenize=False,
                                add_generation_prompt=True)
    print("模板结果:"); print(s)
except Exception as e:
    print("模板报错:", type(e).__name__, str(e)[:60])
ids = tok(q)["input_ids"]
print("问题的 token 数:", len(ids))
print("编号:", ids[:4]); print("     ", ids[4:])
raw = open("coco1000.jpg", "rb").read()
print("图片文件字节数:", len(raw))
t = raw.decode("latin-1")
n = len(tok(t)["input_ids"])
print("把字节硬当文字切, token 数:", n)
from transformers import AutoConfig
c = AutoConfig.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
print("上下文上限:", c.max_position_embeddings)
