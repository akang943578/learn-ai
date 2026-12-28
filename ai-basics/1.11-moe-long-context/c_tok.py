# 对应文章:4.1 小节(GPT-2 分词器数三份文本的 token 数)。
# 来源:写文章时的原始脚本,只加了文件头注释、把路径改成相对路径。
# 运行:在本目录下 python c_tok.py [中文文本文件]
# 输入:input.txt(tinyshakespeare);中文文本默认读 zh.txt(文章用的是 1.8 正文里的汉字和中文标点);仓库里全部 .py。gpt2 分词器。
# 用 GPT-2 分词器数几份真实文本的 token 数,换算「每 token 几个字符」
import os, sys, glob, re
os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import GPT2TokenizerFast
tok = GPT2TokenizerFast.from_pretrained("gpt2")
def n(s): return len(tok(s)["input_ids"])
en = open("input.txt").read()
zh = open(sys.argv[1] if len(sys.argv) > 1 else "zh.txt").read()
zh = "".join(re.findall(r"[\u4e00-\u9fff,。:、;「」()]", zh))
code = ""
for f in sorted(glob.glob("../../**/*.py", recursive=True)):
    code += open(f).read()
print("文本 字符数 token数 字符/token")
for name, s in [("莎士比亚英文", en), ("中文段落", zh), ("仓库py代码", code)]:
    c, t = len(s), n(s)
    print(name, c, t, round(c / t, 2))
