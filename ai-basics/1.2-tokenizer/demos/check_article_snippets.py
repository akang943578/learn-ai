# 对应文章:第二节手算例子和往返验证、第四节预切分例子、第五节 tiktoken 片段、第六节部分语言倍数。
# 来源:写文章时核对文章里代码块的原始脚本 art_test.py。只改了数据路径(改成当前目录),
#       并把 import bpe_plain_article 改成 import bpe(仓库里文章最小版叫 bpe.py)。
# 运行:在 1.2-tokenizer 目录下先 bash get_data.sh,再 PYTHONPATH=. python demos/check_article_snippets.py
# 输入:input.txt、flores200_dataset/。约 1 分钟。
import sys
import bpe as P
import bpe_article as B
import bpe2

print("== 1 最小版,玩具例子")
t = "aaabdaaabac"
m = P.train(t, 259)
print(m)
ids = P.encode(t, m)
print(ids, repr(P.decode(ids, m)))

print("== 2 带预切分的版本与实验用版本是否一致")
text = open("input.txt").read()[:150000]
a = B.train(text, 256 + 100)
b = bpe2.train(text, 256 + 100)
print("合并表完全一致:", a == b, len(a))
print(B.re.findall(B.PAT, "Hello, world! It's 2024."))
print(B.re.findall(B.PAT, "dog. dog, dog!"))

print("== 3 最小版在小语料上能不能往返")
s = "the cat sat on the mat. the cat ran."
m2 = P.train(s, 256 + 20)
e = P.encode(s, m2)
print(len(s.encode()), "字节 ->", len(e), "token,往返一致:", P.decode(e, m2) == s)

print("== 4 tiktoken 片段")
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
ids = enc.encode("tokenization is fun")
print(ids)
print([enc.decode_single_token_bytes(i) for i in ids])
print(repr(enc.decode(ids)))

print("== 5 数各语言的 token 数")
enc = tiktoken.get_encoding("cl100k_base")
def count(code):
    lines = [l for l in open(f"flores200_dataset/devtest/{code}.devtest", encoding="utf-8").read().split("\n") if l.strip()]
    return sum(len(enc.encode(l)) for l in lines)
base = count("eng_Latn")
print("eng_Latn", base)
for code in ["spa_Latn", "zho_Hans", "hin_Deva", "mya_Mymr"]:
    print(code, round(count(code) / base, 2))
