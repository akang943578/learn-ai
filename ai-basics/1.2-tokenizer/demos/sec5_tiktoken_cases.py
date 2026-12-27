# 对应文章:第五节「几个值得知道的现象」「数字」「数字母」里的切分例子。
# 来源:原始脚本 x4.py,原样。
# 运行:在 1.2-tokenizer 目录下 python demos/sec5_tiktoken_cases.py
# 输入:无。需要 tiktoken,第一次运行会联网下载三个编码的词表。
import tiktoken, json
E={n:tiktoken.get_encoding(n) for n in ["gpt2","cl100k_base","o200k_base"]}
def pieces(e,s): return [e.decode_single_token_bytes(t).decode("utf-8",errors="replace") for t in e.encode(s)]
out={}
print("== 1 数字怎么切")
for s in ["2024","12345678","1234567890123","3.14159","1,000,000"," 1234"]:
    print(repr(s),{n:pieces(e,s) for n,e in E.items()})
print("== 2 同一个词,不同写法")
for s in ["hello","Hello"," hello"," Hello","HELLO","hello world","helloworld"]:
    print(repr(s),{n:(len(e.encode(s)),pieces(e,s)) for n,e in E.items() if n!="gpt2"})
print("== 3 末尾空格")
for s in ["The capital of France is","The capital of France is "]:
    print(repr(s),{n:pieces(e,s)[-3:] for n,e in E.items() if n!="gpt2"})
print("== 4 缩进与代码")
code="def f(x):\n        return x + 1\n"
for n,e in E.items(): print(n,len(e.encode(code)),pieces(e,code))
print("== 5 常见字符串")
for s in ["unbelievably","strawberry","How many r in strawberry?","ChatGPT","tokenization","antidisestablishmentarianism","SolidGoldMagikarp"]:
    print(repr(s),{n:pieces(e,s) for n,e in E.items()})
print("== 6 中文")
for s in ["你好,世界","人工智能","今天天气很好","我喜欢吃苹果"]:
    print(repr(s),{n:(len(e.encode(s)),pieces(e,s)) for n,e in E.items()})
print("== 7 emoji / 稀有字")
for s in ["😀","👨‍👩‍👧","𠮷","\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35"]:
    print(repr(s),{n:(len(s.encode()),len(e.encode(s))) for n,e in E.items()})
