# 对应文章:第五节「tiktoken 用起来很简单」。
# 来源:文章第五节的代码块,原样。
# 运行:在 1.2-tokenizer 目录下 python demos/sec5_tiktoken_basic.py
# 输入:无。需要 tiktoken,第一次运行会联网下载 cl100k_base 的词表。
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
ids = enc.encode("tokenization is fun")
print(ids)                                          # [5963, 2065, 374, 2523]
print([enc.decode_single_token_bytes(i) for i in ids])   # [b'token', b'ization', b' is', b' fun']
print(enc.decode(ids))                              # tokenization is fun
