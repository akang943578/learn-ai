# 对应文章:第六节「同一句话,换种语言要多花几倍 token」的表和图。
# 来源:原始脚本 x1.py,原样。
# 运行:在 1.2-tokenizer 目录下先 bash get_data.sh,再 python demos/sec6_languages.py
# 输入:flores200_dataset/devtest/。需要 tiktoken。输出 x1.json(画图用)。
import tiktoken, json
D="flores200_dataset/devtest/"
langs=[("英语","eng_Latn"),("西班牙语","spa_Latn"),("法语","fra_Latn"),("德语","deu_Latn"),("印尼语","ind_Latn"),("土耳其语","tur_Latn"),("越南语","vie_Latn"),
("俄语","rus_Cyrl"),("希腊语","ell_Grek"),("中文(简)","zho_Hans"),("日语","jpn_Jpan"),("韩语","kor_Hang"),("阿拉伯语","arb_Arab"),("希伯来语","heb_Hebr"),
("泰语","tha_Thai"),("印地语","hin_Deva"),("孟加拉语","ben_Beng"),("泰米尔语","tam_Taml"),("缅甸语","mya_Mymr"),("高棉语","khm_Khmr")]
encs={n:tiktoken.get_encoding(n) for n in ["gpt2","cl100k_base","o200k_base"]}
res={}
for zh,code in langs:
    lines=open(D+code+".devtest",encoding="utf-8").read().split("\n")
    lines=[l for l in lines if l.strip()]
    assert len(lines)==1012,(code,len(lines))
    txt="\n".join(lines)
    r={"chars":len(txt),"bytes":len(txt.encode()),"sents":len(lines)}
    for n,e in encs.items(): r[n]=sum(len(e.encode(l)) for l in lines)
    res[code]=dict(zh=zh,**r)
json.dump(res,open("x1.json","w"),ensure_ascii=False,indent=1)
b=res["eng_Latn"]
print("%-8s %-9s %7s %7s | %7s %7s %7s | %6s %6s %6s"%("语言","code","字符","字节","gpt2","cl100k","o200k","gpt2x","cl100kx","o200kx"))
for code,r in res.items():
    print("%-8s %-9s %7d %7d | %7d %7d %7d | %6.2f %6.2f %6.2f"%(r["zh"],code,r["chars"],r["bytes"],r["gpt2"],r["cl100k_base"],r["o200k_base"],r["gpt2"]/b["gpt2"],r["cl100k_base"]/b["cl100k_base"],r["o200k_base"]/b["o200k_base"]))
