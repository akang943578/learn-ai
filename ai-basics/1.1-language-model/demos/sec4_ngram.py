# 对应文章:第四节「看得更远:n-gram」的表格、生成文字,以及第三节困惑度里的数。
# 来源:写文章时的原始脚本 e1.py。只改了一处:读的文件名 shk.txt 换成 input.txt(两个文件内容逐字节相同)。
# 运行:在 1.1-language-model 目录下先 bash get_data.sh,再 python demos/sec4_ngram.py
# 输入:input.txt。输出:e1.json、M.npy(bigram 计数表,demos/sec1_5_checks.py 要用)。纯 Python 计数,整理时在云服务器上不到 1 分钟。
import numpy as np, collections, json, random, math
text=open('input.txt').read()
chars=sorted(set(text));V=len(chars);s2i={c:i for i,c in enumerate(chars)};i2s=chars
data=np.array([s2i[c] for c in text]);cut=int(len(data)*0.9);tr,te=data[:cut],data[cut:]
print('V',V,'len',len(data),'train',len(tr),'test',len(te))
print('chars',repr(''.join(chars)))
res={}
tabs={}
def build(n):
    t=collections.defaultdict(collections.Counter)
    for i in range(n,len(tr)):
        t[tuple(tr[i-n:i])][tr[i]]+=1
    return t
def loss(t,n,arr,k):
    tot=0;unseen=0;N=0
    for i in range(n,len(arr)):
        c=t.get(tuple(arr[i-n:i]))
        if c is None: unseen+=1;p=1/V
        else:
            s=sum(c.values()) if not hasattr(c,'_s') else c._s
            p=(c.get(arr[i],0)+k)/(tabsum[id(c)]+k*V)
        tot-=math.log(p);N+=1
    return tot/N,unseen/N
tabsum={}
for n in range(0,6):
    t=build(n);tabs[n]=t
    for c in t.values(): tabsum[id(c)]=sum(c.values())
    best=None
    for k in (1,0.1,0.01,0.001):
        l,u=loss(t,n,te,k)
        if best is None or l<best[0]: best=(l,u,k)
    ltr,_=loss(t,n,tr[:200000],best[2])
    res[n]=dict(ctxs=len(t),test=best[0],unseen=best[1],k=best[2],train=ltr)
    print(n,res[n],flush=True)
random.seed(1)
def sample(n,length=300,seed='First Citizen:\n'):
    out=[s2i[c] for c in seed]
    for _ in range(length):
        for m in range(n,-1,-1):
            c=tabs[m].get(tuple(out[len(out)-m:]) if m>0 else ())
            if c: break
        ks=list(c.keys());w=[c[x] for x in ks]
        out.append(random.choices(ks,w)[0])
    return ''.join(i2s[i] for i in out)
smp={n:sample(n) for n in (0,1,2,3,5)}
for n,s in smp.items(): print('=== n',n);print(s)
json.dump(dict(res=res,smp=smp,chars=chars),open('e1.json','w'),ensure_ascii=False)
# bigram matrix
M=np.zeros((V,V))
for (a,),c in tabs[1].items():
    for b,v in c.items(): M[a,b]=v
np.save('M.npy',M)
