# 对应文章:第五节「换成神经网络」:神经网络版 bigram(小批量)、看前 3 个和前 8 个字符的 MLP,以及生成文字。
# 来源:写文章时的原始脚本 e2.py。只改了一处:读的文件名 shk.txt 换成 input.txt(两个文件内容逐字节相同)。
#   文章第五节的 class MLP 代码块是这里 MLP 类的讲解版,属性名不同(emb/net 对应这里的 e/f),结构和参数完全一样。
# 运行:在 1.1-language-model 目录下先 bash get_data.sh,再 python demos/sec5_mlp.py
# 输入:input.txt。输出:e2.json、e2s.json、bigW.pt。2 核 CPU 上约 3 分钟。
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, json, time
torch.manual_seed(0)
text=open('input.txt').read();chars=sorted(set(text));V=len(chars);s2i={c:i for i,c in enumerate(chars)}
data=torch.tensor([s2i[c] for c in text]);cut=int(len(data)*.9);tr,te=data[:cut],data[cut:]
def mk(arr,n):
    idx=torch.arange(n,len(arr));X=torch.stack([arr[idx-n+j] for j in range(n)],1);return X,arr[idx]
out={}
def run(name,n,make,steps,lr,bs=512):
    Xtr,Ytr=mk(tr,n);Xte,Yte=mk(te,n);m=make();opt=torch.optim.Adam(m.parameters(),lr=lr);curve=[]
    t0=time.time()
    for s in range(steps+1):
        if s%250==0:
            with torch.no_grad(): l=F.cross_entropy(m(Xte),Yte).item()
            curve.append((s,l));print(name,s,round(l,4),flush=True)
        ix=torch.randint(0,len(Xtr),(bs,));loss=F.cross_entropy(m(Xtr[ix]),Ytr[ix]);opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        ltr=F.cross_entropy(m(Xtr[:100000]),Ytr[:100000]).item();lte=F.cross_entropy(m(Xte),Yte).item()
    params=sum(p.numel() for p in m.parameters())
    out[name]=dict(train=ltr,test=lte,params=params,curve=curve,sec=time.time()-t0);print(name,out[name]['train'],lte,params,flush=True);return m
class Bi(nn.Module):
    def __init__(s): super().__init__();s.W=nn.Parameter(torch.zeros(V,V))
    def forward(s,x): return s.W[x[:,0]]
bi=run('bigram',1,Bi,3000,0.05)
torch.save(bi.W.detach(),'bigW.pt')
class MLP(nn.Module):
    def __init__(s,n,d=16,h=256):
        super().__init__();s.e=nn.Embedding(V,d);s.f=nn.Sequential(nn.Linear(n*d,h),nn.Tanh(),nn.Linear(h,V))
    def forward(s,x): return s.f(s.e(x).flatten(1))
m3=run('mlp3',3,lambda:MLP(3),6000,0.003)
m8=run('mlp8',8,lambda:MLP(8),6000,0.003)
json.dump(out,open('e2.json','w'))
i2s=chars
def gen(m,n,seed='First Citizen:\n',L=300):
    torch.manual_seed(3);o=[s2i[c] for c in seed]
    for _ in range(L):
        x=torch.tensor([o[-n:]]) ;p=F.softmax(m(x),-1);o.append(torch.multinomial(p,1).item())
    return ''.join(i2s[i] for i in o)
sm={'bigram':gen(bi,1),'mlp3':gen(m3,3),'mlp8':gen(m8,8)}
json.dump(sm,open('e2s.json','w'),ensure_ascii=False)
for k,v in sm.items(): print('===',k);print(v)
