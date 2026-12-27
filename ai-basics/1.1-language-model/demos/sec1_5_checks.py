# 对应文章:第一节(手算迷你例子、几个字符后面的概率)、第二节(the king 的概率)、第四节(th 后面的概率)、
#   第五节第一步(one-hot @ W 等于查表、全量数据训练 3000 步的神经网络版 bigram 和计数法对比),以及各模型的困惑度。
# 来源:写文章时的原始脚本 e3.py。只改了一处:读的文件名 shk.txt 换成 input.txt(两个文件内容逐字节相同)。
# 运行:在 1.1-language-model 目录下先 bash get_data.sh,再 python demos/sec4_ngram.py(生成 M.npy),再 python demos/sec1_5_checks.py
# 输入:input.txt、M.npy。输出:P.npy(bigram 概率表)。
import numpy as np, torch, json, math, collections
text=open('input.txt').read();chars=sorted(set(text));V=len(chars);s2i={c:i for i,c in enumerate(chars)}
M=np.load('M.npy')
def show(c,k=6):
    r=M[s2i[c]];p=r/r.sum();o=np.argsort(-p)[:k];print(repr(c),int(r.sum()),[(chars[i],round(float(p[i]),3)) for i in o])
for c in ['q','t',' ','h','.']: show(c)
# tiny hand example
tiny="the cat sat. the cat ran."
cnt=collections.Counter(zip(tiny,tiny[1:]))
print('tiny',len(tiny),[(a+b,v) for (a,b),v in cnt.items() if a=='t' or a=='a'])
c=collections.Counter(tiny[i+1] for i in range(len(tiny)-1) if tiny[i]=='a');print('after a',c)
c=collections.Counter(tiny[i+1] for i in range(len(tiny)-1) if tiny[i]=='t');print('after t',c)
# trigram th
txt=text
c=collections.Counter(txt[i+2] for i in range(len(txt)-2) if txt[i:i+2]=='th');tot=sum(c.values());print('th->',tot,[(k,round(v/tot,3)) for k,v in c.most_common(6)])
c=collections.Counter(txt[i+2] for i in range(len(txt)-2) if txt[i:i+2]=='e ');tot=sum(c.values());print('"e "->',tot,[(k,round(v/tot,3)) for k,v in c.most_common(6)])
# full-batch softmax regression on counts == normalized counts?
Mt=torch.tensor(M,dtype=torch.float32);N=Mt.sum()
W=torch.zeros(V,V,requires_grad=True);opt=torch.optim.Adam([W],lr=0.1)
for s in range(3001):
    lp=torch.log_softmax(W,1);loss=-(Mt*lp).sum()/N;opt.zero_grad();loss.backward();opt.step()
    if s%1000==0: print('step',s,loss.item())
P=torch.softmax(W,1).detach().numpy();Pc=M/np.maximum(M.sum(1,keepdims=True),1)
mask=M.sum(1)>0
print('max abs diff on frequent rows',np.abs(P-Pc)[M.sum(1)>1000].max())
ml=-(M*np.log(np.maximum(Pc,1e-12))).sum()/M.sum();print('count ML train loss',ml)
# one-hot matmul equals lookup
x=s2i['q'];oh=torch.zeros(V);oh[x]=1;print('onehot@W == W[q]',torch.allclose(oh@W.detach(),W.detach()[x]))
print('perplex',{k:round(math.exp(v),1) for k,v in {'uniform':math.log(V),'ctx0':3.347,'ctx1':2.482,'ctx2':2.046,'ctx3':1.784,'ctx4':1.770,'ctx5':2.007,'mlp3':1.871,'mlp8':1.799}.items()})
# sentence log-prob example with bigram probs
s="the king";lp=0
for a,b in zip(s,s[1:]):
    p=Pc[s2i[a],s2i[b]];lp+=-math.log(p);print(a+b,round(float(p),4))
print('sum nll',lp,'per char',lp/(len(s)-1))
np.save('P.npy',Pc)
