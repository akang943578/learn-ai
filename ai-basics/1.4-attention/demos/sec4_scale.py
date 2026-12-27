# 对应文章:第四节「点积为什么会很大」「点积太大,softmax 会怎样」「梯度的实验」。
# 来源:原始脚本 scale.py,原样。
# 运行:在 1.4-attention 目录下 python demos/sec4_scale.py。不需要输入,CPU 上约几秒,会写 scale.json(画图用,不提交)。
import torch, math, json
torch.manual_seed(0)
res=[]
ent=lambda p:float(-(p*torch.log(p+1e-12)).sum(-1).mean())
for d in [4,16,64,256,1024]:
    q=torch.randn(20000,d); k=torch.randn(20000,d); s=(q*k).sum(-1)
    Q=torch.randn(2000,1,d); K=torch.randn(2000,10,d)
    sc=(Q@K.transpose(1,2)).squeeze(1)
    p=torch.softmax(sc,-1); p2=torch.softmax(sc/math.sqrt(d),-1)
    r=dict(d=d,var=float(s.var()),std=float(s.std()),maxp=float(p.max(-1).values.mean()),maxp_s=float(p2.max(-1).values.mean()),ent=ent(p),ent_s=ent(p2),std_s=float((s/math.sqrt(d)).std()))
    res.append(r); print({k:round(v,3) for k,v in r.items()})
print("10 个 key 均匀时:最大概率 0.1, 熵 ln10 =",round(math.log(10),3))
for d in [4,64,1024]:
    sc=(torch.randn(1000,1,d)@torch.randn(1000,10,d).transpose(1,2)).squeeze(1).requires_grad_()
    torch.softmax(sc,-1)[:,0].sum().backward(); g1=float(sc.grad.abs().mean())
    sc2=(sc.detach()/math.sqrt(d)).requires_grad_(); torch.softmax(sc2,-1)[:,0].sum().backward(); g2=float(sc2.grad.abs().mean())
    print("d",d,"对得分的梯度均值 不缩放",round(g1,5),"缩放后",round(g2,5))
json.dump(res,open("scale.json","w"))
