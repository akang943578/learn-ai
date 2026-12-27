# 对应文章:第六节「动量:带着惯性走」的狭长山谷实验 f = 0.5 × (x² + 100 y²)。
# 来源:原始脚本 e5.py。原始文件里动量那组还是学习率 0.019;文章和当时保存的结果(toy.json 里的键名是 'SGD+动量 lr=0.004 β=0.9')用的是 0.004,
#       所以把这一组的学习率和名字改成 0.004,其余原样(Adam 那一行文章没有用到,保留)。
# 运行:在 0.7-training 下 python demos/sec6_momentum_toy.py
# 输入:无。输出 toy.json(画图数据)。
import torch,json
def f(p): return 0.5*(p[0]**2+100*p[1]**2)
def run(mk,steps=60):
    p=torch.tensor([-4.,1.],requires_grad=True);opt=mk([p]);tr=[p.detach().clone().tolist()];ls=[f(p).item()]
    for i in range(steps):
        opt.zero_grad();l=f(p);l.backward();opt.step();tr.append(p.detach().tolist());ls.append(f(p).item())
    return tr,ls
cfg={'SGD lr=0.019':lambda p:torch.optim.SGD(p,lr=0.019),'SGD+动量 lr=0.004 β=0.9':lambda p:torch.optim.SGD(p,lr=0.004,momentum=0.9),'Adam lr=0.3':lambda p:torch.optim.Adam(p,lr=0.3)}
R={}
for n,mk in cfg.items():
    tr,ls=run(mk);R[n]=(tr,ls);first=next((i for i,v in enumerate(ls) if v<0.01),None)
    print(n,"第10步损失",round(ls[10],4),"第30步",round(ls[30],5),"第60步",round(ls[60],6),"首次<0.01",first,"终点",[round(v,3) for v in tr[-1]])
json.dump(R,open('toy.json','w'))
# SGD at lr 0.021 (超过 2/100)
tr,ls=run(lambda p:torch.optim.SGD(p,lr=0.021),steps=20);print("SGD lr=0.021 损失",[round(v,1) for v in ls[:12]])
