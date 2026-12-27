# 对应文章:第八节过拟合(1000 张训练图、784→512→512→10、60 轮)、Dropout 和权重衰减、用全部 55000 张训练的对照、Dropout 在 train()/eval() 下的输出。
# 来源:原始脚本 e3.py,原样。
# 运行:在 0.7-training 下 PYTHONPATH=. python demos/sec8_overfit.py
# 输入:./data/MNIST。输出 r3.json(画图数据)。云服务器 2 核 CPU 上约 4 分钟。
from lib import *
d=get_data();R={}
N=1000
Xs,ys=d['Xtr'][:N],d['ytr'][:N]
print("== 过拟合实验: 只用",N,"张训练图, 模型 784-512-512-10, Adam lr=1e-3, batch 100, 60 epochs",flush=True)
def go(name,**kw):
    p_drop=kw.pop('p_drop',0.0);wd=kw.pop('wd',0.0)
    m=make_model(512,p_drop=p_drop,depth=2);opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=wd)
    h=train(m,opt,d,60,bs=100,Xtr=Xs,ytr=ys,log=False);R[name]=h
    best=min(range(60),key=lambda i:h['val_loss'][i])
    print(name,"参数",sum(p.numel() for p in m.parameters()),"| 最终 训练损失",round(h['train_loss'][-1],4),"验证损失",round(h['val_loss'][-1],4),"训练准确率",round(h['train_acc'][-1],4),"验证准确率",round(h['val_acc'][-1],4),"| 验证损失最低在第",best+1,"轮 =",round(h['val_loss'][best],4),"当时验证准确率",round(h['val_acc'][best],4),flush=True)
    return m
go('plain')
go('dropout0.5',p_drop=0.5)
go('weight_decay0.5',wd=0.5)
go('dropout0.5+wd0.1',p_drop=0.5,wd=0.1)
print("plain 每 10 轮 验证损失",[round(R['plain']['val_loss'][i],3) for i in range(9,60,10)],"训练损失",[round(R['plain']['train_loss'][i],4) for i in range(9,60,10)],flush=True)
print("== 用全部 55000 张训练 同样结构 (对照)",flush=True)
m=make_model(512,depth=2);opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=0.0)
h=train(m,opt,d,5,bs=100,log=False);R['full']=h;print("full 5 轮 训练损失",[round(v,4) for v in h['train_loss']],"验证损失",[round(v,4) for v in h['val_loss']],"验证准确率",[round(v,4) for v in h['val_acc']],flush=True)
print("== train() / eval() 与 Dropout",flush=True)
torch.manual_seed(0);dm=nn.Sequential(nn.Linear(784,64),nn.ReLU(),nn.Dropout(0.5),nn.Linear(64,10));x=d['Xva'][:1]
dm.train();print("train 模式 同一输入 三次输出的第0个 logit",[round(dm(x)[0,0].item(),4) for _ in range(3)])
dm.eval();print("eval  模式 同一输入 三次输出的第0个 logit",[round(dm(x)[0,0].item(),4) for _ in range(3)])
json.dump(R,open('r3.json','w'))
print("done",flush=True)
