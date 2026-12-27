# 对应文章:第五节基线训练(SGD 学习率 0.1,10 轮,测试集)、第六节 MNIST 上的优化器对比、第七节学习率对比。
# 来源:原始脚本 e2.py,原样。
# 运行:在 0.7-training 下 PYTHONPATH=. python demos/sec5_7_baseline_opt_lr.py
# 输入:./data/MNIST。输出 baseline.pt(第二节打分和第九节要用)和 r2.json(画图数据)。云服务器 2 核 CPU 上约 2.5 分钟。
from lib import *
d=get_data();R={}
print("== A 基线: SGD lr=0.1, batch 64, 10 epochs, 784-128-10",flush=True)
m=make_model(128);opt=torch.optim.SGD(m.parameters(),lr=0.1)
t=time.time();h=train(m,opt,d,10);R['baseline']=h;print("用时",round(time.time()-t,1),"秒",flush=True)
tl,ta=evaluate(m,d['Xte'],d['yte']);print("测试集 损失",round(tl,4),"准确率",round(ta,4),flush=True);R['baseline_test']=[tl,ta]
torch.save(m.state_dict(),'baseline.pt')
print("== B 优化器对比 5 epochs",flush=True)
for name,mk in [('SGD lr=0.01',lambda p:torch.optim.SGD(p,lr=0.01)),('SGD+momentum 0.9 lr=0.01',lambda p:torch.optim.SGD(p,lr=0.01,momentum=0.9)),('Adam lr=0.001',lambda p:torch.optim.Adam(p,lr=0.001))]:
    m=make_model(128);h=train(m,mk(m.parameters()),d,5,log=False);R['opt:'+name]=h
    print(name,"每轮验证准确率",[round(a,4) for a in h['val_acc']],"最终训练损失",round(h['train_loss'][-1],4),flush=True)
print("== C 学习率对比 SGD 5 epochs",flush=True)
for lr in [0.001,0.01,0.1,1.0,3.0]:
    m=make_model(128);h=train(m,torch.optim.SGD(m.parameters(),lr=lr),d,5,log=False);R[f'lr:{lr}']=h
    print("lr",lr,"每轮验证损失",[round(a,3) for a in h['val_loss']],"验证准确率",[round(a,4) for a in h['val_acc']],flush=True)
json.dump(R,open('r2.json','w'))
print("done",flush=True)
