# 对应文章:第九节「看看模型错在哪」(测试集准确率、各数字准确率、最常混淆的几对、答错时的把握)。
# 来源:原始脚本 e4.py 的前 16 行,原样。e4.py 后半段是一个早期版本的山谷实验(f = 0.5 × (x² + 20 y²)),文章没有用,而且会覆盖 toy.json,所以没有收进来;文章用的山谷实验见 sec6_momentum_toy.py。
# 运行:在 0.7-training 下先跑 demos/sec5_7_baseline_opt_lr.py 得到 baseline.pt,再 PYTHONPATH=. python demos/sec9_errors.py
# 输入:./data/MNIST、baseline.pt。输出 cm.npy、wrong.pt(画图数据)。
from lib import *
import numpy as np
d=get_data()
m=make_model(128);m.load_state_dict(torch.load('baseline.pt'));m.eval()
with torch.no_grad(): lg=m(d['Xte']);pr=F.softmax(lg,1)
pred=lg.argmax(1);y=d['yte']
print("测试准确率",(pred==y).float().mean().item(),"错误数",(pred!=y).sum().item())
cm=np.zeros((10,10),int)
for a,b in zip(y.tolist(),pred.tolist()): cm[a,b]+=1
np.save('cm.npy',cm)
print("每类准确率",[round(cm[i,i]/cm[i].sum(),3) for i in range(10)])
off=[(cm[i,j],i,j) for i in range(10) for j in range(10) if i!=j];off.sort(reverse=True);print("最常混淆的 (次数,真实,预测)",off[:6])
wrong=(pred!=y).nonzero().flatten()
conf=pr[wrong,pred[wrong]];print("错误样本里 模型对自己答案的平均把握",round(conf.mean().item(),3),"正确样本平均把握",round(pr[(pred==y).nonzero().flatten(),pred[(pred==y)]].mean().item(),3))
print("最自信的错误 前5 把握",[round(v,3) for v in conf.sort(descending=True).values[:5].tolist()])
torch.save(dict(wrong=wrong,pred=pred,conf=pr.max(1).values),'wrong.pt')
