# 对应文章:第二节「这 10 个打分是谁打的、怎么打的、为什么正确答案要高」(测试集第 0 张图在训练前后的打分、损失对得分的梯度、走一步 SGD)。
# 来源:原始脚本 e6.py。最后两行保存画图数据的路径原来是写文章时机器上的临时目录,改成当前目录的 s.json、x.npy,其余原样。
# 运行:在 0.7-training 下先跑 demos/sec5_7_baseline_opt_lr.py 得到 baseline.pt,再 PYTHONPATH=. python demos/sec2_scores.py
# 输入:./data/MNIST、baseline.pt。
from lib import *
d=get_data()
x=d['Xte'][0:1];yt=d['yte'][0].item();print("测试集第 0 张图 真实标签",yt)
m0=make_model(128);m1=make_model(128);m1.load_state_dict(torch.load('baseline.pt'))
def detail(m,name):
    m.eval()
    with torch.no_grad():
        h=F.relu(m[0](x));lg=m[2](h);p=F.softmax(lg,1)
    print(f"--- {name}")
    print("隐藏层 128 个数(ReLU 之后)里非零个数",int((h>0).sum()),"前 6 个",[round(v,3) for v in h[0,:6].tolist()])
    W=m[2].weight;b=m[2].bias
    k=yt
    terms=(W[k]*h[0]);print(f"数字{k}对应的那一行权重 前3个",[round(v,3) for v in W[k,:3].tolist()],"前3项乘积",[round(v,3) for v in terms[:3].tolist()],"128 项之和",round(terms.sum().item(),4),"偏置",round(b[k].item(),4),"得分 =",round(terms.sum().item()+b[k].item(),4),"模型输出",round(lg[0,k].item(),4))
    print("10 个得分",[round(v,2) for v in lg[0].tolist()]);print("10 个概率",[round(v,3) for v in p[0].tolist()]);print("答案(最高分)",lg.argmax(1).item(),"正确答案的概率",round(p[0,yt].item(),4),"损失",round(-p[0,yt].log().item(),4))
    return lg.detach(),p.detach()
l0,p0=detail(m0,"训练前");l1,p1=detail(m1,"训练后")
print("== 损失对 10 个得分的梯度")
m0.train();lg=m0(x);lg.retain_grad();loss=F.cross_entropy(lg,torch.tensor([yt]));loss.backward()
onehot=F.one_hot(torch.tensor([yt]),10).float();sm=F.softmax(lg.detach(),1)
print("autograd 梯度",[round(v,3) for v in lg.grad[0].tolist()]);print("softmax - one-hot",[round(v,3) for v in (sm-onehot)[0].tolist()])
print("正确类的梯度为负(降低损失需要增大它的得分),其余为正")
w_before=m0[2].weight.detach().clone();opt=torch.optim.SGD(m0.parameters(),lr=0.1);opt.step()
print("一步后 正确类得分",round(m0(x)[0,yt].item(),3),"之前",round(lg[0,yt].item(),3),"| 其他类得分变化",[round(v,3) for v in (m0(x)-lg.detach())[0].tolist()])
json.dump(dict(l0=l0[0].tolist(),p0=p0[0].tolist(),l1=l1[0].tolist(),p1=p1[0].tolist(),g=(sm-onehot)[0].tolist(),y=yt),open('s.json','w'))
import numpy as np;np.save('x.npy',d['raw'].numpy()[0] if False else d['rawte'][0].numpy())
