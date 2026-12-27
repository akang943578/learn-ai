# 对应文章:第一节数据与预处理、第二节模型与参数个数、未训练时的水平,第四节「先手动走一步」(前向、损失、梯度、更新、同一批连走 20 步)。
# 来源:原始脚本 e1.py,原样。
# 运行:在 0.7-training 下先 bash get_data.sh,再 PYTHONPATH=. python demos/sec1_4_data_one_step.py
# 输入:./data/MNIST。几秒钟。
from lib import *
import collections
d=get_data()
print("== 1 数据")
print("训练",d['Xtr'].shape,"验证",d['Xva'].shape,"测试",d['Xte'].shape)
print("原始像素范围",d['raw'].min().item(),d['raw'].max().item(),"训练集均值 std",round(d['mean'],4),round(d['std'],4))
print("标准化后 训练均值",round(d['Xtr'].mean().item(),4),"std",round(d['Xtr'].std().item(),4),"范围",round(d['Xtr'].min().item(),3),round(d['Xtr'].max().item(),3))
print("训练集各类数量",sorted(collections.Counter(d['ytr'].tolist()).items()))
print("标签示例",d['ytr'][:10].tolist())
print("== 2 模型")
m=make_model(128)
print(m);print("参数",sum(p.numel() for p in m.parameters()),"= 784*128+128 +128*10+10 =",784*128+128+128*10+10)
l,a=evaluate(m,d['Xva'],d['yva']);print("未训练时 验证损失",round(l,4),"准确率",round(a,4),"ln10",round(math.log(10),4))
print("== 3 单步")
opt=torch.optim.SGD(m.parameters(),lr=0.1)
xb,yb=d['Xtr'][:64],d['ytr'][:64]
print("batch",xb.shape,yb.shape)
logits=m(xb);print("logits",logits.shape,"第一个样本",[round(v,3) for v in logits[0].tolist()])
pr=F.softmax(logits,1);print("softmax 第一个样本",[round(v,3) for v in pr[0].tolist()],"和",round(pr[0].sum().item(),4),"真实标签",yb[0].item())
loss=F.cross_entropy(logits,yb);print("损失",round(loss.item(),4),"手算 -mean(log p[真]) =",round(-pr[torch.arange(64),yb].log().mean().item(),4))
opt.zero_grad();loss.backward()
for n,p in m.named_parameters(): print(n,tuple(p.shape),"梯度形状",tuple(p.grad.shape),"梯度范数",round(p.grad.norm().item(),4))
w0=m[0].weight.detach().clone();opt.step();print("参数变化(第一层权重)最大",round((m[0].weight-w0).abs().max().item(),5),"= lr*梯度 校验",round((0.1*m[0].weight.grad).abs().max().item(),5))
print("同一批 更新后损失",round(F.cross_entropy(m(xb),yb).item(),4))
print("连续 20 步(同一批)损失")
ls=[]
for i in range(20):
    loss=F.cross_entropy(m(xb),yb);opt.zero_grad();loss.backward();opt.step();ls.append(round(loss.item(),3))
print(ls)
