# 对应文章:5.3 小节(滑动窗口一层层往回能看多远)。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 python reach.py
# 输入:无。几秒。
# 滑动窗口层叠:最后一个 token 每多一层能看到多远
T=12; W=4
seen={T-1}
print("T=%d W=%d, token %d"%(T,W,T-1))
for layer in range(1,4):
    seen={j for i in seen for j in range(max(0,i-W+1),i+1)}
    print("layer %d: sees %d..%d (%d tokens)"%(layer,min(seen),T-1,len(seen)))
print("Mistral: W=4096 x 32 layers =",4096*32)
