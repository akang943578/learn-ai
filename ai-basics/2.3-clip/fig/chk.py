import matplotlib.text as mtext
def chk(fig):
    fig.canvas.draw(); r=fig.canvas.get_renderer()
    ts=[t for t in fig.findobj(mtext.Text) if t.get_visible() and t.get_text().strip()]
    bb=[(t,t.get_window_extent(r)) for t in ts]; bad=[]
    for i in range(len(bb)):
        for j in range(i+1,len(bb)):
            a,b=bb[i][1],bb[j][1]
            if min(a.x1,b.x1)-max(a.x0,b.x0)>2 and min(a.y1,b.y1)-max(a.y0,b.y0)>2: bad.append((bb[i][0].get_text()[:12],bb[j][0].get_text()[:12]))
    print("文字",len(bb),"重叠",bad[:6])
