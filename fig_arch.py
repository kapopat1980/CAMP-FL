import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig,ax=plt.subplots(figsize=(11,6.2)); ax.set_xlim(0,110); ax.set_ylim(0,62); ax.axis('off')
def box(x,y,w,h,t,fc,fs=9,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.2",fc=fc,ec='#2b2b2b',lw=1))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,weight='bold' if bold else 'normal',wrap=True)
def arr(a,b,t='',c='#333',ls='-'):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,color=c,lw=1.3,linestyle=ls))
    if t: ax.text((a[0]+b[0])/2+0.8,(a[1]+b[1])/2,t,fontsize=8,color=c)
# server
box(35,50,40,9,"Server: meta-initialisation $w=(\\phi,h_g)$\n$w \\leftarrow w+\\beta\\,\\sum_i p_i\\,(w_i-w)$",'#d9ecec',9.5,True)
# device frame
ax.add_patch(FancyBboxPatch((2,1),106,42,boxstyle="round,pad=0.4,rounding_size=2",fc='#fafafa',ec='#888',lw=1,ls='--'))
ax.text(4,40.5,"Mobile device $i$ (raw data never leaves)",fontsize=10,weight='bold',color='#555')
box(5,28,30,9,"Local history $D_i$ (chronological)\ntrain | recent validation slice",'#fff4d6')
box(40,28,30,9,"(1) Temporal FO-MAML\nsupport: uniform; query: recency-weighted\n$\\Rightarrow$ shared update $w_i$",'#e8f0fb')
box(75,28,30,9,"(2) Persistent personal head $h_i$\nproximal to $h_g$ (never uploaded)",'#f3e6f7')
box(5,11,22,10,"Expert G\npopulation model $w$",'#eeeeee')
box(29,11,22,10,"Experts A$_0$ / A\nshallow / deep fast\nadaptation from $w$",'#e8f0fb')
box(53,11,22,10,"Expert B\n$(\\phi, h_i)$ personal head",'#f3e6f7')
box(79,11,26,10,"(3) Context-aware gate\n$g=\\mathrm{softmax}(A_i^\\top c)$\nconfidence, entropy, agreement,\napp context (time, day)",'#e3f3e3')
box(40,2,40,6,"Prediction  $p(y|x)=\\sum_e g_e(c)\\,p_e(y|x)$",'#d9ecec',9.5,True)
arr((55,50),(55,37.5),'download $w$')
arr((70,37.5),(68,50),'upload $w_i$ only','#1a6b6b')
arr((35,32.5),(40,32.5)); arr((70,32.5),(75,32.5))
for x,t in ((16,45),(40,55),(64,62)): arr((x,10.6),(t,8.4),'',c='#777')
arr((90,10.6),(80.5,6),'',c='#2e7d32')
arr((30,27.6),(90,21.8),'',c='#b8860b',ls='--'); ax.text(52,26.0,'validation slice fits gate (2-fold CV ridge)',fontsize=8,color='#b8860b')
plt.tight_layout(); plt.savefig('figures/fig1_architecture.png',dpi=200)
