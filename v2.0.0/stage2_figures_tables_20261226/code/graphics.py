"""Publication layout, proofing and shared cumulative-spectrum panels.
Adapted from geo-figures dual_panel with fixed legend gutters and a PDF-first export."""
from core import *
import subprocess, shutil
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Rectangle
from matplotlib.ticker import FuncFormatter,NullFormatter,NullLocator
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.text import Text,Annotation
from PIL import Image,ImageStat
from itertools import combinations
# Use the explicit journal style below on every system.
ink='#1C3040'; gray='#506574'; blue='#0072B2'; red='#C85109'; teal='#007D61'; purple='#A54B7D'
colors=[blue,red,teal]; pale='#E6F2F9'; warm='#FCEEDC'
mpl.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'axes.unicode_minus':False,'font.family':'DejaVu Sans','font.size':8,'mathtext.fontset':'dejavusans',
 'axes.labelsize':9,'axes.titlesize':9,'axes.titleweight':'bold','axes.titlepad':6,'axes.linewidth':.65,'axes.edgecolor':gray,
 'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'xtick.labelsize':8,'ytick.labelsize':8,
 'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.pad':3,'ytick.major.pad':3,
 'grid.color':'#DCE4E9','grid.linewidth':.55,'axes.axisbelow':True,'legend.fontsize':8,
 'axes.spines.right':False,'axes.spines.top':False,'legend.frameon':False,'lines.linewidth':1.15,
 'axes.formatter.useoffset':False,'path.simplify':False,'figure.dpi':144,'savefig.facecolor':'white'})
def canvas(h,w=7.18):
    f=plt.figure(figsize=(w,h))
    f.subplots_adjust(left=.13,right=.97,bottom=.08,top=.95)
    return f
def ax(f,x,y,w,h):return f.add_axes([x,y,w,h])
def label(f,x,y,s,size=8,bold=False,ha='left',c=ink,**kw):
    return f.text(x,y,s,fontsize=size,weight='bold' if bold else 'normal',ha=ha,va='center',color=c,**kw)
def heading(f,y,s,x=.012):return label(f,x,y,s,10.5,True)
def handle(s,m='',c=ink,ls='None',face=None,ms=5,lw=1.25):
    return Line2D([],[],color=c,marker=m,label=s,ls=ls,ms=ms,mfc=c if face is None else face,lw=lw)
def legend(f,x,y,handles,n=None,anchor='center',**kw):
    return f.legend(handles=handles,ncol=n or len(handles),loc=anchor,bbox_to_anchor=(x,y),borderaxespad=0,borderpad=0,handletextpad=.5,columnspacing=1.25,**kw)
def rule(f,y,x=.01,u=.99):
    f.add_artist(Line2D([x,u],[y,y],color='#B8CBD5',lw=.65,transform=f.transFigure))
def rows(a,names,show=True,emph=(),step=1):
    a.set_ylim(len(names)-.5,-.5)
    a.set_yticks(range(len(names)),names if show else [])
    a.tick_params(axis='y',length=0)
    for j,s in enumerate(names):
        if s in emph or (j//step)%2==0:a.axhspan(j-.5,j+.5,facecolor=warm if s in emph else '#F1F5F7',zorder=-5,lw=0)
    a.spines['left'].set_visible(False)
    a.grid(axis='x')
def boxcheck(f):
    f.canvas.draw()
    r=f.canvas.get_renderer()
    boxes=[]
    # Ignore tick artists outside the view interval, which Matplotlib instantiates but does not paint.
    texts=list(f.texts)
    for a in f.axes:
        if not a.get_visible():continue
        texts.extend(list(a.texts)+[a.title,a._left_title,a._right_title])
        if a.axison:
            for axis in [a.xaxis,a.yaxis]:
                texts.extend([axis.label,axis.offsetText])
                for t in axis._update_ticks():texts.extend([t.label1,t.label2])
    for leg in f.legends:texts.extend(leg.get_texts())
    for t in texts:
        if not t.get_visible() or not t.get_text().strip():continue
        b=Text.get_window_extent(t,r)
        if b.width and b.height:boxes.append((t.get_text(),b))
    hits=[(a,b) for (a,p),(b,q) in combinations(boxes,2) if p.overlaps(q)]
    return dict(artists=len(boxes),overlaps=hits)
def pngpath(stem):
    return ROOT/('figures_supp' if stem.startswith('FigS') else 'figures_main')/stem
def proof(p,boxes):
    im=Image.open(p).convert('RGB')
    g=im.convert('L')
    spread=ImageStat.Stat(g).stddev[0]
    rect=g.point(lambda v:255 if v<240 else 0).getbbox()
    margin=min(rect[0],rect[1],im.width-rect[2],im.height-rect[3])
    assert im.width>=1500 and im.height>=850 and spread>5 and margin>0,(p,im.size,spread,margin)
    info=dict(png=p.name,width=im.width,height=im.height,sd=round(spread,2),margin=margin,**boxes)
    (QC/(p.stem+'.json')).write_text(json.dumps(info,indent=2,ensure_ascii=False))
    print(p.name,im.size,margin,len(boxes.get('overlaps',[])),boxes.get('overlaps',[])[:6])
    im.thumbnail((1130,1600),Image.Resampling.LANCZOS)
    im.save(QC/p.name)
    im.convert('L').save(QC/(p.stem+'_gray.png'))
def save(stem,f):
    base=pngpath(stem)
    file=base.with_suffix('.pdf')
    if os.getenv('CHECK_STAGE2'):
        for fig in f if isinstance(f,list) else [f]:plt.close(fig)
        return
    pages=f if isinstance(f,list) else [f]
    checks=[]
    with PdfPages(file,metadata={'CreationDate':None,'ModDate':None,'Title':stem.replace('_',' ')}) as pdf:
        for fig in pages:
            checks.append(boxcheck(fig))
            pdf.savefig(fig,bbox_inches='tight',pad_inches=.08)
            plt.close(fig)
    dpi=300 if stem.startswith('FigS') else 450
    imgs=[]
    for i,check in enumerate(checks,1):
        name=base if len(checks)==1 else QC.parent/(stem+f'_p{i}')
        subprocess.run(['pdftoppm','-f',str(i),'-l',str(i),'-singlefile','-png','-r',str(dpi),str(file),str(name)],check=True)
        p=name.with_suffix('.png')
        proof(p,check)
        if len(checks)>1:imgs.append(Image.open(p).convert('RGB'))
    if imgs:
        im=Image.new('RGB',(max(z.width for z in imgs),sum(z.height for z in imgs)),'white')
        y=0
        for z in imgs:im.paste(z,(0,y));y+=z.height
        path=base.with_suffix('.png')
        im.save(path,dpi=(dpi,dpi))
        proof(path,dict(source='All pages stacked in PDF order'))
tern_grid=np.linspace(0,1,6)[1:-1]
def ternary(a,annotate=False):
    h=np.sqrt(3)/2
    a.axis('off')
    a.set_aspect('equal')
    a.set_xlim(-.12,1.14);a.set_ylim(-.085,h+.09)
    a.fill([0,1,.5],[0,0,h],color='#F8FAFB',ec=ink,lw=.85)
    for t in tern_grid:
        for (u,v) in [([t/2,1-t/2],[h*t,h*t]),([t,(1+t)/2],[0,h*(1-t)]),([1-t,(1-t)/2],[0,h*(1-t)])]:
            a.plot(u,v,color='#C9D6DC',lw=.5)
        if annotate:a.text(t,-.044,f'{t:g}',ha='center',va='center',fontsize=7.5)
    for s,u,v in zip(axes,[-.05,1.05,.5],[0,0,h+.054]):a.text(u,v,s,ha='center',va='center',fontsize=9,weight='bold')
    for name,m,c in [('NCC_north_margin','s',purple),('Songliao','o',gray)]:
        g=tern[tern.region==name]
        a.scatter(g.x,g.y,s=25 if annotate else 17,marker=m,c=c,ec='white',lw=.5,zorder=5)
    if annotate:
        for s,xy,ha in [('SL0931',(.125,.32),'right'),('SL0932',(.765,.8),'left'),('R31370-S12653',(.275,.61),'right'),('05FW008',(-.02,.16),'right')]:
            r=tern[tern['sample']==s].iloc[0]
            a.annotate(s,(r.x,r.y),xytext=xy,ha=ha,va='center',fontsize=8,arrowprops=dict(arrowstyle='-',color=gray,lw=.7,shrinkB=3))
regions=[handle('NCC north margin','s',purple),handle('Songliao Basin','o',gray)]
def ecdfs(f,sids,bottom,top):
    width=.188; dx=.209
    dy=(top-bottom)/len(sids)
    colnames=['Gaussian','Bimodal old',f"t ({val('AltRule.m2_df'):g} df)",'Bimodal old + J']
    for i,s in enumerate(sids):
        for j,m in enumerate(models):
            g=curves[(curves['sample']==s)&(curves.model==m)]
            a=ax(f,.168+j*dx,top-dy*(i+1),width,dy*.84)
            if j==0:
                a.text(-.23,.5,s,transform=a.transAxes,ha='right',va='center',fontsize=7.6)
            if i==0:a.set_title(f'{m} · {colnames[j]}',fontsize=8.1)
            if g.orig_unmet.iloc[0]:
                a.set_facecolor('#C8C8C8')
                a.text(.83,.15,'×',weight='bold',va='center',transform=a.transAxes,fontsize=11)
            if not g.ppc_in_sim95_band.iloc[0]:
                a.text(.9,.15,'!',color=red,weight='bold',transform=a.transAxes,fontsize=12,ha='center')
            a.fill_between(g.age_Ma,g.ecdf_sim95_lo,g.ecdf_sim95_hi,color='#B9DEF0',alpha=.75,lw=0)
            a.step(g.age_Ma,g.ecdf_obs,where='post',lw=.95,color=ink)
            a.plot(g.age_Ma,g.cdf_pred_mean,lw=1.05,ls='--',color=red)
            a.set(xlim=(g.age_Ma.min(),g.age_Ma.max()),ylim=(-.025,1.025),yticks=[0,.5,1],xticks=np.linspace(g.age_Ma.min(),g.age_Ma.max(),3))
            ticks=a.get_xticklabels()
            ticks[0].set_ha('left')
            ticks[-1].set_ha('right')
            a.tick_params(labelsize=7.5,labelleft=j==0,labelbottom=i==len(sids)-1,pad=2)
    return [handle('Observed','',ink,'-'),handle('Predictive mean','',red,'--'),Patch(fc='#B9DEF0',label=f'{ppc_level} simultaneous band'),handle('KS outside','$!$',red,ms=7),handle('Gate unmet','x',ink)]

