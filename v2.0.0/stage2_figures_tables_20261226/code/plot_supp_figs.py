"""Supporting figures using the same definitions, rendering and QC as the main set."""
from graphics import *
def s1():
    f=canvas(8.12)
    regimes=['unimodal','curved_ridge','local_trap','multimodal']
    labels=['Unimodal','Ridge','Trap','Multimodal']
    order=[s for reg in regimes for s in sorted(seeds[seeds.regime==reg].cond_id.unique())]
    z=seeds.copy()
    z['column']=z.cond_id.map(order.index)
    z['x']=z.cond_id.map(order.index)+(z.seed_idx-z.seed_idx.mean())*.195
    z['above_any']=z.filter(regex='_wasserstein1_d$').max(axis=1)>delta
    z['threshold']=delta
    export('FigS1_sampler_comparison_soft_axis',z[['cond_id','sample','seed_idx','regime','column','x','above_any','threshold']+[k for k in z if k.endswith(('_wasserstein1_d','_signed_dd'))]])
    export('FigS1_quantiles',quant)
    heading(f,.969,'(a)  Wasserstein distance on d',.04)
    heading(f,.969,'(b)  Signed difference in mean d',.523)
    legend(f,.53,.915,[handle('Median','',gray,'-'),handle('P90','',gray,'--'),handle('P95','',gray,':'),handle(f'W₁ = {delta}','',red,'-.'),handle('Positive shift','^',teal),handle('Negative shift','v',red)])
    for i,pair in enumerate(pairs):
        pname=pair.replace('_vs_','  −  ').replace('isir','i-SIR+RW').replace('pt','PyTorch').replace('emcee','emcee')
        label(f,.52,.863-i*.269,pname,9,True,ha='center')
        for j in range(2):
            a=ax(f,.096+.49*j,.642-i*.269,.389,.18)
            a.set_xlim(-.6,len(order)-.4)
            a.set_xticks(range(len(order)),[k[:3] for k in order],rotation=90)
            a.tick_params(axis='x',labelbottom=i==len(pairs)-1,labelsize=7.5,length=2)
            a.grid(axis='y',lw=.4)
            for q0,tick in enumerate(a.xaxis.get_major_ticks()):
                tick.set_pad(2 if q0%2==0 else 21)
                tick.tick1line.set_markersize(2 if q0%2==0 or i!=2 else 17)
                tick.tick1line.set_color('#A2B2BD')
            
            if j==0:
                a.set_yscale('log')
                a.set_ylim(.00009,1.3)
                a.set_yticks([.0001,.001,.01,.1,1],['10⁻⁴','10⁻³','10⁻²','10⁻¹','1'])
                a.set_ylabel('W₁')
                a.yaxis.set_minor_locator(NullLocator())
                a.axhline(delta,ls='-.',lw=.95,c=red)
            else:
                a.set_yscale('symlog',linthresh=.001)
                a.set_ylim(-1.3,1.3)
                a.set_yticks([-1,-.01,0,.01,1],['−1','−.01','0','.01','1'])
                a.axhline(0,c=gray,lw=.8)
                a.set_ylabel('Δd')
            for k,reg in enumerate(regimes):
                sub=z[z.regime==reg]
                bounds=[sub.cond_id.map(order.index).min()-.5,sub.cond_id.map(order.index).max()+.5]
                if k%2==0:a.axvspan(*bounds,color='#EDF2F5',lw=0,zorder=-3)
                if k:a.axvline(bounds[0],color='#B2C0C7',lw=.5)
                if i==0:a.text(np.mean(bounds),1.045,labels[k],ha='center',va='bottom',fontsize=7.5,transform=a.get_xaxis_transform())
                if j==0:
                    q=quant[(quant.regime==reg)&(quant.pair==pair)].iloc[0]
                    for field,ls in [('median','-'),('p90','--'),('p95',':')]:a.plot(bounds,[q[field]]*2,ls=ls,c=gray,lw=.9)
                    a.scatter(sub.x,sub[pair+'_wasserstein1_d'],s=11,c=blue,edgecolor='white',lw=.38,zorder=4)
                else:
                    for positive,m,c in [(True,'^',teal),(False,'v',red)]:
                        sub1=sub[(sub[pair+'_signed_dd']>=0)==positive]
                        a.scatter(sub1.x,sub1[pair+'_signed_dd'],s=12,c=c,marker=m,ec='white',lw=.35,zorder=4)
            for tick,s in zip(a.get_xticklabels(),order):
                if z[z.cond_id==s].above_any.any():tick.set_color(red);tick.set_weight('bold')
    label(f,.524,.012,'Condition ID by posterior shape    ·    bold labels identify conditions exceeding the distance guide',8.2,ha='center')
    save('FigS1_sampler_comparison_soft_axis',f)
def s2():
    fset=[]
    n=5
    for j in range(0,len(samples),n):
        f=canvas(7.33)
        heading(f,.974,'Posterior predictive checks by sample and source model')
        label(f,.982,.974,f'{j//n+1} / {math.ceil(len(samples)/n)}',9,True,ha='right',c=gray)
        handles=ecdfs(f,samples[j:j+n],.144,.936)
        label(f,.56,.084,'Zircon age (Ma)    ·    vertical axis shows cumulative fraction',9,ha='center')
        legend(f,.498,.035,handles,handlelength=1.6)
        fset.append(f)
    export('FigS2_all_samples_ppc_ecdf',curves.assign(page=curves.row//n+1,panel_row=curves.row%n))
    save('FigS2_all_samples_ppc_ecdf',fset)
def s3_plot():
    z=summary('mr22_response','sample u1_shift u2_shift').drop(columns=['orig_w_S1_mean','orig_w_S2_mean','orig_w_S3_mean'])
    z['d']=(z.boot100_w_S1_mean-z.boot100_w_S2_mean)/np.sqrt(2)
    origin=z[(z.u1_shift==0)&(z.u2_shift==0)].set_index('sample').d
    z['delta_d']=z.d-z['sample'].map(origin)
    z['inward']=z.prior_gap_Ma==z.prior_gap_Ma.min()
    z['coupled']=z.u1_shift==z.u2_shift
    z['order']=z['sample'].map(samples.index)
    z=z.sort_values(['order','u2_shift','u1_shift'])
    check=summary('mr22_indep').set_index('sample').loc[samples]
    close(z[z.inward].delta_d,check.inward_109Ma_dd_mean.to_numpy(),2.1e-6)
    export('FigS3_independent_shift_response_surface',z)
    f=canvas(9.36)
    heading(f,.979,'Response of the S1–S2 contrast to independent centre shifts')
    label(f,.52,.942,'Dashed line, equal fractional shifts     •     outlined cell, inward corner at '+f'{z.prior_gap_Ma.min():g} Ma separation',8.5,ha='center')
    cm=mpl.colors.LinearSegmentedColormap.from_list('signed',['#00365B','#509CC5','#F7F7F2','#EDA34B','#A73A0B'])
    lim=z.delta_d.abs().max()
    scale=mpl.colors.SymLogNorm(linthresh=.002,vmin=-lim,vmax=lim,base=10)
    zz=sorted(z.u1_shift.unique())
    edges=np.r_[zz,zz[-1]+zz[1]-zz[0]]-(zz[1]-zz[0])/2
    for j,s in enumerate(samples):
        row,col=divmod(j,3)
        a=ax(f,.095+col*.302,.166+(4-row)*.151,.209,.119)
        x=z[z['sample']==s].pivot(index='u2_shift',columns='u1_shift',values='delta_d').loc[zz,zz]
        mesh=a.pcolormesh(edges,edges,x,edgecolors='white',lw=.6,norm=scale,cmap=cm)
        a.set_aspect('equal')
        a.plot([edges.min(),edges.max()],[edges.min(),edges.max()],color=ink,ls='--',lw=1)
        step=zz[1]-zz[0]
        a.add_patch(Rectangle((zz[-1]-.46*step,zz[0]-.46*step),.92*step,.92*step,fc='none',ec=ink,lw=1.35))
        # Minus marks keep the sign visible in a monochrome print.
        for v in z[(z['sample']==s)&(z.delta_d<0)].itertuples():
            a.plot(v.u1_shift,v.u2_shift,'_',ms=3.4,mew=.85,color='white' if scale(v.delta_d)<.2 else ink)
        a.set(xticks=zz[::2],yticks=zz[::2])
        a.tick_params(labelbottom=row==4,labelleft=col==0,labelsize=7.5,pad=2)
        a.set_title(s,fontsize=8.5,pad=3.5)
        for sp in a.spines.values():sp.set_visible(False)
    label(f,.04,.533,'S2 centre shift, u₂',9,ha='center',rotation=90)
    label(f,.506,.119,'S1 centre shift, u₁',9,ha='center')
    bar=f.colorbar(mesh,cax=ax(f,.188,.081,.636,.015),orientation='horizontal')
    ticks=[-.1,-.01,-.002,0,.002,.01,.1]
    bar.set_ticks(ticks,labels=[f'{t:g}' for t in ticks])
    bar.ax.xaxis.set_minor_locator(NullLocator())
    bar.n_rasterize=10000
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    mesh.set_rasterized(False)
    label(f,.506,.022,'Δd from centre    ·    symmetric log scale    ·    short horizontal marks indicate decreases',8.5,ha='center')
    save('FigS3_independent_shift_response_surface',f)


def s4():
    d=ladder.copy()
    steps=sorted(d.ladder_steps.unique())
    ids=d.cell_id.unique().tolist()
    d['step_index']=d.ladder_steps.map(steps.index)
    d['row']=d.cell_id.map(ids.index)
    d['plot_row']=d.row+(d.step_index-1)*.237
    d['excess_rhat']=d.max_split_rhat-1
    d['range_limit']=val('LongRule.ladder_range_le')
    d['rhat_limit']=val('LongRule.ladder_rhat_lt')
    d['psq_limit']=val('LongRule.psq_le')
    export('FigS4_long_chain_convergence_ladder',d)
    f=canvas(7.64)
    heading(f,.967,'Fixed-data runs at increasing chain lengths')
    markers=['o','s','^']
    legend(f,.515,.91,[handle(f'{v:,} steps',m,c) for v,m,c in zip(steps,markers,colors)]+[handle('Threshold','',gray,'--')])
    names=[s.replace('100821_3','100821-3').replace('_orig_c00',' · original').replace('_unmet_b17_c00',' · b17').replace('_c00','').replace('_unmet',' · U').replace('_',' ') for s in ids]
    focus=names[ids.index('S12652_unmet02_b03_i+1_j-5')]
    for j,(x,w,name,field,cut) in enumerate([(.26,.209,'(a)  Range','max_4run_w_range',d.range_limit.iloc[0]),(.509,.209,'(b)  Split R̂','excess_rhat',d.rhat_limit.iloc[0]-1),(.747,.23,'(c)  Gate / PSQ',None,None)]):
        a=ax(f,x,.168,w,.639)
        rows(a,names,j==0,[focus,names[-1]])
        a.tick_params(axis='y',labelsize=7.5)
        a.set_title(name,fontsize=10,pad=19)
        if field:
            a.set_xscale('log')
            a.set_xlim(*[(.000043,.04),(.000004,.19)][j])
            a.set_xticks(*[([.0001,.001,.01],['10⁻⁴','10⁻³','10⁻²']),([.00001,.001,.1],['10⁻⁵','10⁻³','10⁻¹'])][j])
            a.xaxis.set_minor_locator(NullLocator())
            a.axvline(cut,ls='--',c=gray,lw=1)
            a.set_xlabel(['Max. weight range','Max. split R̂ − 1'][j],fontsize=8.5)
            for i,t in enumerate(steps):
                z=d[d.ladder_steps==t]
                a.scatter(z[field],z.plot_row,marker=markers[i],s=16,c=colors[i],ec='white',lw=.4,zorder=3)
        else:
            a.set_xlim(-.5,len(steps)-.5)
            a.set_xticks(range(len(steps)),[f'{t:,}' for t in steps])
            a.tick_params(axis='x',labelsize=7.5,length=0)
            a.grid(False)
            a.set_xlabel('Steps per chain')
            for v in d.itertuples():
                status={'PASS':'P','FAIL':'F','UNCHECKED':'–'}[v.psq_le_0p003_status]
                strong=v.runs_gate_unmet or status=='F'
                a.text(v.step_index,v.row,f'{v.runs_gate_unmet} / {status}',fontsize=7.6,color=red if strong else ink,weight='bold' if strong else 'normal',ha='center',va='center')
    rule(f,.088)
    label(f,.512,.06,f"Gate gives the unmet count among {d.n_independent_runs.iloc[0]} runs. PSQ codes indicate pass (P), failure (F) or unchecked (–).",8,ha='center')
    label(f,.512,.025,f"Range ≤ {d.range_limit.iloc[0]}, split R̂ < {d.rhat_limit.iloc[0]} and PSQ difference ≤ {d.psq_limit.iloc[0]} are separate checks. U denotes a production failure.",8,ha='center')
    save('FigS4_long_chain_convergence_ladder',f)
def s5():
    f=canvas(8.73)
    heading(f,.975,'Coverage and conditional risk after diagnostic selection')
    legend(f,.508,.93,[handle('All','o',blue,'-'),handle('Passed','s',red,'--'),handle('Small h','o',ink,face='white'),handle('Upper limit','|',ink,ms=7),Patch(fc='#DCECE8',label=f'Coverage band {low}–{high}')])
    d=merge(primary,claims,'scenario k','m:1').sort_values(['spectrum','scenario','k','keep']).reset_index(drop=True)
    d['row']=d.groupby('spectrum').cumcount()//2
    d['plot_row']=d.row+np.where(d.keep=='all',-.18,.18)
    d['cp_limit']=val('Rule.cp_le')
    d['min_h']=minh
    d['wilson_band_low'],d['wilson_band_high']=low,high
    export('FigS5_full_vs_passing_sim_coverage_risk',d)
    for j,g in enumerate(['G0','G1']):
        z=d[d.spectrum==g]
        names=[f'{v.scenario:02}  S{v.k}' for v in z[z.keep=='all'].itertuples()]
        x=.082+.5*j
        label(f,x+.16,.881,g+['   Matched','   Joint misspecification'][j],10,True,ha='center')
        for i,(pos,w,title) in enumerate([(x,.147,'(a)  Pooled'),(x+.18,.123,'(b)  Risk'),(x+.31,.089,'h')]):
            a=ax(f,pos,.159,w,.652)
            rows(a,names,i==0,step=len(axes))
            a.set_title(title,fontsize=10 if i!=2 else 9,pad=7)
            if i==2:
                a.set_xlim(-.5,1.5)
                a.set_xticks([0,1],['All','Pass'])
                a.tick_params(axis='x',length=0,labelsize=7.5)
                a.grid(False)
            else:
                if i:a.set_xscale('symlog',linthresh=delta,linscale=.55)
                a.set_xlim(*[(.015,1.08),(-.01,1.35)][i])
                a.set_xticks(*[([.25,.6,1],['.25','.60','1']),([0,.1,1],['0','.1','1'])][i])
                a.set_xlabel(['Coverage','f / h'][i])
                if not i:a.axvspan(low,high,facecolor='#DCECE8',lw=0)
                else:a.axvline(val('Rule.cp_le'),ls=':',lw=.95,c=gray)
            for row,h in z.groupby('row'):
                u,v=list(h.itertuples())
                if i==2:
                    for k,t in enumerate([u,v]):
                        a.text(k,row,str(t.hard),color=[blue,red][k],ha='center',va='center',fontsize=7.5)
                    continue
                if i==1 and not (u.hard or v.hard):
                    a.text(.27,row,'NA',ha='center',va='center',color=gray,fontsize=7.5)
                    continue
                xx=['coverage','conditional'][i]
                a.plot(h[xx],h.plot_row,c='#8D9CA5',lw=.8)
                for t,c,m,ls in [(u,blue,'o','-'),(v,red,'s','--')]:
                    if i and not t.hard:continue
                    left,right=(t.conditional,t.upper95) if i else (t.wilson_lo,t.wilson_hi)
                    a.plot([left,right],[t.plot_row]*2,ls=ls,color=c,lw=1.1)
                    if i:a.plot(right,t.plot_row,'|',ms=6.8,c=c,mew=.85,zorder=4)
                    a.plot(getattr(t,xx),t.plot_row,m,mec=c,mew=.85,mfc='white' if i and t.hard<minh else c,ms=3.1 if i else 3.9)
                tag=({'above_band':'↑','below_band':'↓','inconclusive':'?','within_band':'='}.get(u.verdict) if not i else {'small_h':'s','supported':'+','not_supported':'−'}.get(u.decision))
                if tag:
                    a.text(.096 if not i else (.024 if u.conditional>.15 else .44),row,tag,ha='center',va='center',fontsize=8,weight='bold',color=ink)
    rule(f,.087)
    label(f,.509,.062,'Rows give scenario and weight. Wilson decisions are above (↑), below (↓) or inconclusive (?).',8,ha='center')
    label(f,.509,.03,f'Risk at δ = {delta} is supported (+), unsupported (−), limited by h < {minh} (s) or undefined (NA).',8,ha='center')
    save('FigS5_full_vs_passing_sim_coverage_risk',f)
def build():
    for fn in (s1,s2,s3_plot,s4,s5):fn()
if __name__=='__main__':build()

