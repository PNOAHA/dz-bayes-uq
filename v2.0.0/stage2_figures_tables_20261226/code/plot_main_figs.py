"""Render Figures 4, 5 and 7. Export the data used by the map and 3D views."""
from graphics import *
grades=['hard','soft','very soft']
markers=['o','s','^']
def fig1():
    export('Fig1_study_area_samples',geo[['sample','basin','lon','lat','n']].assign(site=geo.groupby(['lon','lat'],sort=False).ngroup()+1))
def fig2():
    export('Fig2_ternary',tern)
    d=weights.assign(scan_row=weights.row-.15,central_row=weights.row+.15)
    export('Fig2_weights_uncertainty',d.assign(hard_lt=hard,very_soft_gt=very,central_level=nom))
def fig3():
    v=read(X/'variance.csv','sample').set_index('sample').loc[samples].reset_index()
    v['bootstrap_end']=v.within+v.bootstrap
    v['prior_end']=v.bootstrap_end+v.prior
    v['prior_between_pct']=v.prior_between*100
    v['prior_total_pct']=v.prior_total*100
    v['row']=np.arange(len(v))
    close(v.prior_end,v.total)
    for k in ['prior_between','prior_total']:
        close(v[k].median(),val('Summary.median_'+k))
        v['median_'+k+'_pct']=100*val('Summary.median_'+k)
    export('Fig3_variance_decomposition',v)
    off=.29
    export('Fig3_width_scan',weights[['sample','weight','row','central_q05','central_q95','width','scan_sd_new']].assign(plot_row=weights.row+(weights.weight.map(axes.index)-1)*off))
def plot7():
    d=fig7.copy()
    export('Fig7_nmf_vs_bayes_unified',d.assign(in_detail=(d.nmf_archive.between(-.000006,.000066)&d.new_mean.between(.006,.029))))
    export('Fig7_mae',read(X/'fig6_mae.csv').query("version=='unified'").assign(inside_all=val('Fig7.inside')))
    f=canvas(4.64)
    a=ax(f,.089,.135,.529,.82)
    z=ax(f,.715,.55,.256,.377)
    shapes=['o','s','^','D']
    a.set(xlabel='Archived supervised NMF weight',ylabel='Bayesian scan mean ± SD',xlim=(-.03,1.03),ylim=(-.03,1.03))
    a.set_aspect('equal')
    z.set(xlim=(-.000006,.000066),ylim=(.006,.029),xticks=[0,.00003,.00006],xticklabels=['0','3','6'],yticks=[.01,.015,.02,.025])
    z.set_xlabel('NMF weight  (×10⁻⁵)',fontsize=8.5)
    z.set_title('(b)  Near zero',fontsize=10,loc='left')
    a.set_title('(a)  Shared reference sources',fontsize=10,loc='left')
    for panel in [a,z]:
        panel.grid()
        panel.plot([0,1],[0,1],ls='--',color=gray,lw=1)
        for t in d.itertuples():
            j=axes.index(t.em)
            panel.errorbar(t.nmf_archive,t.new_mean,yerr=t.new_scan_sd,color=colors[j],fmt=shapes[ncc.index(t.sample)],capsize=2.7,ms=5.5,mec=ink,mew=.6,mfc=[blue,'white','#AFE0CE'][j],elinewidth=1.25)
    legend(f,.835,.389,[handle(s,m,ink) for s,m in zip(ncc,shapes)],2)
    legend(f,.835,.304,[handle(k,'o',c,face=face) for k,c,face in zip(axes,colors,[blue,'white','#AFE0CE'])])
    rule(f,.257,.69,.982)
    label(f,.701,.222,'Mean absolute error',8.5,True)
    for i,(title,k) in enumerate([('All','all'),('S3','S3'),('S1 + S2','S12')]):
        label(f,.701,.178-.039*i,title)
        label(f,.963,.178-.039*i,f'{val("MAE.unified."+k+".mae"):.2f}',ha='right')
    label(f,.703,.04,f"{val('Fig7.inside')}/{val('Fig7.n')} within ±1 scan SD",8.5,True)
    save('Fig7_nmf_vs_bayes_unified',f)


def fig4():
    shapes=read(X/'central_shapes.csv','sample version')
    sh=shapes[(shapes.version=='new')&(shapes['sample']!='median')].set_index('sample').loc[samples].reset_index()
    sc=summary('mr12_scaling_curves','sample m_zircons')
    slopes=summary('mr12_scaling_slopes')
    locks=summary('mr15','sample arm')
    ab=locks.between_var_reduction_ci95.map(ast.literal_eval)
    locks['lower_pct']=ab.str[0]*100
    locks['upper_pct']=ab.str[1]*100
    locks['reduction_pct']=locks.between_var_reduction_frac*100
    arms=locks.arm.unique().tolist()
    locks['row']=locks.arm.map(arms.index)
    armnames=['Free','μ₁','μ₂','μ₃','σ₁','σ₂','σ₃','μ₁ and σ₂','All fixed']
    assert arms==['free_8d']+[f'clamp_{u}_{k}' for u in ['mu','sig'] for k in axes]+['clamp_mu_S1_sig_S2','fixed_2d']
    focus=sc['sample'].unique().tolist()
    f=canvas(10.26)
    heading(f,.983,'(a)  Shape updates at the central grid point')
    for j in range(6):
        i=j%3
        attr=['mu','sig'][j//3]
        key=attr+'_'+axes[i]
        ref=rules['REF_'+attr.upper()][axes[i]]
        sh[key+'_ref']=ref
        sh[key+'_shift']=sh[key]-ref
        a=ax(f,.176+.132*j+(.021 if j>=3 else 0),.724,.111,.207)
        rows(a,samples,j==0,focus)
        a.set_title(['Δμ','Δσ'][j//3]+['₁','₂','₃'][i],fontsize=9)
        a.axvline(0,c=gray,ls=':',lw=.9)
        data=sh[key+'_shift']
        a.scatter(data,sh.index,s=11,marker=markers[i],c=colors[i],zorder=3)
        a.set_xticks([[-10,50],[-60,0],[-100,300],[-8,0,8],[0,40],[0,200]][j])
        a.margins(x=.17)
        a.tick_params(axis='x',labelsize=7.5)
    label(f,.357,.677,'Centre shift  (Ma)',9,ha='center')
    label(f,.777,.677,'Width shift  (Myr)',9,ha='center')
    rule(f,.654)
    heading(f,.627,'(b)  Paired resampling across grain counts')
    styles=[('em_between_sd_d','Fixed EM','o',gray,'--'),('fixed_bayes_2d_between_sd_d','Fixed Bayes','s',blue,'-'),('free_bayes_8d_between_sd_d','Free Bayes','^',red,'-'),('fixed_quad2d_between_sd_d','Quadrature','+',ink,'None'),('reference','m⁻¹ᐟ²','',ink,':')]
    legend(f,.524,.594,[handle(name,m,c,ls,face='white' if m=='s' else c) for _,name,m,c,ls in styles])
    for j,s in enumerate(focus):
        z=sc[sc['sample']==s].sort_values('m_zircons')
        full=z.iloc[-1]
        x=z.m_zircons
        sc.loc[z.index,'reference']=full.em_between_sd_d*np.sqrt(full.m_zircons/x)
        a=ax(f,.105+.472*j,.396,.373,.144)
        a.set_title(s)
        a.set_xscale('log')
        a.set_yscale('log')
        a.grid()
        a.set_ylim(.024,.52)
        a.set_yticks([.03,.05,.1,.2,.4],['0.03','0.05','0.1','0.2','0.4'])
        a.set_xticks(x,x.astype(str))
        for axis in [a.xaxis,a.yaxis]:axis.set_minor_locator(NullLocator())
        if not j:a.set_ylabel('SD(d)')
        else:a.tick_params(labelleft=False)
        for key,name,m,c,ls in styles:
            a.plot(x,sc.loc[z.index,key],marker=m,ms=4.7 if m!='+' else 4,color=c,mfc='white' if m=='s' else c,ls=ls,lw=1.15)
        label(f,.291+.472*j,.352,f'Grain count, m    ·    slopes and {scale_level} intervals below',7.8,ha='center')
        t=slopes[slopes['sample']==s].iloc[0]
        for i,(k,text) in enumerate([('fixed_em','Fixed EM'),('fixed_bayes','Fixed Bayes'),('free_bayes','Free Bayes')]):
            label(f,.064+.472*j,.327-i*.018,text,7.6,c=gray)
            label(f,.221+.472*j,.327-i*.018,f"{t['slope_'+k]:+.3f}  {t['slope_'+k+'_ci95']}",7.6)
        label(f,.064+.472*j,.266,f"Free at full m   ·   {t.full_n_free_over_fixed_bayes:.2f}× fixed Bayes,  {t.full_n_free_over_fixed_em:.2f}× EM",8,True)
    rule(f,.247)
    heading(f,.224,'(c)  Change in between-resample variance of d after parameter locking')
    for j,s in enumerate(focus):
        a=ax(f,.152+.431*j,.057,.252,.119)
        z=locks[locks['sample']==s].set_index('arm').loc[arms]
        rows(a,armnames,j==0,['μ₁','σ₂'])
        a.set_title(s,fontsize=8.5)
        a.axvline(0,color=gray,ls='--',lw=.8)
        a.set_xlim(*[(-730,130),(-20,112)][j])
        a.set_xticks(*[([-600,-400,-200,0,100],['−600','−400','−200','0','100']),([0,25,50,75,100],['0','25','50','75','100'])][j])
        a.tick_params(axis='x',labelsize=7.5)
        a.set_xlabel('Variance reduction (%)',fontsize=8.5)
        for t in z.itertuples():
            emph=armnames[t.row] in ['μ₁','σ₂']
            c=red if emph else blue
            a.plot([t.lower_pct,t.upper_pct],[t.row]*2,color=c,lw=1.25)
            a.plot(t.reduction_pct,t.row,'D' if emph else 'o',ms=3.5,c=c)
            a.text(1.41,t.row,pct(t.between_var_reduction_frac),transform=a.get_yaxis_transform(),ha='right',va='center',fontsize=7.5,color=c if emph else ink,weight='bold' if emph else 'normal')
    sh['row']=sh.index
    export('Fig4_shape_updates',sh)
    export('Fig4_scaling',sc)
    export('Fig4_slopes',slopes.assign(interval_level=scale_level))
    export('Fig4_ablation',locks)
    save('Fig4_shape_scaling_ablation',f)
def fig5():
    focus=['SL0932','05FW007','R31370-S12652']
    f=canvas(8.8)
    heading(f,.971,'(a)  Posterior predictive checks')
    key=ecdfs(f,focus,.601,.926)
    label(f,.57,.552,'Zircon age (Ma)    ·    vertical axis shows cumulative fraction',8.5,ha='center')
    legend(f,.499,.518,key,handlelength=1.6)
    rule(f,.491)
    heading(f,.462,'(b)  Original weights and paired changes relative to M0')
    mc=[ink,blue,red,teal]
    mm=['o','s','^','D']
    legend(f,.517,.424,[handle(k,m,c,ms=4.5) for k,m,c in zip(models,mm,mc)]+[handle('Mean J in resamples','D',teal,face='white'),handle('Original unmet','x',ink)])
    p=ppc.copy()
    p['plot_row']=p.row+p.model.map(dict(zip(models,[-.31,-.1,.11,.32])))
    p['reuse']=p.model.eq('M0')
    p.loc[p.reuse,'boot_unmet']=np.nan
    for i,(x,w,title,col) in enumerate([(.169,.212,'Original S3','orig_w_S3'),(.422,.198,'Mean ΔS3','boot100_dW3_craton_vs_M0'),(.667,.114,'J in M3','orig_w_J'),(.814,.171,'Unmet by model',None)]):
        a=ax(f,x,.089,w,.28)
        rows(a,samples,i==0)
        a.set_title(title,fontsize=8.2)
        if i==0:a.set(xlim=(-.03,1),xticks=[0,.5,1])
        if i==1:
            a.set(xlim=(-.019,.013),xticks=[-.015,0,.01],xticklabels=['−.015','0','.010'])
            a.axvline(0,color=gray,ls='--',lw=.8)
        if i==2:a.set(xlim=(-.07,.87),xticks=[0,.4,.8])
        if i==3:
            a.set(xlim=(-.5,3.5),xticks=range(len(models)),xticklabels=models)
            a.tick_params(axis='x',length=0)
        for t in p.itertuples():
            j=models.index(t.model)
            if i==3:
                a.text(j,t.row,'R' if t.reuse else str(int(t.boot_unmet))+('×' if t.orig_unmet else ''),ha='center',va='center',fontsize=7.6,color=red if t.orig_unmet else ink,weight='bold' if t.orig_unmet else 'normal')
            elif i==2:
                if t.model=='M3':
                    for q,dy,face in [(t.orig_w_J,-.16,teal),(t.boot100_w_J_mean,.16,'white')]:
                        a.plot(q,t.row+dy,'D',ms=3.6,mec=teal,mfc=face,mew=.8)
            elif i==0 or not t.reuse:
                a.plot(getattr(t,col),t.plot_row,mm[j],ms=3.35,color=mc[j],mew=.45,mec='white')
    label(f,.51,.025,f'Counts give unmet resamples out of {val("Prod.n_boot")}. R marks the reused M0 baseline. × marks an unmet original fit.',7.8,ha='center')
    export('Fig5_ppc_curves',pd.concat([curves[curves['sample']==s].assign(panel_row=i) for i,s in enumerate(focus)]))
    p['original_J_row']=(p.row-.16).where(p.model=='M3')
    p['resample_J_row']=(p.row+.16).where(p.model=='M3')
    p['gate_model_column']=p.model.map(models.index)
    export('Fig5_ppc_alt_sources',p)
    save('Fig5_ppc_alt_sources',f)


def fig6():
    cv=cov[cov.keep=='all'].copy()
    clouds=points[(points.keep=='all')&(points.k==len(axes))].copy()
    assert len(clouds)==val('Formal.complete_sets')
    cv['target']=cv.scenario.isin(target.scenario)&(cv.k==len(axes))
    cv['control']=cv.scenario.isin(controls.scenario)&(cv.k==len(axes))
    cv['nominal']=nom
    cv['band_lo'],cv['band_hi']=low,high
    clouds['hard_lt'],clouds['delta']=hard,delta
    export('Fig6_coverage_width',cv)
    export('Fig6_sim_coverage_false_hard',clouds)
    export('Fig6_conditional',s3)
def abstract():
    d=weights.copy()
    d['j']=d.weight.map(axes.index)+(d.row-(len(samples)-1)/2)*.044
    export('Graphical_Abstract_ternary',tern)
    export('Graphical_Abstract',d.assign(hard_lt=hard,very_soft_gt=very,hard_S3=val('Grade.new.S3.hard'),samples=len(samples),settings=val('Prod.grids'),resamples=val('Prod.n_boot')))
    export('Graphical_Abstract_risk',target)
def build():
    for func in (fig1,fig2,fig3,fig4,fig5,fig6,plot7,abstract):func()
if __name__=='__main__':build()

