"""Run from any cwd with the project interpreter and -B. No external writes."""
import sys
sys.dont_write_bytecode=True
from prepare_freeze import *
from collections import Counter,defaultdict
if not __debug__:raise RuntimeError('Do not disable verification assertions')
USE={**{f'T{i}':f'Main Table {i}' for i in range(1,4)},**{f'F{i}':f'Main Fig. {i}' for i in range(1,8)},
     **{f'ST{i}':f'Table S{i}' for i in range(1,9)},**{f'SF{i}':f'Fig. S{i}' for i in range(1,6)},
     **{f'R{r}{i}':f'R{r}.{i}' for r,n in [(1,6),(2,9)] for i in range(1,n+1)},'GA':'Graphical Abstract','OLD':'Historical Fig. 6','REF':'Citation & provenance'}
SPEC={
'csv':'UTF-8, comma, standard CSV quoting. DictReader exact string equality (no trim/coercion) on ALL filters, exactly one row. Read column. Empty field -> null (NA, never zero). Convert only to raw_value type: int base 10, float binary64, string unchanged. CSV flags and interval strings can be text.',
'json':'UTF-8 JSON. Follow key_path in order, strings are exact dict keys and integers are zero-based list indices. Preserve JSON scalar type.',
'parquet':'Arrow physical rows. Filter by exact equality of str(Python scalar) with each filter string, AND. Exactly one row (aggregation=none), take column directly. Never pool replicates.',
'derived':'All variables in variables map to preceding entry IDs. Substitute raw_value only. Formula grammar: identifiers, numeric literals, parentheses, + - * /. No calls. numerator and denominator indicate the fraction when applicable. source_path and SHA point to the first dependency. All dependency files are in input_sources.',
'count':'Same CSV reader and exact AND filters as csv, {} means all rows. Count matching rows, not non-null cells. No implicit deduplication or additional tests.'}
RULES={'f':'fixed decimal places as specified, Python format (binary64 round-to-nearest, ties to even)','p':'multiply fraction by 100 and format with %','text':'verbatim','integer':'base 10','NA':'empty field; not estimable or not applicable','g':'significant digits for curve coordinates'}
entries=[];idx={}; provenance={}
def parse(s):
    if s=='':return None
    if re.fullmatch(r'-?(0|[1-9]\d*)',s):return int(s)
    if re.fullmatch(r'-?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?',s):return float(s)
    return s
def display(v,fmt):
    if v is None:return 'NA','NA'
    if isinstance(v,(str,bool)):return str(v),'text'
    if isinstance(v,int) and not fmt:return str(v),'integer'
    fmt=fmt or 'f4'
    if fmt.startswith('f') and 0<abs(v)<.5*10**-int(fmt[1:]):fmt='g4'
    return format(v,'.'+fmt[1:]+dict(f='f',p='%',g='g')[fmt[0]]),fmt
def infer(c,v):
    if isinstance(v,str):return 'label / source text'
    if 'fits_per_s' in c:return 'fits/s'
    if c in ('gpu_validation_reported','nmf_change','delta_sd','abs_unified','abs_archive_old','abs_submitted','abs_submitted_new','nmf','bayes','bstd','max_NMF_abs_change','NMF_check_max_abs','pdf_max_abs'):return 'weight fraction'
    if 'logZ' in c:return 'nats'
    if c in ('cpu_defensive_pct','median_indep_pct'):return '%'
    if c in ('sigma_shift','mean_shift','u1_shift','u2_shift','conditional','upper95','joint','hard_rate','coverage','frequency','mcse','prior_between','prior_total','within_total','pass_rate'):return 'fraction'
    if c.startswith(('gate_','top_rung_max','ratio','slope','median_prior')):return 'dimensionless'
    if c in ['lat','lon','central_axis_angle_S1S2_deg'] or 'angle_deg' in c:return 'degree'
    if c in ('depositional_age_ma','age_Ma','age_min','age_max','age_max_delta','prior_gap_Ma','ppc_wasserstein1_Ma','bandwidth') or (re.match('^(old_|new_)?mu_S[123](_mean|_shift_Ma)?$',c) or c.startswith('REF_MU')):return 'Ma'
    if re.match(r'^(old_|new_)?sig_S[123](_mean|_shift_Myr)?$',c) or c.startswith('REF_SIG'):return 'Myr'
    if c.endswith('_pct'):return '%'
    if c.endswith(('_s','_seconds')) or c=='seconds':return 's'
    if 'fits_per_s' in c:return 'fits/s'
    if c.endswith('_h'):return 'core h'
    if c.endswith(('MiB','GiB','bytes')):return c.split('_')[-1]
    if c in ('within','between','bootstrap','prior','total_var','within_var'):return 'weight²'
    if c.startswith(('mean_new','mean_old','scan_sd','delta_mean','sd_ddof','w_S','orig_w','boot100_w','new_mean','new_scan','old_mean','old_scan','nmf_','old_fig','abs_','q05','q95','sd_new')) or c in ['mean_width','mean','truth','error','mae','sd','bias','rmse','printed_mean','printed_sd','s100','upper_weight','s3']:return 'weight fraction'
    if isinstance(v,int):return 'count / index'
    return 'dimensionless'
def put(id,use,p,loc,v,q='',fmt='',unit='',note=''):
    assert id not in idx,id
    if id.startswith(('Rule.REF_MU','AltRule.m1_centres','AltRule.m3_centres')):unit='Ma'
    if id.startswith('Rule.REF_SIG'):unit='Myr'
    if id.startswith(('Rule.G0','Rule.G1')):unit=['mixture fraction','Ma','Myr'][int(id[-1])]
    if id.startswith('Rule.Q.'):unit='design weight (%)'
    if id.startswith('Suite.scientific_gate_summary.isir_gate_pass_rate'):fmt='p4'
    if id.startswith('Shape.'):unit='Myr' if '.sig_' in id else 'Ma'
    if id.startswith('ANOVA.05FW008.') and 'ratio' in id:note='固定 EM 分母接近机器零，禁引倍数。'
    if id.startswith('Legacy.') and id.endswith(('.old','.new')):unit='ratio'
    if id.startswith('Risk.') and id.endswith(('.upper95','.conditional')):unit='fraction'
    if id.startswith('Rule.') and id.split('.')[-1] in ('hard_lt','very_soft_gt','delta_main','wilson_lower','wilson_upper','cp_le','nominal'):fmt='f2'
    if id.startswith('Curve.') and not id.endswith('age_Ma'):unit='CDF'
    if id.endswith('n_zircons'):unit='grains'
    if id.startswith('MAE.') and id.endswith('sum_abs'):unit='weight fraction'
    if id.startswith('Spec.cpu_seed_bits'):unit='bits'
    src(p);dv,rule=display(v,fmt)
    e=dict(id=id,quantity=q or id,used_in=list(dict.fromkeys(USE[k] for k in use.split())),source_path=p.relative_to(P).as_posix(),
           source_sha256=sources[p]['sha256'],locator=loc,raw_value=v,display_value=dv,display_rule=rule,
           unit=unit or infer(loc.get('column',id.split('.')[-1]),v),notes=note)
    assert e['used_in']
    entries.append(e);idx[id]=e
    return id
@lru_cache(None)
def rows(p):
    with open(src(p),encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def count(id,p,use,filters,q):
    if filters:v=sum(all(r[k]==a for k,a in filters.items()) for r in rows(p))
    else:
        with open(src(p),newline='') as f:v=sum(1 for _ in csv.reader(f))-1
    return put(id,use,p,dict(kind='count',filters=filters),v,q,unit='count')
def calc(id,use,a,op,b,q,fmt='',unit='ratio'):
    x=idx[a];y=idx[b];l=x['raw_value'];r=y['raw_value']
    v={'+':lambda:l+r,'-':lambda:l-r,'/':lambda:l/r,'*':lambda:l*r}[op]()
    loc=dict(kind='derived',formula='a '+op+' b',variables={'a':a,'b':b},input_sources=[{k:j[k] for k in ['source_path','source_sha256']} for j in (x,y)])
    if op=='/':loc.update(numerator=a,denominator=b)
    put(id,use,P/x['source_path'],loc,v,q,fmt,unit)
def norm(x):return str(x).replace(' ','_').replace('.','p').replace('/','_')
def table(pre,p,keys,use,cols='',include=lambda r:True,fmt=None,note='',desc='',unit=None):
    keys=keys.split();seen=set()
    for r in rows(p):
        if not include(r):continue
        filters={k:r[k] for k in keys};key='.'.join(norm(x) for x in filters.values())
        assert key not in seen,(p,key)
        seen.add(key)
        for col in cols.split() if cols else [c for c in r if c not in keys]:
            val=parse(r[col]);grp=use(r,col) if callable(use) else use
            if not grp:continue
            f=fmt(r,col) if callable(fmt) else (fmt or {}).get(col,'')
            u=unit(r,col) if callable(unit) else (unit or {}).get(col,'')
            put(f'{pre}.{key}.{col}',grp,p,dict(kind='csv',filters=filters,column=col),val,
                f'{desc or pre} {key} · {col}',f,u,note(r,col) if callable(note) else note)
    assert seen,p
@lru_cache(None)
def data(p):return json.loads(src(p).read_text())
def js(id,p,path,use,q='',fmt='',unit='',note=''):
    v=data(p)
    for k in path:v=v[k]
    put(id,use,p,dict(kind='json',key_path=path),v,q,fmt,unit,note)
def tree(pre,p,use,path=(),skip=(),fmt=None):
    v=data(p)
    for k in path:v=v[k]
    if isinstance(v,(list,dict)):
        for k in (range(len(v)) if isinstance(v,list) else v):
            if k not in skip:tree(pre,p,use,(*path,k),skip,fmt)
    else:
        s='.'.join(map(str,path))
        js(pre+'.'+s,p,list(path),use,s,(fmt or {}).get(path[-1],''))
def make_real():
    def ruse(r,c):
        s,k=r['sample'],r['weight']
        tag='T1 R24' if c.endswith('_new') else 'ST1'
        if c.endswith('_new'):tag+=' F2 GA R25'
        if k=='S3':tag+=' R27'
        if k=='S3' and s in ['SL0931','R31370-S12653','SL0932']:tag+=' R28 R29'
        if s.startswith(('05FW','100821')):tag+=' F7' if c.endswith('_new') else ' OLD'
        return tag
    def nt(r,c):
        ver='旧投稿/旧先验' if c.startswith('printed') or c.endswith('_old') else '对数正态宽度先验' if c.endswith('new') else '新减旧或变级标记'
        if r['sample']=='SL0931' and r['weight']=='S3':ver+='。R2.7 引用的是旧印刷值'
        if r['sample']=='100821-1' and r['weight']=='S3':ver+='。与 SL0931 不同样品'
        return ver
    table('T1',TB,'sample weight',ruse,'mean_new scan_sd_new grade_new mean_old scan_sd_old grade_old printed_mean printed_sd printed_grade delta_mean delta_scan_sd changed',
          fmt={k:'f3' for k in ['mean_new','mean_old','scan_sd_new','scan_sd_old','printed_mean','printed_sd']},note=nt,desc='Table 1 全扫描 ddof=0')
    g=X/'sample_check.csv'
    table('Geo',g,'sample',lambda r,c:'F1 T1 R27 R28 R29' if c in ['n','formation','lat','lon','basin','md_group','md_formation','depositional_age_ma','source_doi'] else 'REF R27',
          fmt={'lat':'f5','lon':'f5','depositional_age_ma':'f1','s3':'f3'},desc='编录样品',note='年龄字段仅为汇编元数据。Puetz 的 Songliao Basin 不作组名。')
    for s in rows(g):
        count('Geo.'+s['sample']+'.rows',G,'T1 F1 R27',{'sample_id':s['sample']},'原始颗粒行数，保留重复')
    for b in ('Songliao','NCC_north_margin'):
        count('Geo.'+b+'.n',g,'F1 R27',{'basin':b},'组内样品数')
    count('Geo.Songliao.low',g,'R27 T1',{'basin':'Songliao','s3_le_010':'1'},'松辽新均值 ≤0.10，非 SD 分级')
    count('T1.pairs',TB,'T1 R24',{},'样品×权重')
    count('T1.changes',TB,'T1 R24',{'changed':'True'},'新旧分级变化')
    for v in ['new','old']:
        for k in ['all',*K]:
            common={} if k=='all' else {'weight':k}
            count(f'Grade.{v}.{k}.n',TB,'T1 R24',common,'分级分母')
            for grade0 in ('hard','soft','very soft'):
                a=f'Grade.{v}.{k}.'+norm(grade0)
                count(a,TB,'T1 R24',dict(common,**{'grade_'+v:grade0}),f'{v} {k} {grade0} 数')
                calc(a+'.rate','T1 R24',a,'/',f'Grade.{v}.{k}.n','等级占比','p1')
    # Unique independent original-data central fit from M-R11. No average of bootstrap quantiles.
    d=pd.read_parquet(MR(11));d=d[(d.alpha==1)&(d.bootstrap_idx==-1)]
    assert len(d)==d['sample'].nunique()==15 and d.passed.all() and (d[['mean_shift','sigma_shift']]==0).all().all()
    for r in d.to_dict('records'):
        for k in K:
            for tag in ('q05','q95','mean','std'):
                col='w_'+k+'_'+tag
                put(f'Central.{r["sample"]}.{k}.{tag}','T1 F2 F3 R25',MR(11),dict(kind='parquet',filters={'sample':r['sample'],'alpha':'1.0','bootstrap_idx':'-1'},column=col,aggregation='none'),r[col],'原始样本中央先验 '+col,'f3','weight fraction','M-R11 α=1，独立单次拟合。勿替换全扫描点。')
    table('Var',X/'variance.csv','sample','F3 R11 R25',fmt=lambda r,c:'p2' if c in ['prior_between','prior_total','within_total'] else 'g5',unit={'total':'weight²'},desc='全扫描方差迹与分母分列')
    table('ANOVA',E/'r12_existing_baseline_and_anova_15samples.csv','sample','F3 F4 R11 R12',desc='配对试验前的基线')
    table('Boot',X/'bootstrap_summary.csv','version b scope','ST1 R23','b n q25 median q75',fmt={k:'f2' for k in ('q25','median','q75')},note='中央网格样本标准差之比，above002 按 s100>0.02，非 soft 等级')
    table('BootPair',X/'bootstrap_ratios.csv','version sample weight b','ST1',desc='前 b 次重抽与全部重抽比较')
    table('Shape',X/'central_shapes.csv','sample version','F4 R15',fmt=lambda r,c:'f2',note=lambda r,c:'跨样品中位数，非两件焦点样品共同取值' if r['sample']=='median' else '中央格，先在样品内平均')
    table('Mechanism',E/'r15_shape_mechanism_15samples.csv','sample scope','F4 R12 R15',desc='形状、软轴及相关')
    table('Legacy',T/'review_metrics.csv','sample metric','F4 R12','em_sd old_sd old new_sd new',include=lambda r:r['metric']=='central_Bayes_over_EM',fmt={'old':'f2','new':'f2'},note='中央主轴 SD / 旧固定 EM 基准，非配对软轴。')
    table('Scale',M/'mr12_scaling_curves.csv','sample m_zircons','F4 R12','m_zircons n_boots_paired em_between_sd_d fixed_bayes_2d_between_sd_d fixed_quad2d_between_sd_d free_bayes_8d_between_sd_d ratio_free_over_fixed_bayes ratio_free_over_em fixed_reduction_pct',note='配对 d=(w1−w2)/√2。两个分母分列。')
    table('Slope',M/'mr12_scaling_slopes.csv','sample','F4 R12',desc='配对标度及满粒数比值')
    table('Lock',M/'mr15_ablation_summary.csv','sample arm','F4 R12 R15',fmt={'between_var_reduction_frac':'p2','between_sd_reduction_frac':'p2'},note='区间为源 CSV 单个字符串，方差与 SD 降幅分列')
    table('Dir',M/'mr11_dirichlet_summary_15.csv','sample','ST2 R11',desc='中央形状 Dirichlet 扰动')
    table('Check',X/'grade_check.csv','sample weight alpha',lambda r,c:'ST5 R22' if r['alpha']=='indep' else 'ST2 R11','alpha sd grade delta_mean flip',fmt={'sd':'f6','delta_mean':'f6'},note='indep 对全表，其他对中央 α=1')
    for tag in ['0.5','1.0','2.0','indep']:
        group='ST5 R22' if tag=='indep' else 'ST2 R11'
        for flag in (0,1):count('Check.'+norm(tag)+'.flip'+str(flag),X/'grade_check.csv',group,{'alpha':tag,'flip':str(flag)},'全精度分级翻转标识 '+str(flag))
        for v in ['0.03','0.1']:count('Check.'+norm(tag)+'.at'+norm(v),X/'grade_check.csv',group,{'alpha':tag,'sd':v},'精确等于切点的 SD 数')
    for v in ['0.03','0.1']:count('T1.at'+norm(v),TB,'T1 R24',{'scan_sd_new':v},'精确等于切点的 SD 数')
    table('Shift',M/'mr22_indep_shift_summary_15.csv','sample','ST5 R22 SF3',desc='独立移峰与耦合网格比较')
    table('Surface',M/'mr22_response_surface_15x25.csv','sample u1_shift u2_shift','SF3 ST5','u1_shift u2_shift prior_gap_Ma boot100_w_S1_mean boot100_w_S2_mean boot100_w_S3_mean orig_w_S1_mean orig_w_S2_mean orig_w_S3_mean',desc='独立移峰响应面')
def make_methods():
    tree('Prod',X/'scan_stats.json','T2 R14 R16 R23')
    tree('Engine',X/'production_meta.json','T2 ST3 R14 R16',skip=['code','ages','registration'])
    tree('Rule',X/'rules.json','T3 ST7 R25 R26',skip=['REF_MU','REF_SIG','bandwidth','hard_lt','very_soft_gt','conditional']+[k for k in data(X/'rules.json') if k.startswith(('gate_','op_'))])
    for k in data(X/'rules.json'):
        tag='T2 R23' if k.startswith(('gate_','op_')) or k=='conditional' else 'T1 ST2 ST5 F6 R24 R26' if k in ('hard_lt','very_soft_gt') else 'F4 F7 R15 R28' if k.startswith('REF_') else 'F7 OLD' if k=='bandwidth' else ''
        if tag:tree('Rule',X/'rules.json',tag,path=[k])
    tree('Impl',E/'r14_r16_implementation_seeding.json','T2 ST3 R14 R16 R23')
    table('ImplText',E/'r14_r16_implementation_seeding.csv','aspect','T2 ST3 R14 R16','submitted_gpu_sampler revised_cpu_isir_sampler',note='历史说明原字段，不能作为实测 GPU 峰值或重现旧验证日志的证据')
    table('Time',M/'mr14_cpu_timing_benchmark.csv','sampler','T2 ST3 R14',desc='同节点 CPU 单核运行，时间不等于等精度速度')
    for tag in ['emcee','pytorch_stretch_cpu']:
        calc('Time.'+tag+'.ratio','T2 R14','Time.'+tag+'.mean_wall_full_s','/','Time.isir_rw.mean_wall_full_s','平均整次耗时比（相对 i-SIR+RW）','f2')
    calc('Prod.pass_rate','T2 R23','Prod.passed','/','Prod.total','生产达标率','p3')
    calc('Prod.unmet_rate','T2 R23','Prod.unmet','/','Prod.total','生产未达标率','p3')
    calc('Prod.recovered','T2 R23','Prod.retried','-','Prod.unmet','重做恢复数',unit='fits')
    calc('GPU.tensors','ST3 R14','Impl.r14_runtime_numbers.gpu_wsamp_f32_bytes','+','Impl.r14_runtime_numbers.gpu_wf_f64_bytes','两数组共存下界，未测 CUDA 峰值',unit='bytes')
    suite=M/'SUITE_SUMMARY.json'
    for k in ('compute_verification','scientific_gate_summary','missing_tasks','corrupt_or_nan_fits'):tree('Suite',suite,'T2 ST6 R23',path=[k],skip=['note'])
    for k in data(suite)['modules']:
        use={'mr11':'ST2 R11','mr12_15':'F4 R12 R15','mr13':'ST3 R13','mr21':'ST4 F5 R21','mr22':'ST5 R22','mr23':'ST6 SF4 R23'}[k]
        tree('Suite',suite,use,path=['modules',k],fmt={'gate_pass_rate':'p3','isir_gate_pass_rate':'p3'})
    calc('Suite.external','ST3 T2 R13','Suite.compute_verification.verified_total_rows','-','Suite.scientific_gate_summary.isir_fits_total','外部 stretch 记录，排除于 i-SIR 门禁分母',unit='records')
    calc('Suite.unmet_rate','T2 ST6 R23','Suite.scientific_gate_summary.isir_gate_unmet','/','Suite.scientific_gate_summary.isir_fits_total','补算 i-SIR 未过率','p4')
    table('Soft',X/'soft_quantiles.csv','regime pair','ST3 SF1 R13',fmt={'median':'f6','p95':'f6','maximum':'f6'},desc='逐种子软轴 W1，0.05 仅描述')
    table('Cond',M/'mr13_soft_validation_summary.csv','cond_id','ST3 SF1 R13',desc='软轴跨采样器逐条件')
    table('Seed',M/'mr13_pairwise_by_seed.csv','cond_id seed_idx','SF1 ST3','regime isir_rw_d_mean pytorch_stretch_cpu_d_mean emcee_d_mean isir_vs_pt_wasserstein1_d isir_vs_emcee_wasserstein1_d pt_vs_emcee_wasserstein1_d isir_vs_pt_signed_dd isir_vs_emcee_signed_dd pt_vs_emcee_signed_dd',fmt=lambda r,c:'f6',desc='软轴逐条件逐种子')
    table('Convergence',E/'r23_sample_convergence_15.csv','sample','ST6 R23 T2')
    table('Keep',T/'sensitivity.csv','sample','ST6 R23 R24',desc='生产全留与通过子集')
    table('Failure',E/'r23_unmet_142_and_s12652_9cells.csv','sample bootstrap_idx i_grid j_grid','ST6','mean_shift sigma_shift failure first_failure rhat bulk tail seed_range sd start_gap is_ess min_chain_is_ess max_chain_share weight_gap mass_gap w_S1_mean w_S2_mean w_S3_mean psq_w_S1 psq_w_S2 psq_w_S3 psq_max_abs_err',desc='生产未达标清单')
    table('Ladder',M/'mr23_longrun_ladder_summary.csv','cell_id ladder_steps','ST6 SF4 R23',fmt=lambda r,c:'f6',desc='独立运行阶梯，UNCHECKED 不作通过')
def make_sim():
    tree('Formal',S/'status.json','ST8 R25 R26',skip=['bridge_pass','seconds'])
    tree('Bridge',H/'audit_status.json','ST8 R25 R26',skip=['sensitivity_sha256'])
    tree('Parity',H/'fullcompare.json','ST8 R25',skip=['signatures','excluded_timing'])
    calc('Bridge.failed_legacy','ST8 R25','Bridge.groups','-','Bridge.legacy_passed','原桥接拒绝组数',unit='groups')
    table('Pilot',H/'bridge_audit.csv','scenario k keep','ST8',desc='预试完整/五点网格复判')
    table('SimGate',X/'sim_gates.csv','scope kind','ST8 R25 R26',fmt={'pass_rate':'p4'},note='扫描和原样中央分列，all 已含两者，重做不加分母')
    calc('Formal.fits','ST8 R25 R26','Formal.scan','+','Formal.central','正式模拟原始位置分母',unit='fits')
    calc('Formal.unmet_rate','ST8 R25 R26','Formal.unmet','/','Formal.fits','正式模拟未达标率','p4')
    calc('Formal.attempts','ST8 R25 R26','Formal.fits','+','Formal.redo','含重做尝试次数',unit='attempts')
    tree('Sense',X/'sim_sensitivity.json','ST8 R25 R26')
    table('Claim',S/'claims.csv','scenario k','ST8 T3 R25 R26',desc='主分析、剔除与最终判定')
    for col,labels in [('pooled',['above_band','below_band','inconclusive','within_band']),('risk',['missing','small_h','supported','not_supported'])]:
        for lab in labels:count('Claim.'+lab,S/'claims.csv','T3 ST8 R25 R26',{col:lab},'最终逐情景×权重判定数')
    def cover(r,c):
        tags='ST7'
        if r['keep']=='all' and c in ['n','spectrum','truth','hits','valid','mean_width','coverage','verdict']:tags+=' T3 R25'
        if r['keep']=='all' and c in ['coverage','mean_width','spectrum','verdict','n','truth']:tags+=' F6'
        if c in ['wilson_lo','wilson_hi','coverage','mean_width','valid','hits']:tags+=' SF5'
        return tags
    def risk(r,c):
        tags='ST8'
        if r['delta']=='0.05' and r['keep']=='all':tags+=' T3 R26 F6'
        if r['delta']=='0.05' and c in ['conditional','upper95','false_hard','hard']:tags+=' SF5'
        return tags
    table('Cov',S/'coverage.csv','scenario k keep method',cover,'n spectrum truth planned valid hits coverage mcse wilson_lo wilson_hi truth_below truth_above mean_width flag_outside excludes90 verdict',
          fmt={'coverage':'p1','wilson_lo':'p2','wilson_hi':'p2','mean_width':'f3','truth':'f2'},desc='命中/有效数，边际区间与宽度')
    table('Risk',S/'hard_risk.csv','scenario k keep delta',risk,'n spectrum truth delta valid hard hard_rate false_hard joint conditional upper95 decision stronger_5pct',
          fmt={'conditional':'p2','upper95':'p2','joint':'p2','hard_rate':'p2','delta':'f2'},note='conditional=f/h。joint=f/valid。单侧 CP 上限。h=0 时条件量 NA。',desc='hard 条件误判')
    table('Est',S/'estimation.csv','scenario k keep grade','ST8','valid count frequency bias mae rmse abs_p90 mean_excluded_mass',desc='分等级点估计误差')
    table('Pair',S/'paired_methods.csv','scenario k keep method1 method2','ST7','pairs delta_coverage mcse_paired only_first only_second delta_width',desc='相同外层数据逐对作差')
    table('Point',S/'intervals.csv','scenario rep k keep','F6','sd error grade pooled_hit',include=lambda r:r['k']=='3' and r['keep']=='all',fmt={'error':'g7','sd':'g7'},desc='S3 四象限，全留。纵坐标取误差绝对值')
    for c in ['coverage','hard_risk','intervals','datasets','blocks','unmet']:
        count('Formal.rows.'+c,S/(c+'.csv'),'ST7 ST8 R25 R26',{},'正式模拟 '+c+' 数据行')
def make_other():
    table('PPC',M/'mr21_ppc_and_alt_models_15.csv','sample model',lambda r,c:'ST4 SF2 R21'+(' F5' if r['sample'] in FOCUS else ''),desc='原样 PPC 或列名指定的重抽统计')
    table('ModelGate',X/'model_gates.csv','sample model','ST4 SF2 F5 R21',desc='原样与重抽按模型分开')
    for m in ('M0','M1','M2','M3'):
        for col in ('ppc_in_sim95_band','orig_passed'):
            count('PPC.'+m+'.'+col,M/'mr21_ppc_and_alt_models_15.csv','ST4 R21 F5',{'model':m,col:'1'},'原样 '+m+' '+col+' 为真')
    count('PPC.grid_rows',M/'mr21_ppc_curves_all.csv','SF2 F5 R21',{},'PPC 节点行数')
    table('Fig6',X/'fig6_recompute.csv','sample em',lambda r,c:'OLD F7 R26' if c in ('abs_unified','nmf_archive','new_mean','new_scan_sd','new_grade','inside_new_sd') else 'OLD',
          fmt=lambda r,c:'f6' if c not in ('inside_new_sd','new_grade') else '',desc='原图取证与统一配对')
    table('Fig6Source',F,'sample em','OLD',desc='投稿工作副本')
    table('Fig7Source',U,'sample em','F7','nmf',desc='由归档年龄复核的 NMF')
    table('MAE',X/'fig6_mae.csv','version group',lambda r,c:'F7 R26' if r['version']=='unified' else 'OLD',fmt={'mae':'f2','sum_abs':'f6'},desc='逐点绝对差算术平均')
    count('Fig7.n',X/'fig6_recompute.csv','F7 R26',{},'方法对照点数')
    count('Fig7.inside',X/'fig6_recompute.csv','F7 R26',{'inside_new_sd':'1'},'绝对差不超过一个新扫描 SD 的点数')
    cr=X/'paperA_crossref.json'
    for k,pa in {'year':['published-print','date-parts',0,0],'month':['issued','date-parts',0,1],'title':['title',0],'author_first':['author',0,'given'],'author_last':['author',0,'family'],'doi':['DOI'],'volume':['volume'],'article':['article-number'],'journal':['container-title',0],'registered':['created','date-time']}.items():
        js('PaperA.'+k,cr,['message']+pa,'REF F7 R26','Crossref '+k,unit='bibliographic',note='https://api.crossref.org/works/10.1016/j.cageo.2026.106341')
    table('Curve',M/'mr21_ppc_curves_all.csv','sample model age_Ma',lambda r,c:'SF2 F5' if r['sample'] in FOCUS else 'SF2','age_Ma ecdf_obs cdf_pred_mean ecdf_sim95_lo ecdf_sim95_hi',fmt=lambda r,c:'g7',desc='PPC 曲线及同时带')
def locate(loc):
    if loc['kind']=='json':return json.dumps(loc['key_path'],ensure_ascii=False,separators=(',',':'))
    if loc['kind']=='derived':return ' '.join(loc['variables'].get(v,v) for v in loc['formula'].split())
    return ', '.join(k+'='+v for k,v in loc['filters'].items())+' → '+loc.get('column','COUNT(*)')
def md():
    j=json.loads((W/'numbers_ledger_v1.json').read_text());groups=defaultdict(list)
    for e in j['entries']:
        for g in e['used_in']:groups[g].append(e)
    assert set(groups)==set(USE.values())
    paths={s['path']:f'P{i:03}' for i,s in enumerate(j['sources'],1)}
    esc=lambda x:str(x).replace('|','&#124;').replace('\n',' ')
    byid={e['id']:e for e in j['entries']}
    with (W/'numbers_ledger_v1.md').open('w') as f:
        def w(s=''):f.write(s+'\n')
        w('# Numerical ledger\n')
        w(f"共 **{j['entry_count']:,}** 个唯一条目，含 {sum(e['id'].startswith('Curve.') for e in j['entries']):,} 个 PPC 横坐标、曲线和同时带标量。同一 id 可在多个用途下出现。优先用 JSON 的 raw_value 做图和判定。\n")
        w('按用途点击索引。长表每 250 行分段。Pxxx 在文末对应完整路径和 SHA-256。空字段按 NA 处理。图上坐标不舍入，展示值用于标注。\n')
        w(' | '.join(f'[{k} · {len(groups[v]):,}](#group-{k})' for k,v in USE.items())+' | [文件索引](#files)\n')
        w('## 防止口径漂移\n')
        for a in j['highlights']:
            w('- '+'  ·  '.join(f"`{k}` **{byid[k]['display_value']}**" for k in a))
        w('\n'+j['interpretation']+'\n')
        for k,g in USE.items():
            w(f'<a id="group-{k}"></a>\n\n## {g} · {len(groups[g]):,}\n')
            for i,e in enumerate(groups[g]):
                if i%250==0:
                    if i:w('\n[回到本节](#group-'+k+')\n')
                    w('| id | 展示 | 原始值 | 来源 | 定位 |')
                    w('|---|---:|---:|---|---|')
                path=e['source_path'];v=e['raw_value']
                w(f"|`{e['id']}`|{esc(e['display_value'])}|{esc(v) if v is not None else 'NA'}|{paths[path]} {Path(path).name}|`{esc(locate(e['locator']))}`|")
            w()
        w('<a id="files"></a>\n\n## 文件索引\n')
        for p in j['sources']:
            w(f"- {paths[p['path']]} `{p['path']}`  \n  `{p['sha256']}` · {p['verification']}")
            if 'recipe' in p:w("  \n  "+p['recipe']+" · "+', '.join(paths[t] for t in p['upstream']))
def main():
    n=prepare()
    for f in ('prepare_freeze.py','build_numbers_ledger_v1.py'):src(W/'code'/f)
    from check_details import details
    src(W/'code/check_details.py')
    details()
    make_real();make_methods();make_sim()
    table('Axis',X/'legacy_axis.csv','sample version','R12 F4',note=lambda r,c:'05FW008 固定 EM 分母接近机器零，倍数不可解释，禁作排序或标注' if r['near_zero']=='1' else '原主轴口径，非配对 d')
    tree('AltRule',X/'module_rules.json','ST4 F5 R21',skip=['ladder_range_le','ladder_rhat_lt','psq_le'])
    for k in ['ladder_range_le','ladder_rhat_lt','psq_le']:js('LongRule.'+k,X/'module_rules.json',[k],'ST6 SF4 R23',k)
    tree('Spec',X/'implementation.json','ST3 T2 R14 R16',fmt={'gpu_validation_reported':'f3'})
    tree('Bench',R/'deploy/data/m13_conditions_30.json','ST3 R13 R14',skip=['conditions'])
    table('Mode',X/'laplace_check.csv','condition rank','SF1 ST3 R13',desc='局部 Laplace 近似，非真实质量',note='待复核。repeated_score 为重复修正，仅作冲突溯源，禁引。',unit={k:'nats' for k in ('log_posterior','laplace_logZ','correction','repeated_score')})
    for key in sorted({r['condition'] for r in rows(X/'laplace_check.csv')}):
        if key.startswith(('C08','C16')):calc('Mode.'+key+'.repeated_gap','REF','Mode.'+key+'.0.repeated_score','-','Mode.'+key+'.2.repeated_score','冲突追溯，重复修正，禁用于稿件','f2','nats')
        if key.startswith(('C08','C16')):calc('Mode.'+key+'.gap','SF1 ST3 R13','Mode.'+key+'.0.laplace_logZ','-','Mode.'+key+'.2.laplace_logZ','局部 Laplace 对数证据差','f2','nats')
    for key in data(X/'overview.json'):
        use=next((tag for kw,tag in [('NMF','F7 OLD R26'),('pdf','OLD'),('grains','T1 F1 R27'),('sites','F1 R27'),('n_axes','F7 F2'),('median_prior','F3 R11 R22'),('indep','ST5 R22'),('inward','ST5 R22'),('prod','ST6 R23 R24'),('paired','SF1 ST3 R13'),('dir','ST2 R11'),('ladder','ST6 R23'),('model','F5 R21'),('m3','ST4 R21'),('curve','SF2 R21')] if kw in key),'F4 R12 R15')
        js('Summary.'+key,X/'overview.json',[key],use,key,fmt='p3' if key.startswith('median_prior') else '')
    make_other()
    highlights=[['T1.SL0931.S3.mean_old','T1.SL0931.S3.mean_new','T1.100821-1.S3.mean_new'],['T1.R31370-S12653.S3.mean_old','T1.R31370-S12653.S3.mean_new','T1.SL0932.S3.mean_new'],
        ['Grade.new.S3.hard','Grade.new.S3.n','Grade.new.all.hard','Grade.new.all.soft','Grade.new.all.very_soft'],
        ['Legacy.R31370-S12652.central_Bayes_over_EM.old','Legacy.R31370-S12652.central_Bayes_over_EM.new','Slope.R31370-S12652.full_n_free_over_fixed_bayes','Slope.R31370-S12652.full_n_free_over_fixed_em'],
        ['Shape.median.old.sig_S2','Shape.median.new.sig_S2'],['Prod.unmet','Prod.total','Formal.unmet','Formal.fits'],
        ['Suite.scientific_gate_summary.isir_gate_unmet','Suite.scientific_gate_summary.isir_fits_total','Suite.compute_verification.verified_total_rows'],
        ['Bridge.legacy_passed','Bridge.strict_passed','Bridge.groups'],['Claim.within_band','Claim.above_band','Claim.below_band','Claim.inconclusive'],
        ['Risk.6.3.all.0p05.false_hard','Risk.6.3.all.0p05.hard','Risk.10.3.all.0p05.false_hard','Risk.10.3.all.0p05.hard'],
        ['MAE.submitted.all.mae','MAE.unified.all.mae','MAE.unified.S3.mae','MAE.unified.S12.mae']]
    for a in highlights:assert all(k in idx for k in a),a
    doc=dict(ledger_version='v1',generated_by='code/build_numbers_ledger_v1.py',entry_count=len(entries),locator_spec=SPEC,display_spec=RULES,
        interpretation='hard < 0.03，soft 含 0.03 和 0.10，very soft > 0.10。以未舍入 SD 判定。等级只描述给定模型和扫描下的离散度。pooled 为敏感性包络。主分析全留，passed 为选择后子集。Central 为 M-R11 原样 α=1。SD、主轴和配对软轴分列。图 7 使用 archive NMF + new Bayes。',highlights=highlights,
        groups=USE,preflight_unique_files=n,sources=sorted(sources.values(),key=lambda z:z['path']),entries=entries)
    with (W/'numbers_ledger_v1.json').open('w') as f:
        json.dump(doc,f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
    md()
    print('ledger',len(entries),len(sources),Counter(x['locator']['kind'] for x in entries))
if __name__=='__main__':main()
