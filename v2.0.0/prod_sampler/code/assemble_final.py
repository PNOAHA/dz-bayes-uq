from pathlib import Path
import csv
R=Path(__file__).resolve().parents[1]
def read(tag):
    with (R/'results'/f'{tag}.csv').open() as f:return list(csv.DictReader(f))
def f(x):return f'{float(x):.6g}'
def appendix():
    lines=['## 附表一　33 列逐项对照','',
           '表中列序与类型来自 [Arrow schema 回读](results/schema.csv)，统计值逐列复查见 [99 项记录](results/columns_test.csv)。','',
           '|序号|原表与新表的同名字段|Arrow 类型|口径|','|---:|---|---|---|']
    for x in read('schema'):
        assert x['archive']==x['production']
        lines.append('|'+x['position']+'|`'+x['archive']+'`|'+x['type']+'|'+x['meaning']+'|')
    lines+=['','## 附表二　各样品在验证集与负载中的表现','',
       '主要事件按预登记选择。范围只描述本次验证格。末三列单独统计吞吐子集。源表为 [样品汇总](results/samples.csv) 和 [负载分样品表](results/load_samples.csv)。','',
       '|样品|验证格|主要事件|独立质量范围|最大权重差|负载格|补算|未过|','|---|---:|---|---:|---:|---:|---:|---:|']
    by={a['sample']:a for a in read('load_samples')}
    for x in read('samples'):
        y=by[x['sample']]
        lines.append('|'+x['sample']+'|'+x['n']+'|'+x['event']+'|'+f(x['p_min'])+' – '+f(x['p_max'])+'|'+f(x['dw_max'])+'|'+y['n']+'|'+y['retries']+'|'+y['failed']+'|')
    lines+=['','## 附表三　旧格逐项回放','',
        '按小试编号。三权重取第二版主链均值，事件质量分别取小试 IS、第二版新点 IS 和独立分层 IS。每行小试耗时只记首轮，第二版用时包含所触发的补算，峰池另计。[明细](results/pilot_pairs.csv)保留原始精度。','',
        '|样品|格|S1|S2|S3|小试质量|生产质量|独立质量|小试秒|生产秒|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in read('pilot_pairs'):
        lines.append('|'+a['sample']+'|'+a['pilot_cell']+'|'+'|'.join(f(a[k]) for k in ['w1','w2','w3','pilot_p','prod_p','ref_p','pilot_sec','warm_total'])+'|')
    lines+=['','## 附表四　完整性核验','',
        '按给定快照范围核对，项目源目录排除 .git 内部记录。pilot_files 与 pilot_dir 有重叠，不能把行数相加当作唯一文件数。[逐项 SHA-256](results/integrity_files.csv)及[汇总](results/integrity.csv)可查。','',
        '|范围|核对项|一致|目录新增文件|','|---|---:|---:|---:|']
    for x in read('integrity'):lines.append('|'+x['scope']+'|'+x['count']+'|'+x['ok']+'|'+x['added']+'|')
    lines+=['','[交付清单](SHA256SUMS_prod_sampler.txt)包括本报告、冻结记录、各版代码、结果、试验日志和初始快照。排除清单自身和执行器仍可能写入的 logs_astra_prod_run.log、astra_prod_last_message.txt、astra_prod_exit.txt。']
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    intro=(R/'code/report_front.md').read_text()
    methods=(R/'code/methods_delivery.md').read_text()
    body=intro+'\n'+methods+'\n'+appendix()
    dest=R/'astra_prod_report.md'
    if dest.exists() and dest.stat().st_size:raise FileExistsError(dest)
    with dest.open('a') as report:report.write(body)
