"""Future Table 1 comparison for a completed scan; no sampler entry point."""
from env import *
import pandas as pd
from types import SimpleNamespace
import argparse
scan=SimpleNamespace(SRC_LABELS=('S1','S2','S3'),GRID_KEY=['mean_shift','sigma_shift','bootstrap_idx'])
scan.FIT_KEY=['sample_name',*scan.GRID_KEY]
WM = [f"w_{k}_mean" for k in scan.SRC_LABELS]
WS = [f"w_{k}_std" for k in scan.SRC_LABELS]
L = "log_evidence_proxy"
ACC = "acceptance_fraction"
FOCUS = ("R31370-S12652", "05FW007")
COLS = scan.FIT_KEY + ["n_zircons", "n_walkers", "n_steps", ACC, L] + WM + WS
GRID = pd.MultiIndex.from_product(
    [np.linspace(-.10, .10, 11).round(4), np.linspace(-.20, .20, 11).round(4), range(100)],
    names=scan.GRID_KEY)


def grade(s):
    return "hard" if s < .03 else "very soft" if s > .10 else "soft"


def read_paired(new_path):
    schema=pq.read_schema(new_path);old_path=D/'grains_bayes_gpu.parquet'
    if schema.names[:33]!=pq.read_schema(old_path).names or not all(schema.field(k)==pq.read_schema(old_path).field(k) for k in range(33)):
        raise ValueError('33 column schema mismatch')
    md=json.loads(schema.metadata[b'paper_e_isir'])
    if (md['study'],md['kernel'],md['burn_in'],md['thin'],md['dtype'],md['match'])!=('full','i-SIR+RW',256,1,'float64','nominal'):
        raise ValueError('requires complete production metadata')
    old=pd.read_parquet(old_path,columns=COLS)
    new=pd.read_parquet(new_path,columns=COLS+['passed','failure','retried'])
    return validate(old,new)
def validate(old,new):
    old,new=[a.sort_values(scan.FIT_KEY).reset_index(drop=True) for a in (old,new)]
    if len(old)!=181500 or len(new)!=181500 or old.sample_name.nunique()!=15:raise ValueError('incomplete grid')
    if not (old.n_walkers.eq(64)&old.n_steps.eq(5000)).all():raise ValueError('bad archived run')
    if not (new.n_walkers.eq(8)&new.n_steps.eq(np.where(new.retried,33024,4352))&new.passed.eq(new.failure.eq(''))).all():raise ValueError('inconsistent status')
    for label,d in [('archive',old),('production',new)]:
        if d.isna().any().any() or not np.isfinite(d[COLS[1:]].to_numpy()).all() or d.duplicated(scan.FIT_KEY).any():raise ValueError(label)
        if not d[ACC].between(0,1).all() or (d[WS]<0).any().any() or (d[WM]<0).any().any() or (d[WM]>1).any().any() or (d[WM].sum(axis=1)-1).abs().max()>1e-7:raise ValueError(label)
        for name,g in d.groupby('sample_name'):
            if g.n_zircons.nunique()!=1 or not pd.MultiIndex.from_frame(g[scan.GRID_KEY]).equals(GRID):raise ValueError(name)
    for col in scan.FIT_KEY+['n_zircons']:
        if not old[col].eq(new[col]).all():raise ValueError(col)
    return old,new
# Formulas retained from P/code/compute_table1_compare.py. The stretch acceptance band is old-only.
def diagnostics(g, label, name, jump):
    acc = g[ACC]
    flagged = jump > 20.0
    bad = g.loc[flagged, ["sample_name", "bootstrap_idx"]]
    return dict(sample_name=name, model=label, fits=len(g), jumps_gt20=int(flagged.sum()),
                affected_bootstraps=len(bad.drop_duplicates()), affected_samples=bad.sample_name.nunique(),
                max_jump=jump.max(), acc_mean=acc.mean(), acc_median=acc.median(),
                acc_min=acc.min(), acc_max=acc.max(), acc_outside=int((~acc.between(.2, .5)).sum()) if label=="old" else None)


def summarize(d, label, em):
    # Every fit contributes equally. Flags never remove a row from Table 1.
    jump = d[L] - d.groupby(["sample_name", "bootstrap_idx"])[L].transform("median")
    diag = [diagnostics(d, label, "ALL", jump)]
    rows, ratios = [], []
    for name, g in d.groupby("sample_name"):
        short = name.split("__")[-1]
        n = int(g.n_zircons.iloc[0])
        diag.append(diagnostics(g, label, name, jump.loc[g.index]))
        w = g[WM].to_numpy(dtype=np.float64)
        means, sd, sd1 = w.mean(0), w.std(0, ddof=0), w.std(0, ddof=1)
        for j, k in enumerate(scan.SRC_LABELS):
            rows.append(dict(sample_name=name, n_zircons=n, weight=k, mean=means[j],
                             scan_sd=sd[j], grade=grade(sd[j]), sd_ddof1=sd1[j],
                             grade_ddof1=grade(sd1[j])))
        if short in FOCUS:
            # m3_eigen_probe.py:41-50,78-80. Central prior, sample covariance.
            center = g.loc[(g.mean_shift == 0) & (g.sigma_shift == 0), WM].to_numpy()
            bayes = np.sqrt(np.linalg.eigvalsh(np.cov(center.T, ddof=1))[-1])
            ref = em.loc[short]
            denom = float(ref.sigma_soft_fulln)
            if (ref.n != n or ref["group"] != name.split("__")[0] or
                    not np.isfinite(denom) or denom <= 0):
                raise ValueError(f"{short} 的 EM 参照不匹配")
            ratios.append(dict(sample_name=name, em_sd=denom, central_bayes_sd=bayes,
                               ratio_bayes_em=bayes / denom))
    return pd.DataFrame(rows), pd.DataFrame(diag), pd.DataFrame(
        ratios, columns=["sample_name", "em_sd", "central_bayes_sd", "ratio_bayes_em"])


def compare(old, new, em):
    a, da, ra = summarize(old, "old", em)
    b, db, rb = summarize(new, "new", em)
    table = a.merge(b, on=["sample_name", "n_zircons", "weight"], validate="one_to_one",
                    suffixes=("_old", "_new"))
    table["delta_mean"] = table.mean_new - table.mean_old
    table["delta_scan_sd"] = table.scan_sd_new - table.scan_sd_old
    table["changed"] = table.grade_old != table.grade_new
    table["changed_ddof1"] = table.grade_ddof1_old != table.grade_ddof1_new
    ratios = ra.merge(rb, on=["sample_name", "em_sd"], validate="one_to_one",
                      suffixes=("_old", "_new"))
    ratios["delta_ratio"] = ratios.ratio_bayes_em_new - ratios.ratio_bayes_em_old
    return table, pd.concat([da, db], ignore_index=True), ratios


def em_data():
    return pd.read_csv(D/'results/m3_nscaling_results.csv',converters={'sigma_soft_fulln':float}).set_index('sample')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('parquet',type=Path)
    a=p.parse_args();path=a.parquet.resolve()
    if not path.is_relative_to(R/'results'):raise ValueError('input outside prod_sampler/results')
    old,new=read_paired(path)
    table,diag,ratios=compare(old,new,em_data())
    dest=path.parent/'table1';dest.mkdir()
    for n,d in [('table1_compare',table),('grade_changes',table[table.changed]),('diagnostics',diag),
                ('inflation',ratios),('unresolved',new.loc[~new.passed])]:
        d.to_csv(dest/(n+'.csv'),index=False,mode='x')
    print('全部行等权，未达标行数',(~new.passed).sum())
if __name__=='__main__':main()
