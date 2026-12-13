#!/usr/bin/env python3
"""Audit raw runs, then plot observed post-epoch validation accuracy only.
No clock(), GPU-event-only time, total/epochs estimates, interpolation or smoothing.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSIONS = {
    'cpu': ('CPU', 'cpu/main.c'),
    'baseline': ('CUDA baseline', 'cuda_00_baseline/fnn_cuda.cu'),
    'opt1': ('Opt1 selective tiling', 'cuda_01_selective_tiling/fnn_cuda_opt1.cu'),
    'opt2': ('Opt2 forward fusion', 'cuda_02_forward_fusion/fnn_cuda_opt2.cu'),
    'opt3': ('Opt3 register reuse', 'cuda_03_register_reuse/fnn_cuda_opt3.cu'),
}
TIMING = 'monotonic wall: shuffle + train + post-epoch train/validation evaluation; excludes setup/warmup/final test/export'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ''

def read_info(path):
    if not path.exists():
        return {}
    return dict(line.split('=', 1) for line in path.read_text(errors='replace').splitlines() if '=' in line)

def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def version_for(path, info):
    p = path.as_posix().lower()
    impl = info.get('implementation', '').lower()
    if 'incremental' in impl or '/incremental/' in p:
        return None
    for key, token in [('opt3','opt3'), ('opt2','opt2'), ('opt1','opt1')]:
        if token in impl or f'/a_{key}/' in p or f'/results/{key}/' in p:
            return key
    if 'plain cuda' in impl or '/cuda_baseline/' in p or '/a_baseline/' in p:
        return 'baseline'
    if impl.startswith('cpu') or '/results/cpu/' in p or '/a_cpu/' in p:
        return 'cpu'
    return None

def logs_for(path):
    candidates = [path.parent / 'train.log', path.parent.with_suffix('.log'), path.parent.parent / (path.parent.name + '.log')]
    if '/cuda_baseline/training_20ep/' in path.as_posix():
        candidates.append(ROOT/'results/cuda_baseline/logs/cuda_full.log')
    if '/cpu/' in path.as_posix():
        candidates.append(path.parent/'train_full.log')
    return sorted(set(p for p in candidates if p.is_file()))

def audit(paths):
    manifest, data, seen = [], [], set()
    for path in sorted(set(p.resolve() for p in paths)):
        info = read_info(path.parent/'run_info.txt')
        variant = version_for(path, info)
        logs = logs_for(path)
        text = '\n'.join(p.read_text(errors='replace') for p in logs)
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        reasons = []
        low = path.as_posix().lower()
        if variant is None:
            reasons.append('not one of five comparison versions')
        if any(x in low for x in ['profiling', 'smoke', 'tiling_attempt', 'outputs_snapshot']):
            reasons.append('profiling/smoke/failed attempt/duplicate snapshot')
        if len(rows) != 20 or [r.get('epoch') for r in rows] != [str(i) for i in range(1,21)]:
            reasons.append('not a complete 20-epoch run')
        signature = (variant, digest(path))
        if signature in seen:
            reasons.append('byte-identical metrics duplicate')
        # Only canonical historical CPU is admitted without run_info, for epoch plot only.
        historical_cpu = variant == 'cpu' and path == (ROOT/'results/cpu/baseline/metrics.csv').resolve()
        if not historical_cpu:
            required = {'architecture':'784,128,64,10', 'seed':'39', 'batch':'32', 'epochs':'20'}
            if variant != 'cpu':
                required['threads'] = '128'
            if variant in ('opt1','opt2','opt3'):
                required.update(tile='16', gemm_policy='targeted')
            if variant in ('opt2','opt3'):
                required['forward_fusion'] = 'on'
            if variant == 'opt3':
                required['dw1_rows_per_thread'] = '2'
            if any(info.get(k) != v for k,v in required.items()):
                reasons.append('missing/mismatched fixed parameters')
            try:
                if abs(float(info.get('lr','nan')) - .01) > 1e-8 or not math.isfinite(float(info.get('lr','nan'))):
                    reasons.append('learning rate mismatch')
            except ValueError:
                reasons.append('invalid learning rate')
        split_ok = ('Training 48000, validation 12000, test 10000' in text or
                    all(info.get(k)==str(v) for k,v in [('train_count',48000),('val_count',12000),('test_count',10000)]))
        if not split_ok:
            reasons.append('split counts not established by log/info')
        try:
            accuracies = [float(r['val_accuracy']) for r in rows]
            if not all(math.isfinite(a) and 0 <= a <= 1 for a in accuracies):
                reasons.append('invalid validation accuracy')
        except (KeyError, ValueError):
            reasons.append('missing/invalid validation accuracy')
        wall_ok = bool(rows) and all('epoch_wall_s' in r for r in rows)
        if wall_ok:
            try:
                wall_ok = all(math.isfinite(float(r['epoch_wall_s'])) and float(r['epoch_wall_s']) > 0 for r in rows)
            except ValueError:
                wall_ok = False
        if variant == 'cpu' and info.get('timing') != 'monotonic_shuffle_train_trainval_evaluation':
            wall_ok = False
        eligible = not reasons
        if eligible:
            seen.add(signature)
        source = ROOT/VERSIONS[variant][1] if variant else None
        entry = dict(run_id=path.parent.as_posix(), version=variant or 'excluded', metrics_path=path.as_posix(),
                     metrics_sha256=digest(path), logs=';'.join(str(p) for p in logs),
                     run_info=str(path.parent/'run_info.txt') if info else '', source_path=str(source or ''),
                     current_source_sha256=digest(source) if source else '',
                     source_cpu_commit=info.get('source_cpu_commit', (path.parent/'commit.txt').read_text().strip() if (path.parent/'commit.txt').exists() else 'unrecorded'),
                     cuda_source_commit=info.get('source_commit','unrecorded; current source hash is not historical build proof'),
                     parameters=json.dumps(info, sort_keys=True), data_split='48000/12000/10000' if split_ok else 'unverified',
                     profiler='profiling path' if 'profiling' in low else info.get('profiler','not recorded; non-profiling formal/training directory'),
                     timing_definition=TIMING if wall_ok else 'CPU process clock or no valid epoch wall time; excluded from time plots',
                     timing_evidence='current source steady_clock before shuffle; evaluation ends in synchronous D2H metrics read' if wall_ok and variant!='cpu' else info.get('timing','historical CPU clock()'),
                     eligible_accuracy=eligible, eligible_time=eligible and wall_ok,
                     reason='; '.join(reasons + ([] if wall_ok else ['missing comparable epoch wall time'])))
        manifest.append(entry)
        if eligible:
            cumulative = 0.0
            for r in rows:
                if wall_ok:
                    cumulative += float(r['epoch_wall_s'])
                data.append(dict(version=variant, run_id=entry['run_id'], epoch=int(r['epoch']),
                                 val_accuracy_pct=100*float(r['val_accuracy']), val_loss=float(r['val_loss']),
                                 epoch_wall_s=float(r['epoch_wall_s']) if wall_ok else '',
                                 cumulative_epoch_wall_s=cumulative if wall_ok else ''))
    return manifest, data

def analyze(manifest, data, out, plots=True):
    write_csv(out/'source_manifest.csv', manifest)
    write_csv(out/'epoch_observations.csv', data)
    tta=[]
    for m in manifest:
        if not m['eligible_accuracy']:
            continue
        run=[r for r in data if r['run_id']==m['run_id']]
        for threshold in (90,95,96):
            hit=next((r for r in run if r['val_accuracy_pct']>=threshold),None)
            status='missing_epoch_wall_time' if not m['eligible_time'] else 'reached' if hit else 'not_reached'
            tta.append(dict(version=m['version'],run_id=m['run_id'],threshold_pct=threshold,status=status,
                            epoch=hit['epoch'] if hit else 'not_reached',
                            cumulative_epoch_wall_s=hit['cumulative_epoch_wall_s'] if hit and m['eligible_time'] else 'not_reached' if not hit else 'missing'))
    write_csv(out/'time_to_accuracy.csv',tta)
    summaries=[]
    for v in VERSIONS:
        for t in (90,95,96):
            group=[r for r in tta if r['version']==v and r['threshold_pct']==t]
            values=[r['cumulative_epoch_wall_s'] for r in group if r['status']=='reached']
            summaries.append(dict(version=v,threshold_pct=t,n_runs=len(group),n_accuracy_reached=sum(r['epoch']!='not_reached' for r in group),n_timed_reached=len(values),n_missing_time=sum(r['status']=='missing_epoch_wall_time' for r in group),
                                  mean_wall_s=statistics.mean(values) if values else '',
                                  stdev_wall_s=statistics.stdev(values) if len(values)>1 else '',
                                  repeats='seed=39 timing repeats, not independent convergence seeds'))
    write_csv(out/'time_to_accuracy_summary.csv',summaries)
    speedups=[]
    for reference in ['cpu','baseline']:
        for row in summaries:
            if row['version']==reference or row['mean_wall_s']=='':
                continue
            ref=next(s for s in summaries if s['version']==reference and s['threshold_pct']==row['threshold_pct'])
            if ref['mean_wall_s']=='':
                continue
            speedups.append(dict(reference=reference,version=row['version'],threshold_pct=row['threshold_pct'],reference_n=ref['n_timed_reached'],version_n=row['n_timed_reached'],speedup_ratio_of_mean_time_to_accuracy=ref['mean_wall_s']/row['mean_wall_s'],definition='ratio of observed per-run mean threshold epoch wall times; not steady-state train_GPU speedup'))
    write_csv(out/'time_to_accuracy_speedup.csv',speedups,['reference','version','threshold_pct','reference_n','version_n','speedup_ratio_of_mean_time_to_accuracy','definition'])
    missing=[v for v in VERSIONS if not any(m['version']==v and m['eligible_time'] for m in manifest)]
    (out/'limitations.txt').write_text('Missing comparable time data: '+', '.join(missing)+'\nCPU must be rerun for 20 epochs if missing. No CPU/GPU time speedup is computed without CPU wall time.\nHistorical sources have no exact CUDA build commit or dataset hashes; provenance is limited to retained run_info, logs and current source review.\nProfiling/smoke/control configurations and duplicate snapshots are excluded. Same-seed trials measure timing repeatability only. Curves join epoch observations without smoothing or extrapolation.\nTime-to-accuracy includes shuffle, train and evaluation; it is not steady-state train_GPU speedup.\n',encoding='utf-8')
    if not plots:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=dict(zip(VERSIONS,['#444444','#0072B2','#E69F00','#009E73','#CC79A7']))
    for filename,xkey,cuda,log in [('accuracy_vs_epoch','epoch',False,False),('validation_accuracy_vs_time','cumulative_epoch_wall_s',False,False),('validation_accuracy_vs_time_cuda','cumulative_epoch_wall_s',True,False),('validation_accuracy_vs_time_log','cumulative_epoch_wall_s',False,True)]:
        fig,ax=plt.subplots(figsize=(8.2,5.0),layout='constrained')
        for v,(label,_) in VERSIONS.items():
            if cuda and v=='cpu':
                continue
            runs=sorted({r['run_id'] for r in data if r['version']==v and r[xkey]!=''})
            for i,run_id in enumerate(runs):
                rows=[r for r in data if r['run_id']==run_id]
                ax.plot([r[xkey] for r in rows],[r['val_accuracy_pct'] for r in rows],color=colors[v],marker='o',markersize=2.6,linewidth=1.1,alpha=1 if i==0 else .45,label=f'{label} (n={len(runs)})' if i==0 else None)
            if not runs:
                ax.plot([],[],color=colors[v],linestyle=':',label=f'{label}: missing wall time' if xkey!='epoch' else f'{label}: missing data')
        if log:
            ax.set_xscale('log')
        ax.set(xlabel='Epoch' if xkey=='epoch' else 'Cumulative epoch wall time (s)',ylabel='Post-epoch validation accuracy (%)',title='MNIST, seed 39; observed epoch endpoints')
        ax.grid(True,alpha=.2);ax.legend(fontsize=8)
        if missing and not cuda and xkey!='epoch':
            fig.suptitle('Incomplete five-version comparison: missing '+', '.join(missing),fontsize=10)
        save_figure(fig,out/filename)
        plt.close(fig)

def save_figure(fig,stem):
    # The PDF contains the same 200-dpi scientific plot, via Pillow's raster PDF
    # writer. This avoids optional binary font-subsetting dependencies.
    from PIL import Image
    png=stem.with_suffix('.png')
    fig.savefig(png,dpi=200,bbox_inches="tight",pad_inches=0.12)
    with Image.open(png) as im:
        im.convert('RGB').save(stem.with_suffix('.pdf'),resolution=200)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--extra-root',action='append',type=Path,default=[]);p.add_argument('--no-plots',action='store_true');p.add_argument('--incremental-root',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    paths=list((ROOT/'results').rglob('metrics.csv'))
    for root in a.extra_root:
        paths.extend(root.rglob('metrics.csv'))
    manifest,data=audit(paths);analyze(manifest,data,a.out,not a.no_plots)
    if a.incremental_root:
        plot_incremental(a.incremental_root,a.out,not a.no_plots)
    print('Saved analysis to',a.out)

def plot_incremental(root,out,plots=True):
    rows=[]
    for stage in ['b_initial','b_new']:
        path=root/stage/'metrics.csv'
        info=read_info(path.parent/'run_info.txt')
        if info.get('completed')!='true':
            raise ValueError(f'Incomplete incremental stage: {path}')
        with path.open() as stream:
            for row in csv.DictReader(stream):
                row['stage']=stage;rows.append(row)
    first=[r for r in rows if r['stage']=='b_initial' and r['event']=='epoch_end']
    second=[r for r in rows if r['stage']=='b_new']
    if len(first)!=10 or len([r for r in second if r['event']=='epoch_end'])!=5:
        raise ValueError('Expected 10 initial epochs and 5 new-data epochs')
    if second[0]['event']!='loaded_before_update' or abs(float(first[-1]['val_accuracy'])-float(second[0]['val_accuracy']))>1e-10 or abs(float(first[-1]['val_loss'])-float(second[0]['val_loss']))>1e-10:
        raise ValueError('Pre-update validation differs from saved initial model')
    if int(first[-1]['total_updates'])!=12500 or int(second[-1]['total_updates'])!=13750:
        raise ValueError('Unexpected update counts')
    if abs(float(first[-1]['cumulative_epoch_wall_s'])-float(second[0]['cumulative_epoch_wall_s']))>1e-8:
        raise ValueError('Stage wall time discontinuity')
    write_csv(out/'incremental_observations.csv',rows)
    if not plots:
        return
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
    for stage,label in [('b_initial','Initial 40000'),('b_new','New 8000')]:
        rr=[r for r in rows if r['stage']==stage]
        ax.plot([float(r['cumulative_epoch_wall_s']) for r in rr],[100*float(r['val_accuracy']) for r in rr],marker='o',label=label)
    arrival=next(float(r['cumulative_epoch_wall_s']) for r in rows if r['stage']=='b_new')
    ax.axvline(arrival,color='gray',linestyle='--',label='New data arrives; pre-update validation')
    ax.set(xlabel='Cumulative epoch wall time (s)',ylabel='Validation accuracy (%)',title='Incremental Opt3; setup/checkpoint/pre-update evaluation excluded')
    ax.legend();ax.grid(alpha=.2)
    save_figure(fig,out/'incremental_validation_accuracy_vs_time')
    plt.close(fig)

if __name__=='__main__':
    main()