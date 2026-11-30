"""Collect only unfinished fixed V5 labels; immutable sources and residual caps."""
import argparse, copy, json, os, shutil, signal, subprocess, sys, time
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import resume_v5_remaining as retained
from scripts.run_utility_sampling import read, rows, phase_cost, check
from scripts.run_utility_expansion import audit_records
from evaluation.independent_dev import atomic, append, ResourceLimit
from evaluation.aligned_runtime import AlignedRuntime
from evaluation.utility_labeling_v3 import label_state
from evaluation.gpu_phase_resources import execute
from experience.splits import file_hash

CONFIG = 'configs/evaluation/utility_expansion_v5_labels_resume.json'
OLD = 'outputs/utility_expansion_v5_remaining'
PRIOR_RUNS = ['outputs/utility_expansion_v5', 'outputs/utility_expansion_v5_recovery', OLD]
METRICS = ['tokens', 'model_calls', 'transition_queries', 'audit_capture_bundles']


def apparent_bytes(path):
    """Count live files; only tolerate an atomic temporary file disappearing."""
    total = 0
    def fail(error): raise error
    for directory, dirs, files in os.walk(path, onerror=fail, followlinks=False):
        total += os.stat(directory, follow_symlinks=False).st_size
        for name in files:
            try: total += os.stat(Path(directory)/name, follow_symlinks=False).st_size
            except FileNotFoundError:
                if not name.endswith('.tmp'): raise
    return total


def disk_check(run, cfg):
    if shutil.disk_usage(ROOT).free < cfg['minimum_free_disk_bytes']:
        raise ResourceLimit('Free disk safety floor reached')
    used = sum(apparent_bytes(ROOT/p) for p in PRIOR_RUNS) + apparent_bytes(run)
    if used > cfg['maximum_run_bytes']: raise ResourceLimit('Combined V5 disk cap')


def corpus(verify=False):
    cs, ls, ps = retained.prior(verify)
    old = ROOT/OLD
    cs += [c for p in old.glob('new_*/worker*/cases.jsonl') for c in rows(p)]
    ls += [l for p in old.glob('new_*/worker*/state_labels.jsonl') for l in rows(p)]
    ps += [r for p in old.glob('new_*/worker*/task_pairs.jsonl') for r in rows(p)]
    if len({l['case_id'] for l in ls}) != len(ls): raise ValueError('Duplicate retained label')
    return cs, ls, ps


def pending_upper(ledger):
    if ledger.get('pending_transition'): raise ValueError('Unsettled native transition')
    pending = ledger.get('pending_model')
    return dict(tokens=pending['max_tokens'] if pending else 0, model_calls=int(bool(pending)),
                transition_queries=0, audit_capture_bundles=0)


def remaining_limits(original, spent, upper, train_spent):
    result = {}
    for k in METRICS:
        result[k] = min(original['global_limits'][k]-spent[k]-upper[k],
                        original['phase_limits']['new_train'][k]-train_spent[k]-upper[k])
        if result[k] <= 0: raise ResourceLimit('No remaining '+k+' budget')
    return result


def prepare():
    cfg = read(ROOT/retained.CONFIG)
    old_manifest = read(ROOT/OLD/'manifest.json'); check(old_manifest)
    cs, ls, ps = corpus(verify=True)
    split = read(ROOT/cfg['split']); audit = audit_records(cs, ls, split)
    train_ids = set(split['new_train_task_ids'])
    pairs = [p for p in ps if p['task_id'] in train_ids]
    if len(pairs) != 80 or len({p['task_id'] for p in pairs}) != 80: raise ValueError('Source cohort incomplete')
    old_labels = {l['case_id'] for l in ls}
    tasks = [dict(task_id=p['task_id'], selected=[s for s in p['selected'] if s['case_id'] not in old_labels])
             for p in pairs]
    tasks = sorted([t for t in tasks if t['selected']], key=lambda t:t['task_id'])
    spent = dict.fromkeys(METRICS, 0); upper = dict.fromkeys(METRICS, 0); unresolved = []; seals = {}
    for name in PRIOR_RUNS:
        run = ROOT/name
        cost = phase_cost(run)
        for k in METRICS: spent[k] += cost[k]
        for p in run.glob('*/worker*/ledger.json'):
            d = read(p); calls = rows(p.parent/'generation_calls.jsonl')
            if len(calls) != d['model_calls'] or sum(c['metadata']['usage']['total_tokens'] for c in calls) != d['tokens']:
                raise ValueError('Model journal mismatch: '+str(p))
            u = pending_upper(d)
            for k in METRICS: upper[k] += u[k]
            if u['model_calls']: unresolved.append(dict(ledger=str(p.relative_to(ROOT)), **u, identity=d['pending_model']))
    pre = read(ROOT/'outputs/utility_expansion_v5_preflight/complete.json')
    for k in METRICS: spent[k] += pre.get(k, 0)
    train_spent = {k:sum(read(p)[k] for p in (ROOT/OLD/'new_train').glob('worker*/ledger.json')) for k in METRICS}
    original = read(ROOT/'configs/evaluation/utility_expansion_v5.json')
    limits = remaining_limits(original, spent, upper, train_spent)
    # Seal all reusable records and selected frozen features. Never mutate them.
    for p in (ROOT/OLD).glob('new_*/worker*/*'):
        if p.is_file() and p.suffix in ('.json','.jsonl'): seals[str(p.relative_to(ROOT))] = file_hash(p)
    lookup = {c['case_id']:c for c in cs}
    for t in tasks:
        for s in t['selected']:
            c = lookup[s['case_id']]
            if c['role'] != 'probe_train' or c['task_id'] != t['task_id']: raise ValueError('Illegal state role')
            f = c['feature_file']; seals[f] = file_hash(ROOT/f)
    receipt = dict(prior_known_cost=spent, prior_unresolved_upper=upper, unresolved_requests=unresolved,
        remaining_limits=limits, retained_audit=audit, remaining_tasks=tasks,
        retained_help={r:sum(l['label']=='help' and l['role']==r for l in ls) for r in ['probe_train','probe_validation']},
        completed_old_train_label_tasks=35, completed_new_validation_tasks=40,
        unfinished_states=sum(len(t['selected']) for t in tasks), source_hashes=seals,
        source_episode_replay_not_recollected=True, authorization='User explicitly requested continue collection',
        old_deadline_expired=True, new_window_seconds=86400, original_token_call_query_caps_not_reset=True,
        no_probe_training=True, no_final_test_or_fresh_dev=True)
    if (ROOT/CONFIG).exists(): raise ValueError('Recovery config already exists; no overwrite')
    cfg.update(gpus=[0,1], minimum_gpus=1, gpu_wait_seconds=1800, global_limits=limits,
        phase_limits={'new_train':limits}, wall_seconds=86400, label_resume_receipt='docs/utility_expansion_v5/labels_resume_receipt.json')
    atomic(ROOT/cfg['label_resume_receipt'], receipt); atomic(ROOT/CONFIG, cfg)
    return receipt


def verify_seals(cfg):
    receipt = read(ROOT/cfg['label_resume_receipt'])
    for p, h in receipt['source_hashes'].items():
        if file_hash(ROOT/p) != h: raise ValueError('Retained artifact changed: '+p)
    return receipt


def worker(run, phase, index):
    cfg = read(run/(phase+'_runtime_config.json')); assignment = read(run/(phase+'_gpu_assignment.json'))
    root_cfg = read(ROOT/CONFIG)
    if file_hash(run/(phase+'_runtime_config.json')) != assignment['config_sha256'] or cfg['gpus'] != assignment['gpus']:
        raise ValueError('GPU allocation mismatch')
    if set(cfg) != set(root_cfg) or any(cfg[k] != v for k,v in root_cfg.items() if k != 'gpus'):
        raise ValueError('Method configuration changed')
    receipt = read(ROOT/cfg['label_resume_receipt']); m = read(run/'manifest.json'); check(m)
    tasks = [t for i,t in enumerate(receipt['remaining_tasks']) if i%len(cfg['gpus'])==index]
    out = run/phase/('worker'+str(index)); out.mkdir(parents=True, exist_ok=False)
    c = copy.deepcopy(cfg); c['stage_limits'] = read(run/(phase+'_budgets.json'))[index]
    rt = None
    def stop(*_): raise InterruptedError('Owned label continuation stopped')
    signal.signal(signal.SIGTERM, stop)
    try:
        cs, ls, ps = corpus(); lookup={c['case_id']:c for c in cs}
        full_sources=[v for p in (ROOT/OLD).glob('new_train/worker*/source_steps.jsonl') for v in rows(p)]
        split=read(ROOT/cfg['split']); task_rows={r['task_id']:r for r in split['partitions']['probe_train']}
        source_pairs={p['task_id']:p for p in ps if p['task_id'] in task_rows}
        rt=AlignedRuntime(ROOT,out,c,m['deadline_unix'])
        # Reuse detached pre-action features; no source generation or feature rewrite.
        import torch
        sample=lookup[tasks[0]['selected'][0]['case_id']] if tasks else None
        if sample and torch.load(ROOT/sample['feature_file'],map_location='cpu',weights_only=False)['contract'] != rt.contract:
            raise ValueError('Retained feature/backbone contract differs')
        for t in tasks:
            row=task_rows[t['task_id']]; pair=source_pairs[t['task_id']]
            for s in t['selected']:
                check(m); case=lookup[s['case_id']]
                atomic(out/'progress.json',dict(stage='continued_fixed_state',task=t['task_id'],case=case['case_id']))
                sources=sorted([v for v in full_sources if v['task_id']==t['task_id'] and v['source_policy']==case['source_policy']],key=lambda v:v['step'])
                label_state(rt,row,case,s,sources,pair[case['source_policy']])
            append(out/'completed_tasks.jsonl',dict(task_id=t['task_id'],role='probe_train',new_state_attempts=len(t['selected'])))
        atomic(out/'complete.json',dict(status='complete',ledger=rt.ledger.state))
    except BaseException as e:
        atomic(out/'error.json',dict(type=type(e).__name__,message=str(e),ledger=rt.ledger.state if rt else None)); raise


def finish(run,cfg):
    cs,ls,ps=corpus(verify=True); receipt=read(ROOT/cfg['label_resume_receipt'])
    new=[l for p in run.glob('new_train/worker*/state_labels.jsonl') for l in rows(p)]
    if {l['case_id'] for l in ls}&{l['case_id'] for l in new}:raise ValueError('Repeated old label')
    for p in run.glob('new_train/worker*/ledger.json'):
        d=read(p); calls=rows(p.parent/'generation_calls.jsonl')
        if d['pending_model'] or d['pending_transition']:raise ValueError('Unsettled new request')
        if len(calls)!=d['model_calls'] or sum(c['metadata']['usage']['total_tokens'] for c in calls)!=d['tokens']:raise ValueError('New cost mismatch')
    expected={s['case_id'] for t in receipt['remaining_tasks'] for s in t['selected']}
    if {l['case_id'] for l in new}!=expected:raise ValueError('Fixed label queue incomplete')
    audit=audit_records(cs,ls+new,read(ROOT/cfg['split'])); cost=phase_cost(run)
    counts={role:dict(Counter(l['label'] for l in ls+new if l['role']==role)) for role in ['probe_train','probe_validation','gate_calibration']}
    summary=dict(status='complete_fixed_queue_attempts',by_role=counts,new_label_counts=dict(Counter(l['label'] for l in new)),
        data_audit=audit,new_cost=cost,whole_v5_known_cost={k:receipt['prior_known_cost'][k]+cost[k] for k in METRICS},
        prior_unknown_upper_retained=receipt['prior_unresolved_upper'],no_probe_training=True,no_gate_deployment=True,
        no_test_or_fresh_dev=True,note='Budget Unknown is missing evidence, not a negative; fixed targets not guaranteed')
    atomic(run/'summary.json',summary)
    dest=ROOT/'docs/utility_expansion_v5/labels_resume_results';dest.mkdir(exist_ok=True)
    atomic(dest/'summary.json',summary)


def launch(run):
    cfg=read(ROOT/CONFIG);receipt=verify_seals(cfg)
    if run.exists():raise ValueError('Fresh run only')
    old=read(ROOT/OLD/'manifest.json');check(old)
    run.mkdir(parents=True)
    paths=set(old['source_hashes'])|{CONFIG,cfg['label_resume_receipt'],'scripts/resume_v5_labels.py','scripts/test_v5_labels_resume.py'}
    m=dict(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_hashes={p:file_hash(ROOT/p) for p in paths},started_unix=time.time(),deadline_unix=time.time()+cfg['wall_seconds'],
        profile=cfg,authorization='Continue collection; bounded renewed wall time only, no budget reset')
    atomic(run/'manifest.json',m);disk_check(run,cfg)
    def stop(*_):raise InterruptedError('Owned label-only controller stopped')
    signal.signal(signal.SIGTERM,stop)
    try:
        execute(ROOT,run,'new_train',cfg,m,Path(__file__),disk_check)
        finish(run,cfg);atomic(run/'progress.json',dict(stage='complete',summary='summary.json'))
    except BaseException as e:
        atomic(run/'error.json',dict(type=type(e).__name__,message=str(e)));atomic(run/'progress.json',dict(stage='error',message=str(e)));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--run');parser.add_argument('--phase',default='new_train');parser.add_argument('--worker',type=int)
    args=parser.parse_args()
    if args.prepare:
        result=prepare();print(json.dumps({k:result[k] for k in ['remaining_limits','retained_help','unfinished_states']},indent=2))
    elif not args.run:parser.error('--run is required')
    elif args.worker is not None:worker(Path(args.run).absolute(),args.phase,args.worker)
    else:launch(Path(args.run).absolute())
