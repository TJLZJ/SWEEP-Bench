"""Post-terminal partial snapshot only. No submit, state update, or retry path."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import supplement as s


def main():
    p,rf,c,base=s.validate_profile(full_artifacts=True)
    receipt=s.validate_receipt();state=s.read(s.S/'state.json');terminal=s.read(s.S/'terminal.json')
    s.require(state['status']=='needs_attention' and state['failed'],'Only a terminal incomplete supplement is eligible')
    s.require(state['receipt_sha256']==s.sha(s.S/'receipt.json'),'State receipt changed')
    s.require(terminal['job_id']==receipt['job_id'] and terminal['offqueue'] is True,'Supplement not offqueue')
    rows=s.job_rows(receipt['job_id']);s.require(len(rows)==4 and all(x[0] in s.TERMINAL for x in rows.values()),'Supplement not fully terminal')
    queue=s.query(['squeue','-h','-u','jianzhongchen','-o','%i|%T'])
    s.require(not any(x.split('|')[0]==receipt['job_id'] or x.split('|')[0].startswith(receipt['job_id']+'_') for x in queue.splitlines()),'Supplement still queued')
    s.validate_new_routes(rf,c,state['accepted'],receipt)
    s.require(set(state['accepted'])|set(state['failed'])==set(map(str,s.TARGETS)),'Missing supplement disposition')
    for k,v in state['accepted'].items():
        s.require(rows[int(k)]==('COMPLETED','0:0'),'Accepted noncomplete job')
        rf.preserved(v)
    for k,v in state['failed'].items():s.require(list(rows[int(k)])==[v['state'],v['exit']] and v['no_retry'] is True,'Failed route disposition changed')
    routes=dict(base);routes.update(state['accepted']);s.unique_routes(routes,set(map(int,base))|set(map(int,state['accepted'])))
    s.require(all(routes[k]==v for k,v in base.items()),'Old230 changed')
    from summarize import aggregate
    summary=aggregate([Path(routes[str(i)]['result']) for i in sorted(map(int,routes))],50)
    s.require(summary['protocol_id']==s.PROTOCOL and summary['checkpoint_id']==s.CHECKPOINT,'Partial protocol drift')
    pooled=summary['combined_seed_batches'];missing=sorted(set(range(234))-set(map(int,routes)))
    out=s.S/'partial-after-supplement-v1';out.mkdir(exist_ok=False)
    route_bundle={'schema':1,'partial':True,'complete_cells':len(routes),'episodes':len(routes)*50,'routes':routes,
        'old230_routes_unchanged':True,'profile_sha256':s.sha(s.S/'profile.json'),'old230_bundle_sha256':s.sha(s.PARTIAL/'routes.json'),
        'supplement_state_sha256':s.sha(s.S/'state.json'),'receipt_sha256':s.sha(s.S/'receipt.json')}
    s.save(out/'routes.json',route_bundle);s.save(out/'summary.json',summary)
    for name,values in [('cells.csv',summary['cells']),('pooled-conditions.csv',pooled)]:
        with (out/name).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]),lineterminator='\n');writer.writeheader();writer.writerows(values)
    source={str(f):s.sha(f) for f in [s.S/'profile.json',s.S/'review.json',s.S/'authorization.json',s.S/'intent.json',s.S/'receipt.json',s.S/'state.json',s.S/'terminal.json',s.R/'plan.json',s.R/'state.json',s.PARTIAL/'partial-stage.json',s.PARTIAL/'routes.json',Path(__file__),HERE/'supplement.py']}
    failure_files={str(f):s.sha(f) for f in (s.S/'third-attempt-failures').glob('*.json')}
    s.save(out/'partial-stage.json',{'schema':1,'status':'validated_partial','full_formal_complete':False,'time':time.time(),
        'cells':len(routes),'episodes':len(routes)*50,'retained230':True,'new_complete_indices':sorted(map(int,state['accepted'])),
        'missing_indices':missing,'complete_pooled_conditions':sum(v['n']==150 for v in pooled),
        'partial_pooled_conditions':[{k:v[k] for k in ['speed','mode','execute','n','successes','success_rate']} for v in pooled if v['n']!=150],
        'protocol_id':s.PROTOCOL,'checkpoint_id':s.CHECKPOINT,'source_sha256':source,'third_failure_sha256':failure_files,
        'files_sha256':{x:s.sha(out/x) for x in ['routes.json','summary.json','cells.csv','pooled-conditions.csv']},
        'time_metric':'First success native simulation length / 20Hz, conditioned on success; not wall throughput.',
        'validation_scope':'Old230 all154 artifacts rehashed, new full cells reuse original validate_cell acceptance and all154 artifacts rehashed; frozen aggregate checks all available initial/RGB pairs. Not full matrix, not independent final acceptance.',
        'budget':'Exactly one supplemental array, each target now3 new recovery submissions + one old never-started cancelled submission. No fourth automatic recovery; partial failed episodes excluded.'})
    print(json.dumps({'output':str(out),'cells':len(routes),'episodes':len(routes)*50,'missing':missing,'stage_sha256':s.sha(out/'partial-stage.json')}))

if __name__=='__main__':main()
