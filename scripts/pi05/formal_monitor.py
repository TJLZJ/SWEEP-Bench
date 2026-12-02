"""Run one unchanged formal cell and sample allocated GPU/process-tree memory."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from queue_train import atomic,cleanup


def tree_rss(root_pid):
    rows={}
    for path in Path('/proc').glob('[0-9]*/status'):
        try:
            fields={k:v.strip() for k,v in (line.split(':',1) for line in path.read_text().splitlines() if ':' in line)}
            rows[int(path.parent.name)]=(int(fields['PPid']),int(fields.get('VmRSS','0 kB').split()[0])*1024)
        except (OSError,KeyError,ValueError):pass  # A sampled process may have just exited.
    selected={root_pid}
    while True:
        children={pid for pid,(parent,_) in rows.items() if parent in selected}
        more=children-selected
        if not more:break
        selected.update(more)
    return sum(rows.get(pid,(0,0))[1] for pid in selected)


def main():
    p=argparse.ArgumentParser();p.add_argument('contract',type=Path);p.add_argument('contract_sha256');a=p.parse_args()
    from formal_remote import validate_contract
    c=validate_contract(a.contract,a.contract_sha256)
    root=Path(__file__).resolve().parents[2];os.chdir(root)
    job=os.environ['SLURM_ARRAY_JOB_ID'];index=int(os.environ['SLURM_ARRAY_TASK_ID'])
    output=Path(c['output'])/'resources'/f'{job}_{index}';output.mkdir(parents=True,exist_ok=False)
    uuid=subprocess.check_output([str(root/'.venv/bin/python'),'-c',
        'import torch;u=str(torch.cuda.get_device_properties(0).uuid);print(u if u.startswith("GPU-") else "GPU-"+u)'],text=True).strip()
    cancel={'signal':None}
    def mark(signum,frame):cancel['signal']=signum
    signal.signal(signal.SIGTERM,mark);signal.signal(signal.SIGINT,mark)
    proc=subprocess.Popen(['bash','scripts/pi05/evaluate_matrix.sbatch',c['matrix'],c['matrix_sha256']],start_new_session=True)
    samples=[]
    try:
        with (output/'samples.jsonl').open('x') as stream:
            while True:
                if cancel['signal'] is not None:raise InterruptedError('Formal monitor cancelled')
                used,total=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(',')
                sample={'time':time.time(),'uuid':uuid,'gpu_used_mib':int(used),'gpu_total_mib':int(total),'process_tree_rss_bytes':tree_rss(proc.pid)}
                stream.write(json.dumps(sample)+'\n');stream.flush();samples.append(sample)
                try:code=proc.wait(timeout=2);break
                except subprocess.TimeoutExpired:pass
    finally:cleanup(proc)
    assert code==0,f'Formal worker exit {code}'
    atomic(output/'complete.json',{'samples':len(samples),'uuid':uuid,'sample_interval_seconds':2,
        'sampled_gpu_peak_mib':max(s['gpu_used_mib'] for s in samples),'gpu_total_mib':min(s['gpu_total_mib'] for s in samples),
        'sampled_process_tree_rss_peak_bytes':max(s['process_tree_rss_bytes'] for s in samples),
        'limits':'Sampled device memory and sum of descendant resident pages; not a strict instantaneous maximum; RSS may double-count shared pages.'})


if __name__=='__main__':main()
