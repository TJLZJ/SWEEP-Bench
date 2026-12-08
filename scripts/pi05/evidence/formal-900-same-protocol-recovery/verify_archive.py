"""Check copied evidence and lossless route reconstruction; no GPU/full dataset rescan."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 for name,digest in read(ROOT/'ARCHIVE_MANIFEST.json')['files_sha256'].items():assert sha(ROOT/name)==digest,name
 for name,item in read(ROOT/'preparation-file-references.json').items():assert sha(ROOT/'runtime'/name)==item['sha256'],name
 refs=read(ROOT/'final-file-references.json')
 for name,item in refs['references'].items():assert sha(ROOT/'runtime'/name)==item['sha256'],name
 s=ROOT/'runtime/formal-recovery-v1';review=read(s/'final/independent-review.json');profile=read(s/'profile.json');complete=read(s/'complete.json');budget=read(s/'final/budget.json')
 assert sha(s/'final/independent-review.json')=='b73c37ccceeb4bc9211da025b345d64df23b4971d989e23b389fdefa41217e21'
 assert review['status']=='passed' and review['cells']==18 and review['episodes']==900 and review['excluded_partial_episodes']==67
 assert sha(ROOT/'implementation/recover.py')==profile['source_sha256']==review['source_sha256']
 assert sha(s/'profile.json')==review['profile_sha256'] and sha(s/'receipt.json')==review['receipt_sha256']
 assert profile['targets']==[3,7] and len(profile['preserved_routes'])==16
 new=read(ROOT/'derived/replacement-routes.json');routes={**profile['preserved_routes'],**new['data']};assert set(routes)==set(map(str,range(18)))
 value={'protocol_id':profile['protocol_id'],'cells':routes,'original_preserved_unchanged':True}
 rebuilt=hashlib.sha256(json.dumps(value,sort_keys=True,indent=2,allow_nan=False).encode()).hexdigest()
 assert rebuilt==new['derived_from_canonical_routes_sha256']==refs['large_remote_artifacts']['formal-recovery-v1/final/routes.json']['sha256']
 for path,digest in complete['files_sha256'].items():
  if path.endswith('/routes.json'):assert digest==rebuilt
  else:assert sha(s/'final'/Path(path).name)==digest
 assert budget['targets']==[3,7] and budget['excluded_partial_episodes']==67
 assert budget['submission_count_by_index']=={str(i):2 if i in [3,7] else 1 for i in range(18)}
 before=ROOT/'runtime/incidents/213952-terminal-stability/before-receipt.json';after=ROOT/'runtime/launcher-v2/formal/receipt.json';assert sha(before)==sha(after)==sha(ROOT/'runtime/incidents/213952-accounting-duplicate/receipt.json')
 summary=read(s/'final/summary.json');six=read(s/'final/independent-six-conditions.json');table={(x['mode'],x['execute']):x for x in summary['combined_seed_batches']}
 assert sum(x['n'] for x in six)==900 and sum(x['successes'] for x in six)==5
 for row in six:
  actual=table[row['mode'],row['E']];assert row['n']==150 and row['successes']==actual['successes'] and row['wilson95']==actual['wilson95'] and row['success_mean_seconds']==actual['successful_first_seconds_mean']
 outcomes=read(ROOT/'derived/episode-outcomes.json')['data'];assert sum(len(x['episodes']) for x in outcomes.values())==900
 assert sum(ep['success'] for x in outcomes.values() for ep in x['episodes'])==5
 assert sum(ep['end_reason']=='timeout' for x in outcomes.values() for ep in x['episodes'])==25
 print(json.dumps({'status':'archive_verified','formal_cells':18,'episodes':900,'successes':5,'excluded_partial':67,'old_800_preserved':True,'canonical_routes_reconstructed_sha256':rebuilt},indent=2))
if __name__=='__main__':main()
