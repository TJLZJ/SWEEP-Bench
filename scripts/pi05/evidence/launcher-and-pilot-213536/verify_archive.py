"""Read-only integrity check of this small archive; never invokes scheduler or GPU."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 manifest=read(ROOT/'ARCHIVE_MANIFEST.json')
 for name,digest in manifest['files_sha256'].items():assert sha(ROOT/name)==digest,name
 references=read(ROOT/'remote-reference-manifest.json')
 assert references['formal_job']=='213952' and references['formal_complete'] is False
 for name,value in references['files'].items():assert sha(ROOT/'runtime'/name)==value['sha256'],name
 for version in ('launcher-v1','launcher-v2'):
  profile=read(ROOT/'runtime'/version/'profile.json');review=read(ROOT/'runtime'/version/'review.json')
  assert sha(ROOT/'implementation'/version/'launch.py')==profile['source_sha256']==review['source_sha256']
  assert sha(ROOT/'runtime'/version/'profile.json')==review['profile_sha256']
 pilot=ROOT/'runtime/pilot';review=read(pilot/'review.json');summary=read(pilot/'summary.json')
 assert sha(pilot/'review.json')=='3964b85397e6b10d671da99cce422c8d597b8c890b2a76911a8df1ff213a77f5'
 assert review['status']=='passed' and review['cells']==6 and review['episodes']==36 and review['artifact_count']==747
 assert sha(pilot/'routes.json')==review['routes_sha256'] and sha(pilot/'summary.json')==review['summary_sha256']
 assert len(summary['cells'])==6 and sum(x['n'] for x in summary['cells'])==36
 assert sum(x['successes'] for x in summary['cells'])==0
 assert all(x['successful_first_seconds_mean'] is None for x in summary['cells'])
 for stage,job in [('pilot','213536'),('formal','213952')]:
  folder=ROOT/'runtime/launcher-v2'/stage;r=read(folder/'receipt.json')
  assert r['job_id']==job
  for key,name in [('intent_sha256','intent.json'),('authorization_sha256','authorization.json'),('response_sha256','response.json')]:assert sha(folder/name)==r[key]
 assert sha(ROOT/'runtime/launcher-v2/pilot/receipt.json')==review['launcher_receipt_sha256']
 zero=read(ROOT/'runtime/launcher-v1/pilot/zero-start-independent-review.json')
 assert zero['job_id']=='212583' and zero['core_claims']==zero['effective_evaluations']==0
 assert review['verification']['prior_zero_start_failures_preserved']==6
 assert review['verification']['total_slurm_submissions_per_cell']==2 and review['verification']['effective_evaluations_per_cell']==1
 print(json.dumps({'archive_files_verified':len(manifest['files_sha256']),'remote_copies_verified':len(references['files']),'pilot':{'episodes':36,'successes':0},'formal':'launch-only / not complete'},indent=2))
if __name__=='__main__':main()
