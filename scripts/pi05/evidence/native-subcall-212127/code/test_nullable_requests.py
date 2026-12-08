"""Regression over the actual six request records, not a synthetic nullable dict."""
import copy
import json
from pathlib import Path
import unittest
import runner as r

HERE=Path(__file__).parent

def fixture():return [json.loads(x) for x in (HERE/'failure-211976_33/trace.jsonl').read_text().splitlines()]

class Tests(unittest.TestCase):
    def test_actual_59_step_request_comparison_preserves_unknown_coverage(self):
        trace=fixture();commands=r.reconstruct(trace)
        requests={x['request_id']:x for x in trace if x['event']=='request'}
        observed=[];last=None
        for row in commands:
            if row['request_id']==last:continue
            last=row['request_id'];request=requests[last]
            self.assertEqual(request['observation_step'],row['step']-1)
            # Counterfactual regenerated hashes deliberately arbitrary for the
            # five unknown requests: unknown must not become matched or false.
            actual=requests[0]['input_image_sha256'].copy() if last==0 else {'fixed_cam':'a'*64,'wrist_cam':'b'*64}
            observed.append(r.compare_request_rgb(request,actual))
        self.assertEqual(len(commands),59)
        self.assertEqual([x['observation_step'] for x in observed],[0,10,20,30,40,50])
        self.assertEqual([x['status'] for x in observed],['matched']+['unknown']*5)
        self.assertEqual([x['per_image'] for x in observed[1:]],[None]*5)
        coverage=r.request_coverage(observed)
        self.assertEqual(coverage['known_requests'],1);self.assertEqual(coverage['matched_requests'],1)
        self.assertEqual(coverage['unknown_requests'],5);self.assertFalse(coverage['all_original_requests_verified'])
    def test_known_mismatch_is_not_unknown(self):
        request=next(x for x in fixture() if x['event']=='request')
        changed={**request['input_image_sha256'],'fixed_cam':'0'*64}
        self.assertEqual(r.compare_request_rgb(request,changed)['status'],'mismatch')
    def test_malformed_nonnull_or_actual_hashes_rejected(self):
        request=next(x for x in fixture() if x['event']=='request')
        for invalid in ({},[],{'fixed_cam':'x','wrist_cam':'b'*64},{'fixed_cam':'a'*64}):
            with self.assertRaises(ValueError):r.compare_request_rgb({**request,'input_image_sha256':invalid},request['input_image_sha256'])
            with self.assertRaises(ValueError):r.compare_request_rgb(request,invalid)
    def test_all_raw_chunks_shape_and_finite_and_original_return_boundary(self):
        trace=fixture();rows=r.reconstruct(trace)
        self.assertEqual([x['original_action_returned'] for x in rows],[True]*58+[False])
        for badvalue in (None,[[0]*8]*9,[[0]*7]*10,[[float('nan')]*8]*10):
            broken=copy.deepcopy(trace);next(x for x in broken if x['event']=='request')['raw_action_chunk']=badvalue
            with self.assertRaises(ValueError):r.reconstruct(broken)

if __name__=='__main__':unittest.main()
