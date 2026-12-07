import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import replay_prefix38 as replay
from actions import physical_targets,controller_targets
from schedule import ChunkSchedule


class ReplayTests(unittest.TestCase):
    def setUp(self):
        parent=Path('.tmp/prefix-tests');parent.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=parent);self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def fixture(self):
        schedule=ChunkSchedule(10,3,2,'async');hold=np.array([.1,.2,.3,-1.,.4,.5,.6,.7],dtype=np.float32)
        trace=[];commands=[]
        for request in range(13):
            chunk=physical_targets(np.repeat(hold[None],10,axis=0)+np.arange(10,dtype=np.float32)[:,None]*.001)
            trace.append({'event':'request','episode_seed':30022,'request_id':request,'raw_action_chunk':chunk.tolist()})
            for source,target in schedule.cycle(chunk,hold):
                hold=np.asarray(target,dtype=np.float32);step=len(commands)+1
                row={'step':step,'request_id':request,'source':source,'absolute_target':hold.tolist(),
                     'env_action':controller_targets(hold)[None].tolist()};commands.append(row)
                if step<=37:trace.append({'event':'action','episode_seed':30022,**row})
                if step==38:break
        path=self.root/'trace.jsonl';path.write_text(''.join(json.dumps(x)+'\n' for x in trace))
        return {'source_trace':str(path),'source_trace_sha256':replay.frozen.sha(path),'diagnostic_only':True,
                'executed':False,'seed':30022,'speed':.125,'mode':'async','execute':3,'actions':commands}

    def test_all_logged_commands_and_blocked_step_reconstruct_exactly(self):
        prefix=self.fixture();actual=replay.reconstruct(prefix)
        self.assertEqual(actual,prefix['actions']);self.assertEqual(len(actual),38)

    def test_changed_original_trace_or_reconstructed_action_is_rejected(self):
        prefix=self.fixture();modified=copy.deepcopy(prefix);modified['actions'][-1]['env_action'][0][0]+=.001
        with self.assertRaises(AssertionError):replay.reconstruct(modified)
        Path(prefix['source_trace']).write_text('{}\n')
        with self.assertRaises(AssertionError):replay.reconstruct(prefix)

    def images(self):
        images={k:np.zeros((224,224,3),dtype=np.uint8) for k in ('fixed_cam','wrist_cam')}
        (self.root/'initial-images').mkdir()
        for k,v in images.items():Image.fromarray(v).save(self.root/'initial-images'/f'30022-{k}.png')
        state={'initial_images_sha256':{k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in images.items()},'physics':{'q':[1.]}}
        reference={'state':state,'initial_state_sha256':hashlib.sha256(json.dumps(state,sort_keys=True,allow_nan=False).encode()).hexdigest()}
        return images,state,reference

    def test_exact_initial_scene_and_pixels_pass_before_actions(self):
        images,state,reference=self.images();replay.initial_gate(state,reference,images,self.root,reference['initial_state_sha256'])

    def test_initial_state_or_one_pixel_mismatch_stops_gate(self):
        images,state,reference=self.images();changed=copy.deepcopy(state);changed['physics']['q'][0]+=.001
        with self.assertRaises(AssertionError):replay.initial_gate(changed,reference,images,self.root,reference['initial_state_sha256'])
        images['fixed_cam'][0,0,0]=1
        with self.assertRaisesRegex(AssertionError,'RGB'):replay.initial_gate(state,reference,images,self.root,reference['initial_state_sha256'])

    def test_reference_must_match_frozen_prefix_identity(self):
        images,state,reference=self.images()
        with self.assertRaisesRegex(AssertionError,'frozen prefix'):
            replay.initial_gate(state,reference,images,self.root,'different-original-state')


if __name__=='__main__':unittest.main()
