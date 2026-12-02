import copy
import hashlib
import json
from pathlib import Path
import tempfile
import struct
import zlib
import unittest
import numpy as np
from PIL import Image
from pairing import PAIRING_RULE,digest,pixel_metrics,load_png,load_cell,compare_group


def fixture(root,episodes):
    (root/'initial-images').mkdir(exist_ok=True)
    image=np.full((224,224,3),100,np.uint8);sha=hashlib.sha256(image.tobytes()).hexdigest()
    hashes={k:sha for k in ('fixed_cam','wrist_cam')};initials=[];requests=[]
    for ep in episodes:
        seed=ep['episode_seed']
        state={'official_provenance':{'seed':seed},'physics':{'q':[0.]},'prompt':'test','background':['table',0],
            'belt_velocity':[.25],'render_identity':{'sensor_param':{'camera':[1]},'cameras':{'camera':{'near':.01}},
                'scenes':[{'ambient_light':[.3,.3,.3]}],'global_renderer':{'shader_pack':'default','msaa':1,'camera_shader_dir':'default'}},
            'initial_images_sha256':hashes}
        ep['initial_state_sha256']=digest(state)
        initials.append({'episode_seed':seed,'initial_state_sha256':digest(state),'state':state})
        requests.append({'episode_id':seed,'observation_step':0,'image_sha256':hashes})
        for k in hashes:Image.fromarray(image).save(root/'initial-images'/f'{seed}-{k}.png')
    (root/'initial-states.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in initials))
    return requests


class PairingTests(unittest.TestCase):
    def test_max_boundary(self):
        a=np.zeros((224,224,3),np.uint8);b=a.copy();b[0,0,0]=4;pixel_metrics(a,b)
        b[0,0,0]=5
        with self.assertRaises(AssertionError):pixel_metrics(a,b)
    def test_mean_boundary(self):
        a=np.zeros((224,224,3),np.uint8);b=a.copy();b.reshape(-1)[:50]=3;pixel_metrics(a,b)
        b.reshape(-1)[50]=1
        with self.assertRaises(AssertionError):pixel_metrics(a,b)
    def test_changed_pixel_boundary(self):
        a=np.zeros((224,224,3),np.uint8);b=a.copy();b.reshape(-1,3)[:50,0]=1;pixel_metrics(a,b)
        b.reshape(-1,3)[50,0]=1
        with self.assertRaises(AssertionError):pixel_metrics(a,b)
    def test_global_color_and_high_amplitude_fail(self):
        a=np.zeros((224,224,3),np.uint8)
        for b in (a+1,np.pad(np.array([[[255,0,0]]],np.uint8),((0,223),(0,223),(0,0)))):
            with self.assertRaises(AssertionError):pixel_metrics(a,b)
    def test_all_pairs_not_only_baseline(self):
        a=np.full((224,224,3),100,np.uint8);b=a.copy();c=a.copy();b[0,0,0]+=4;c[0,0,0]-=4
        def row(x):return {'strict':{'camera':1},'total_sha256':'x','images':{'fixed_cam':x,'wrist_cam':x}}
        pixel_metrics(a,b);pixel_metrics(a,c)
        with self.assertRaises(AssertionError):compare_group([('base',row(a)),('plus',row(b)),('minus',row(c))])
    def test_camera_or_metadata_change_rejected(self):
        a=np.zeros((224,224,3),np.uint8);x={'strict':{'camera':[1],'physics':[2]},'total_sha256':'x','images':{'fixed_cam':a,'wrist_cam':a}}
        for key in ('camera','physics'):
            y=copy.deepcopy(x);y['strict'][key]=[3]
            with self.assertRaises(AssertionError):compare_group([('a',x),('b',y)])
    def test_png_integrity_and_format_failures(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'input.png';a=np.zeros((224,224,3),np.uint8);sha=hashlib.sha256(a.tobytes()).hexdigest()
            Image.fromarray(a).save(p);np.testing.assert_array_equal(load_png(p,sha),a)
            with self.assertRaises(AssertionError):load_png(p,'wrong')
            for image in [Image.new('RGB',(223,224)),Image.new('RGBA',(224,224)),Image.fromarray(np.zeros((224,224),np.uint16))]:
                image.save(p)
                with self.assertRaises(AssertionError):load_png(p,sha)
            # PIL may silently decode 16-bit RGB as RGB8; enforce the actual PNG header.
            def chunk(tag,data):return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data))
            raw=(b'\0'+bytes(224*3*2))*224
            p.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',224,224,16,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))
            with self.assertRaises(AssertionError):load_png(p,sha)
            p.write_bytes(b'broken')
            with self.assertRaises(Exception):load_png(p,sha)
            p.unlink()
            with self.assertRaises(FileNotFoundError):load_png(p,sha)
    def test_arrays_dtype_and_shape(self):
        a=np.zeros((224,224,3),np.uint8)
        for b in (a.astype(np.float32),a[:223]):
            with self.assertRaises(AssertionError):pixel_metrics(a,b)
    def test_actual_request_and_png_bound_to_initial_record(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);eps=[{'episode_seed':10000}];requests=fixture(root,eps);value={'episodes':eps}
            load_cell(root/'results.json',value,{'initial_inputs':requests})
            changed=copy.deepcopy(requests);changed[0]['image_sha256']['wrist_cam']='wrong'
            with self.assertRaises(AssertionError):load_cell(root/'results.json',value,{'initial_inputs':changed})
            ep=copy.deepcopy(eps);ep[0]['initial_state_sha256']='wrong'
            with self.assertRaises(AssertionError):load_cell(root/'results.json',{'episodes':ep},{'initial_inputs':requests})
            with self.assertRaises(AssertionError):load_cell(root/'results.json',value,{'initial_inputs':[]})
    def test_six_conditions_and_fifteen_pairs(self):
        image=np.zeros((224,224,3),np.uint8);row={'strict':{},'images':{'fixed_cam':image,'wrist_cam':image},'total_sha256':'same'}
        records=[(str(i),row) for i in range(6)]
        self.assertEqual(len(compare_group(records,True)),15)
        with self.assertRaises(AssertionError):compare_group(records[:-1],True)

if __name__=='__main__':unittest.main()
