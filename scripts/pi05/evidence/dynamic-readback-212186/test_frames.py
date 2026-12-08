from pathlib import Path
from types import SimpleNamespace as NS
import copy,json,tempfile,unittest
import numpy as np
import torch
import frames as f
import readback

HERE=Path(__file__).parent
NAMES=('head_camera','side_camera_plus_y','side_camera_minus_y','wrist_camera','hand_camera')
def fixture():
    sensors={name:{'rgb':torch.arange(18,dtype=torch.uint8).reshape(1,2,3,3),'depth':torch.arange(6,dtype=torch.int16).reshape(1,2,3,1)} for name in NAMES}
    expected={name:{key:readback.tensor_record(value)[0]['metadata'] for key,value in values.items()} for name,values in sensors.items()}
    state={'actors':{'rod':torch.tensor([[0.,-0.,float('nan'),float('inf')]],dtype=torch.float32)},'count':np.int16(1),'steps':0,'scalar':-0.0}
    return sensors,expected,state

class Tests(unittest.TestCase):
    def test_complete_numeric_roundtrip_preserves_typed_nonfinite_state(self):
        sensors,expected,state=fixture()
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            a=Path(td)/'a';b=Path(td)/'b';a.mkdir();b.mkdir()
            ea=f.snapshot(a,0,NS(get_state_dict=lambda:state),{'sensor_data':sensors},expected)
            eb=f.snapshot(b,0,NS(get_state_dict=lambda:state),{'sensor_data':sensors},expected)
            self.assertTrue(f.compare(a,ea,b,eb)['passed'])
            _,typed,arrays=f.load_frame(a,ea)
            self.assertEqual(typed['items']['actors']['items']['rod']['record']['metadata']['dtype'],'torch.float32')
            self.assertEqual(typed['items']['actors']['items']['rod']['record']['nonfinite']['nan']['count'],1)
            self.assertEqual(len(arrays),12)
    def test_signed_zero_or_pixel_difference_not_equal(self):
        sensors,expected,state=fixture()
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            a=Path(td)/'a';b=Path(td)/'b';a.mkdir();b.mkdir()
            ea=f.snapshot(a,1,NS(get_state_dict=lambda:state),{'sensor_data':sensors},expected)
            changed=copy.deepcopy(state);changed['scalar']=0.0
            eb=f.snapshot(b,1,NS(get_state_dict=lambda:changed),{'sensor_data':sensors},expected)
            self.assertFalse(f.compare(a,ea,b,eb)['typed_physics_equal'])
            sensors['hand_camera']['depth'][0,0,0,0]+=1
            ea=f.snapshot(a,2,NS(get_state_dict=lambda:state),{'sensor_data':sensors},expected)
            sensors['hand_camera']['depth'][0,0,0,0]+=1
            eb=f.snapshot(b,2,NS(get_state_dict=lambda:state),{'sensor_data':sensors},expected)
            self.assertFalse(f.compare(a,ea,b,eb)['all_array_bits_equal'])
    def test_missing_unknown_key_and_dtype_fail_closed(self):
        sensors,expected,state=fixture()
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            d=Path(td)
            for bad in ({**sensors,'unknown':sensors['head_camera']},{k:v for k,v in sensors.items() if k!='hand_camera'}):
                with self.assertRaises(ValueError):f.snapshot(d,0,NS(get_state_dict=lambda:state),{'sensor_data':bad},expected)
            del sensors['head_camera']['depth']
            with self.assertRaises(ValueError):f.snapshot(d,0,NS(get_state_dict=lambda:state),{'sensor_data':sensors},expected)
            sensors,expected,state=fixture();sensors['hand_camera']['depth']=sensors['hand_camera']['depth'].float()
            with self.assertRaises(ValueError):f.snapshot(d,0,NS(get_state_dict=lambda:state),{'sensor_data':sensors},expected)
    def test_snapshot_owns_values_and_detects_file_tampering(self):
        sensors,expected,state=fixture()
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            d=Path(td);entry=f.snapshot(d,0,NS(get_state_dict=lambda:state),{'sensor_data':sensors},expected)
            sensors['head_camera']['rgb'].fill_(99);state['actors']['rod'].fill_(99)
            record,_,arrays=f.load_frame(d,entry)
            self.assertEqual(arrays[record['sensors']['head_camera']['rgb']['archive_key']][0,0,0,0],0)
            p=f.paths(d,0)[1]
            with p.open('ab') as stream:stream.write(b'tampered')
            with self.assertRaises(ValueError):f.load_frame(d,entry)
    def test_exclusive_and_out_of_range(self):
        sensors,expected,state=fixture()
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            d=Path(td);f.snapshot(d,0,NS(get_state_dict=lambda:state),{'sensor_data':sensors},expected)
            with self.assertRaises(FileExistsError):f.snapshot(d,0,NS(get_state_dict=lambda:state),{'sensor_data':sensors},expected)
            with self.assertRaises(ValueError):f.snapshot(d,60,NS(get_state_dict=lambda:state),{'sensor_data':sensors},expected)

if __name__=='__main__':unittest.main()
