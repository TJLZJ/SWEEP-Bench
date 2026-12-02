import unittest
import numpy as np
from actions import physical_targets,controller_targets,HIGH,LOW
from schedule import ChunkSchedule

class ActionTests(unittest.TestCase):
    def test_rtc_prefix_equals_executable_targets_after_limits(self):
        raw=np.full((10,8),100.,dtype=np.float32);raw[::2]*=-1
        chunk=physical_targets(raw);s=ChunkSchedule(10,3,2,'rtc');hold=physical_targets(np.zeros(8))
        s.cycle(chunk,hold)
        prefix,end=s.prefix(chunk[2])
        np.testing.assert_array_equal(prefix[:2],chunk[3:5])
        controller=controller_targets(prefix);controller[:,7]=(controller[:,7]+1)/2
        np.testing.assert_allclose(controller,prefix)
        self.assertTrue(np.all(prefix>=LOW) and np.all(prefix<=HIGH))
    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):physical_targets(np.full(8,np.nan))

if __name__=='__main__':unittest.main()
