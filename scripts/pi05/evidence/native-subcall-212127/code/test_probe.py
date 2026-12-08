import ast
import gc
import hashlib
import inspect
import signal
import textwrap
import tempfile
import json
from pathlib import Path
import unittest
import weakref

from probe import Probe, instrument, instrument_bound, JsonlSink


def read_images(camera, names):
    return [camera.get_picture_cuda(name).torch()[None, ...] for name in names]


def cpu_image(tensor):
    return tensor.detach().cpu().numpy()


def capture(camera):
    return camera.take_picture()


def named_cpu_images(images):
    rgb=lambda name:images[name].detach().cpu().numpy()
    return {name:rgb(name) for name in images}


default_calls=[]
def make_default():
    default_calls.append(True);return 'unchanged'


def default_reader(tensor, value=make_default()):
    return tensor.cpu(), value


def source_hash(function):
    return hashlib.sha256(textwrap.dedent(inspect.getsource(function)).encode()).hexdigest()


class Tensor:
    def __init__(self, events): self.events = events
    def __getitem__(self, key): self.events.append('getitem'); return 7
    def detach(self): return self
    def cpu(self): self.events.append('cpu'); return self
    def numpy(self): return 'pixels'


class Handle:
    def __init__(self, events, fail): self.events, self.fail = events, fail
    def torch(self):
        self.events.append('torch')
        if self.fail: raise self.fail
        return Tensor(self.events)
    def __del__(self): self.events.append('destroy_handle')


class Camera:
    def __init__(self, events, fail=None): self.events, self.fail, self.refs = events, fail, []
    def get_picture_cuda(self, name):
        self.events.append('get:' + name)
        obj = Handle(self.events, self.fail); self.refs.append(weakref.ref(obj)); return obj
    def take_picture(self): self.events.append('capture'); return None


class Tests(unittest.TestCase):
    def prepare(self, function=read_images, shape=None, sink=None):
        self.rows=[]
        p=Probe(sink or self.rows.append, 'GPU-test', {'camera': 'wrist', 'step': 38})
        return instrument(function, p, source_hash(function), shape or {'get_picture_cuda':1,'torch':1})

    def test_expression_lifetime_and_iteration_equal_original(self):
        expected=[]; self.assertEqual(read_images(Camera(expected), ['Position','Color']), [7,7])
        actual=[]; camera=Camera(actual); fn=self.prepare(); self.assertEqual(fn(camera,['Position','Color']),[7,7])
        self.assertEqual(actual,expected)
        self.assertEqual(actual, ['get:Position','torch','destroy_handle','getitem','get:Color','torch','destroy_handle','getitem'])
        self.assertTrue(all(x() is None for x in camera.refs))
        self.assertEqual([(r['stage'],r['event']) for r in self.rows], [('get_picture_cuda','enter'),('get_picture_cuda','exit'),('torch','enter'),('torch','exit')]*2)
        self.assertEqual([r['texture'] for r in self.rows if r['stage']=='get_picture_cuda' and r['event']=='enter'],['Position','Color'])

    def test_native_exception_and_cancellation_release_without_storing_traceback(self):
        for error in (RuntimeError('native'), KeyboardInterrupt(), SystemExit(75)):
            events=[]; camera=Camera(events,error); fn=self.prepare()
            try: fn(camera,['Color'])
            except BaseException as got:
                self.assertIs(got,error)
                # Original failing Python method keeps self until its traceback clears;
                # clearing it must leave no additional probe-held handle references.
                got.__traceback__=None
            else:self.fail('exception swallowed')
            camera.fail=None; gc.collect()
            self.assertTrue(all(x() is None for x in camera.refs))
            self.assertEqual(self.rows[-1]['event'],'error')
            self.assertTrue(all(not isinstance(v, BaseException) for r in self.rows for v in r.values()))

    def test_hash_or_ast_drift_fails_before_function_runs(self):
        p=Probe(lambda _:None,'GPU-test',{})
        with self.assertRaises(ValueError):instrument(read_images,p,'wrong',{'get_picture_cuda':1,'torch':1})
        with self.assertRaises(ValueError):instrument(read_images,p,source_hash(read_images),{'get_picture_cuda':2,'torch':1})

    def test_cpu_and_capture_values_unchanged(self):
        events=[];fn=self.prepare(cpu_image,{'cpu':1});self.assertEqual(fn(Tensor(events)),'pixels')
        self.assertEqual([r['stage'] for r in self.rows],['cpu','cpu'])
        fn=self.prepare(capture,{'take_picture':1});self.assertIsNone(fn(Camera(events)))
        self.assertEqual(events,['cpu','capture'])

    def test_marker_sink_failure_is_closed_and_no_retained_return_handle(self):
        rows=[]
        def sink(row):
            rows.append(row)
            if row['stage']=='get_picture_cuda' and row['event']=='exit':raise OSError('disk')
        camera=Camera([]);fn=self.prepare(sink=sink)
        try:fn(camera,['Color'])
        except OSError as error:error.__traceback__=None
        else:self.fail('logging error ignored')
        gc.collect();self.assertTrue(all(x() is None for x in camera.refs))

    def test_primitive_context_only_and_no_extra_sync(self):
        with self.assertRaises(TypeError):Probe(lambda _:None,'GPU-test',{'camera':Camera([])})
        fn=self.prepare();self.assertEqual(fn(Camera([]),['Color']),[7])
        self.assertTrue(all(r['gpu_uuid']=='GPU-test' and r['camera']=='wrist' and r['step']==38 for r in self.rows))
        self.assertEqual([r['sequence'] for r in self.rows],list(range(4)))

    def test_default_factory_is_not_executed_again(self):
        count=len(default_calls);fn=self.prepare(default_reader,{'cpu':1})
        self.assertEqual(len(default_calls),count)
        self.assertEqual(fn(Tensor([]))[1],'unchanged')

    def test_file_markers_are_new_exclusive_and_immediately_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'markers.jsonl';sink=JsonlSink(path)
            try:
                fn=self.prepare(sink=sink);fn(Camera([]),['Color'])
                self.assertEqual(len([json.loads(x) for x in path.read_text().splitlines()]),4)
                with self.assertRaises(FileExistsError):JsonlSink(path)
            finally:sink.close()

    def test_real_camera_order_in_lambda_metadata_and_scope_restoration(self):
        rows=[];p=Probe(rows.append,'GPU-test',{'camera':'outer'})
        fn=instrument(named_cpu_images,p,source_hash(named_cpu_images),{'cpu':1},
                      {'cpu':{'camera':'name','texture':"'rgb'"}})
        fn({'side':Tensor([]),'wrist':Tensor([])})
        self.assertEqual([r['camera'] for r in rows],['side','side','wrist','wrist'])
        self.assertTrue(all(r['texture']=='rgb' for r in rows));self.assertEqual(p.context,{'camera':'outer'})

    def test_capture_has_no_stale_texture_after_image_read(self):
        rows=[];p=Probe(rows.append,'GPU-test',{})
        get=instrument(read_images,p,source_hash(read_images),{'get_picture_cuda':1,'torch':1})
        cap=instrument(capture,p,source_hash(capture),{'take_picture':1},{'take_picture':{'texture':'None'}})
        camera=Camera([]);get(camera,['Color']);cap(camera)
        self.assertEqual(p.last_texture,'Color')
        self.assertEqual([r['texture'] for r in rows if r['stage']=='take_picture'],[None,None])

    def test_containing_file_gate_and_ast_gate(self):
        path=Path(inspect.getsourcefile(read_images));src=textwrap.dedent(inspect.getsource(read_images))
        target={'file':str(path),'file_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'function_source_sha256':source_hash(read_images),'function_ast_sha256':hashlib.sha256(ast.dump(ast.parse(src),include_attributes=False).encode()).hexdigest(),
                'target_call_counts':{'get_picture_cuda':1,'torch':1}}
        p=Probe(lambda _:None,'GPU-test',{})
        self.assertEqual(instrument_bound(read_images,p,target)(Camera([]),['Color']),[7])
        for field in ('file_sha256','function_ast_sha256'):
            with self.assertRaises(ValueError):instrument_bound(read_images,p,{**target,field:'wrong'})


if __name__=='__main__':unittest.main()
