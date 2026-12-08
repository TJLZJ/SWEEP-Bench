"""CPU-only diagnostic preparation; no simulator imports or launch entrypoint.

No proxy or native handle is retained across its consumer. Python boundaries
are observable; Vulkan internal waits still require native evidence.
"""
import ast
from collections import Counter
import hashlib
import inspect
import json
import os
from pathlib import Path
import textwrap
import threading
import time


class JsonlSink:
    """Unbuffered new file; no per-marker fsync or hidden background writer."""
    def __init__(self,path):
        self.fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    def __call__(self,row):
        data=(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n').encode()
        while data:
            n=os.write(self.fd,data)
            if n<=0:raise OSError('Marker write made no progress')
            data=data[n:]
    def close(self):
        if self.fd is not None:
            fd,self.fd=self.fd,None
            try:os.fsync(fd)
            finally:os.close(fd)


class Probe:
    def __init__(self, sink, gpu_uuid, context):
        if not isinstance(gpu_uuid,str) or not gpu_uuid:
            raise TypeError('A preverified UUID string is required')
        if not all(isinstance(k,str) and type(v) in (str,int,float,bool,type(None)) for k,v in context.items()):
            raise TypeError('Metadata must contain primitives only')
        self.sink,self.gpu_uuid,self.context=sink,gpu_uuid,dict(context)
        self.owner_thread=threading.get_ident()
        self.sequence,self.last_texture=0,None

    def emit(self, stage, event, texture, error_type=None):
        if threading.get_ident()!=self.owner_thread:
            raise RuntimeError('Single-thread diagnostic scope required')
        row={**self.context,'tag':'DEBUG-sweep-subcall','sequence':self.sequence,
             'pid':os.getpid(),'thread':self.owner_thread,'monotonic_ns':time.monotonic_ns(),
             'gpu_uuid':self.gpu_uuid,'stage':stage,'event':event,'texture':texture}
        if error_type is not None:row['error_type']=error_type
        self.sequence+=1
        self.sink(row)

    def invoke(self, stage, bound, *args, **kwargs):
        result=None
        texture=args[0] if stage=='get_picture_cuda' and args else self.context.get('texture',self.last_texture)
        if stage=='get_picture_cuda':
            if not isinstance(texture,str):raise TypeError('Expected a single texture name')
            self.last_texture=texture
        try:
            self.emit(stage,'enter',texture)
            result=bound(*args,**kwargs)
            self.emit(stage,'exit',texture)
            return result
        except BaseException as exc:
            # Never format or store exception objects, traceback, receiver or result.
            try:self.emit(stage,'error',texture,type(exc).__name__)
            except BaseException:pass
            raise
        finally:
            # Exception tracebacks retain Python frames: remove added GPU refs.
            bound=None;args=();kwargs={};result=None

    def scoped(self, metadata, stage, bound, *args, **kwargs):
        previous=self.context
        try:
            if not all(isinstance(k,str) and type(v) in (str,int,float,bool,type(None)) for k,v in metadata.items()):
                raise TypeError('Nonprimitive call metadata')
            self.context={**previous,**metadata}
            return self.invoke(stage,bound,*args,**kwargs)
        finally:
            self.context=previous
            bound=None;args=();kwargs={};metadata=None


def instrument(function, probe, expected_source_sha256, expected_calls, call_metadata=None):
    """Return an in-memory clone, requiring exact source SHA and call structure.

    Never mutate a class, module or disk file. A future adapter must additionally
    bind the containing package-file SHA before installing any cloned function.
    """
    if function.__code__.co_freevars:raise ValueError('Closures are unsupported')
    source=textwrap.dedent(inspect.getsource(function))
    if hashlib.sha256(source.encode()).hexdigest()!=expected_source_sha256:
        raise ValueError('Function source drift')
    tree=ast.parse(source)
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef) or tree.body[0].decorator_list:
        raise ValueError('Expected one undecorated Python function')
    allowed={'get_picture_cuda','torch','cpu','take_picture','capture'}
    if not expected_calls or not set(expected_calls)<=allowed:raise ValueError('Unsupported call selection')
    counts=Counter(n.func.attr for n in ast.walk(tree)
                   if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                   and n.func.attr in expected_calls)
    if dict(counts)!=expected_calls:raise ValueError('Call AST structure drift')
    helper='_sweep_diagnostic_invoke'
    if any(isinstance(n,ast.Name) and n.id==helper for n in ast.walk(tree)) or helper in function.__globals__:
        raise ValueError('Helper name collision')
    class Transform(ast.NodeTransformer):
        def visit_Call(self,node):
            self.generic_visit(node)
            if isinstance(node.func,ast.Attribute) and node.func.attr in expected_calls:
                metadata=(call_metadata or {}).get(node.func.attr,{})
                expressions=[]
                for value in metadata.values():
                    expression=ast.parse(value,mode='eval').body
                    if not all(isinstance(n,(ast.Name,ast.Attribute,ast.Constant,ast.Load)) for n in ast.walk(expression)):
                        raise ValueError('Metadata expressions may only read approved primitive fields')
                    expressions.append(expression)
                # Leave receiver expressions nested. The bound temporary dies
                # at this same call boundary, before the next subscript/call.
                return ast.copy_location(ast.Call(func=ast.Name(id=helper,ctx=ast.Load()),
                    args=[ast.Dict(keys=[ast.Constant(k) for k in metadata],values=expressions),
                          ast.Constant(node.func.attr),node.func,*node.args],keywords=node.keywords),node)
            return node
    tree=ast.fix_missing_locations(Transform().visit(tree))
    # Compiling a function definition must not re-evaluate default factories or
    # annotations. Restore the already evaluated originals after compilation.
    definition=tree.body[0]
    definition.args.defaults=[]
    definition.args.kw_defaults=[None for _ in definition.args.kwonlyargs]
    definition.returns=None
    for arg in (*definition.args.posonlyargs,*definition.args.args,*definition.args.kwonlyargs):arg.annotation=None
    if definition.args.vararg:definition.args.vararg.annotation=None
    if definition.args.kwarg:definition.args.kwarg.annotation=None
    namespace={**function.__globals__,helper:probe.scoped}
    exec(compile(tree,inspect.getsourcefile(function)+'::diagnostic-clone','exec'),namespace)
    clone=namespace[function.__name__]
    clone.__defaults__,clone.__kwdefaults__=function.__defaults__,function.__kwdefaults__
    clone.__annotations__=function.__annotations__.copy()
    return clone


def instrument_bound(function, probe, target):
    """Fail closed on whole-file, function-source and AST identity changes."""
    path=Path(inspect.getsourcefile(function)).resolve()
    if path!=Path(target['file']).resolve() or hashlib.sha256(path.read_bytes()).hexdigest()!=target['file_sha256']:
        raise ValueError('Containing source file drift')
    source=textwrap.dedent(inspect.getsource(function))
    digest=hashlib.sha256(ast.dump(ast.parse(source),include_attributes=False).encode()).hexdigest()
    if digest!=target['function_ast_sha256']:raise ValueError('Function AST drift')
    return instrument(function,probe,target['function_source_sha256'],target['target_call_counts'],target.get('call_metadata'))
