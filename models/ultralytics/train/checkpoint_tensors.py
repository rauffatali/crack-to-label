"""Bounded, non-executing reader for standard torch.save ZIP checkpoints.

No pickle interpreter, imported checkpoint classes, torch.load, or executable
model configuration is used. Symbolic object state is inspected only for
registered parameters and persistent buffers. Unsupported formats fail closed.
Numeric conversion does not establish graph compatibility or training ancestry.
"""
from dataclasses import dataclass
import io
import math
import pickletools
import re
import struct
import zipfile

from core.trainer.checkpoint_identity import canonical_json
from core.trainer.class_map_identity import class_map_digest
from .tensor_weights import _KEY, _WIDTH, inspect_layout

LIMIT = 160 << 20
PICKLE_LIMIT = 4 << 20
MAX_RECORDS = 8192
MAX_OPS = 400000


def _check(condition):
    if not condition:
        raise ValueError("unsupported_checkpoint_encoding")


@dataclass(frozen=True)
class Symbol:
    module: str
    name: str


@dataclass
class Object:
    symbol: Symbol
    args: tuple
    state: object = None


@dataclass(frozen=True)
class Storage:
    key: str
    dtype: str
    count: int


@dataclass(frozen=True)
class Tensor:
    storage: Storage
    offset: int
    shape: tuple
    strides: tuple


_STORAGE = {"FloatStorage":"F32","HalfStorage":"F16","LongStorage":"I64"}
_MARK = object()


def _symbol(value):
    module, name = value.split(" ", 1)
    _check(len(value) <= 256 and re.fullmatch(r"[A-Za-z0-9_.]+",module)
           and re.fullmatch(r"[A-Za-z0-9_]+",name))
    _check(module == "torch" or module.startswith(("torch.","ultralytics.","numpy."))
           or module == "numpy" or (module,name) in {
               ("collections","OrderedDict"),("collections","defaultdict"),
               ("__builtin__","set"),("builtins","set"),("__builtin__","slice"),
               ("builtins","slice"),("_codecs","encode")})
    return Symbol(module,name)


def _storage(args):
    _check(type(args) is tuple and len(args)==5)
    tag, kind, key, location, count = args
    _check(tag=="storage" and type(kind) is Symbol and kind.module=="torch"
           and type(key) is str and re.fullmatch(r"0|[1-9][0-9]{0,5}",key)
           and type(location) is str and re.fullmatch(r"cpu|cuda:[0-9]{1,3}",location)
           and type(count) is int and 0<=count<=LIMIT)
    # Unknown storage types can occur in inert metadata, but never in state.
    return Storage(key,_STORAGE.get(kind.name,kind.name),count)


def _reduce(symbol, args):
    _check(type(symbol) is Symbol and type(args) is tuple)
    key=(symbol.module,symbol.name)
    if key==("collections","OrderedDict"):
        _check(not args)
        return {}
    if key in (("__builtin__","set"),("builtins","set")):
        _check(len(args)==1 and type(args[0]) in (list,tuple)
               and all(type(item) is str for item in args[0]))
        return frozenset(args[0])
    if key in (("torch._utils","_rebuild_tensor"),("torch._utils","_rebuild_tensor_v2")):
        _check(len(args) in (4,6,7))
        storage,offset,shape,strides=args[:4]
        _check(type(storage) is Storage and type(offset) is int and offset>=0
               and type(shape) is tuple and type(strides) is tuple and len(shape)==len(strides)<=8
               and all(type(n) is int and 0<=n<=LIMIT for n in shape)
               and all(type(n) is int and 0<=n<=LIMIT for n in strides))
        count=math.prod(shape)
        span=1+sum((n-1)*s for n,s in zip(shape,strides,strict=True)) if count else 0
        _check(count<=LIMIT and offset+span<=storage.count)
        # Empty and strided auxiliary tensors may appear in inert model metadata.
        # Only contiguous, nonempty persistent state is admitted to conversion.
        return Tensor(storage,offset,shape,strides)
    if key in (("torch._utils","_rebuild_parameter"),("torch._utils","_rebuild_parameter_with_state")):
        _check(len(args) in (3,4) and type(args[0]) is Tensor)
        return args[0]
    # Other permitted symbols remain inert opaque metadata. A symbolic call
    # cannot serve as a tensor, a storage, an attribute dictionary, or a key.
    return Object(symbol,args)


def _decode(raw):
    _check(type(raw) is bytes and 0<len(raw)<=PICKLE_LIMIT and raw[:2]==b"\x80\x02")
    stack,marks,memo=[],[],{}
    def take():
        _check(bool(stack) and stack[-1] is not _MARK)
        return stack.pop()
    def marked():
        _check(bool(marks))
        i=marks.pop()
        _check(i<len(stack) and stack[i] is _MARK)
        values=stack[i+1:]
        del stack[i:]
        return values
    def pairs(target,values):
        _check(type(target) is dict and len(values)%2==0 and len(target)+len(values)//2<=MAX_OPS)
        for key,value in zip(values[::2],values[1::2],strict=True):
            _check(type(key) in (str,int) and key not in target)
            target[key]=value
    for i,(op,arg,pos) in enumerate(pickletools.genops(raw)):
        _check(i<MAX_OPS and len(stack)<MAX_OPS and len(memo)<MAX_OPS)
        name=op.name
        if name=="PROTO":
            _check(pos==0 and arg==2)
        elif name=="STOP":
            _check(pos+1==len(raw) and len(stack)==1 and not marks)
            return take()
        elif name=="MARK":
            _check(len(marks)<256)
            marks.append(len(stack)); stack.append(_MARK)
        elif name in ("NONE","NEWTRUE","NEWFALSE"):
            stack.append({"NONE":None,"NEWTRUE":True,"NEWFALSE":False}[name])
        elif name in ("BININT","BININT1","BININT2","LONG1","LONG4","BINFLOAT","BINUNICODE","SHORT_BINSTRING","BINSTRING"):
            _check(type(arg) in (str,int,float) and (type(arg) is not int or abs(arg)<2**63)
                   and (type(arg) is not str or len(arg)<=PICKLE_LIMIT))
            stack.append(arg)
        elif name=="GLOBAL":
            stack.append(_symbol(arg))
        elif name in ("EMPTY_DICT","EMPTY_LIST","EMPTY_TUPLE"):
            stack.append({} if name=="EMPTY_DICT" else [] if name=="EMPTY_LIST" else ())
        elif name in ("TUPLE","LIST","DICT"):
            values=marked()
            if name=="DICT":
                target={}; pairs(target,values); stack.append(target)
            else:
                stack.append(tuple(values) if name=="TUPLE" else values)
        elif name in ("TUPLE1","TUPLE2","TUPLE3"):
            n=int(name[-1]); values=[take() for _ in range(n)]
            stack.append(tuple(reversed(values)))
        elif name=="SETITEM":
            value,key=take(),take(); pairs(stack[-1],[key,value])
        elif name=="SETITEMS":
            values=marked(); pairs(stack[-1],values)
        elif name in ("APPEND","APPENDS"):
            values=marked() if name=="APPENDS" else [take()]
            _check(type(stack[-1]) is list and len(stack[-1])+len(values)<=MAX_OPS)
            stack[-1].extend(values)
        elif name in ("BINPUT","LONG_BINPUT"):
            _check(type(arg) is int and 0<=arg<MAX_OPS and arg not in memo and stack[-1] is not _MARK)
            memo[arg]=stack[-1]
        elif name in ("BINGET","LONG_BINGET"):
            _check(arg in memo); stack.append(memo[arg])
        elif name=="BINPERSID":
            stack.append(_storage(take()))
        elif name=="REDUCE":
            args,symbol=take(),take()
            stack.append(_reduce(symbol,args))
        elif name=="NEWOBJ":
            args,symbol=take(),take()
            _check(type(symbol) is Symbol and type(args) is tuple)
            stack.append(Object(symbol,args))
        elif name=="BUILD":
            state=take()
            target=stack[-1]
            if type(target) is Object:
                _check(target.state is None)
                target.state=state
            else:
                # OrderedDict state_dict metadata is not model state.
                _check(type(target) is dict and type(state) is dict and set(state)=={"_metadata"})
        else:
            _check(False)
    _check(False)


def _state(root, labels, task):
    if type(root) is dict and root and all(type(key) is str and _KEY.fullmatch(key) and type(value) is Tensor
                                           for key,value in root.items()):
        return root,"state_dict"
    _check(type(root) is dict)
    if "state_dict" in root and not ("model" in root or "ema" in root):
        state=root["state_dict"]
        _check(type(state) is dict and state and all(type(key) is str and _KEY.fullmatch(key)
                                                    and type(value) is Tensor for key,value in state.items()))
        return state,"state_dict"
    role="ema" if root.get("ema") is not None else "model"
    model=root.get(role)
    _check(type(model) is Object and type(model.state) is dict and model.symbol.module=="ultralytics.nn.tasks"
           and model.symbol.name==("SegmentationModel" if task=="segment" else "DetectionModel"))
    names=model.state.get("names")
    if type(names) is dict:
        _check(all(type(key) is int for key in names) and set(names)==set(range(len(labels))))
        names=[names[i] for i in range(len(labels))]
    _check(type(names) is list and names==labels)
    result={}
    # Charge all visited dictionary entries, not just module visits. Shared
    # stateless modules are allowed, but work cannot grow with DAG fan-out.
    remaining=65536
    def charge(count):
        nonlocal remaining
        remaining-=count
        _check(remaining>=0)

    def visit(node,prefix,ancestors):
        charge(1)
        _check(len(prefix)<=256)
        _check(type(node) is Object and type(node.state) is dict and len(ancestors)<64
               and id(node) not in ancestors and node.symbol.module.startswith(("torch.nn.","ultralytics.nn.")))
        state=node.state
        nonpersistent=state.get("_non_persistent_buffers_set",frozenset())
        _check(type(nonpersistent) is frozenset)
        for hook in ("_state_dict_hooks","_state_dict_pre_hooks","_load_state_dict_pre_hooks","_load_state_dict_post_hooks"):
            _check(not state.get(hook))
        for field in ("_parameters","_buffers"):
            values=state.get(field)
            _check(type(values) is dict)
            charge(len(values))
            for key,value in values.items():
                _check(type(key) is str and re.fullmatch(r"[A-Za-z0-9_]+",key))
                if value is None or field=="_buffers" and key in nonpersistent:
                    continue
                name=prefix+key
                _check(type(value) is Tensor and name not in result and _KEY.fullmatch(name) and len(name)<=256
                       and len(result)<MAX_RECORDS)
                result[name]=value
        children=state.get("_modules")
        _check(type(children) is dict)
        charge(len(children))
        for key,value in children.items():
            _check(type(key) is str and re.fullmatch(r"[A-Za-z0-9_]+",key))
            if value is not None:
                visit(value,prefix+key+".",ancestors|{id(node)})
    visit(model,"",set())
    return result,role


def extract(data, spec, labels):
    """Return canonical SafeTensors bytes and the selected serialized role.

    Only standard uncompressed little-endian torch ZIP records are admitted.
    No imported class or graph is ever instantiated. The pinned provider must
    still compare every key, shape and dtype against its local graph.
    """
    try:
        _check(type(data) is bytes and 22<=len(data)<=LIMIT)
        _check(type(labels) is list and 1<=len(labels)<=1000 and all(type(x) is str and 1<=len(x)<=256 and x==x.strip() for x in labels)
               and len(set(labels))==len(labels))
        sig,disk,cd_disk,entries,total,cd_size,cd_offset,comment=struct.unpack_from("<4s4H2LH",data,len(data)-22)
        _check(sig==b"PK\x05\x06" and disk==cd_disk==comment==0 and entries==total
               and 3<=total<=MAX_RECORDS+16 and cd_size<=PICKLE_LIMIT and cd_offset+cd_size<=len(data)-22)
        with zipfile.ZipFile(io.BytesIO(data),"r") as z:
            infos=z.infolist()
            _check(len(infos)==total and sum(item.file_size for item in infos)<=LIMIT)
            records={}
            prefix=None
            for item in infos:
                path=item.filename.split("/",1)
                _check(len(path)==2 and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}",path[0])
                       and path[0] not in (".","..") and (prefix is None or path[0]==prefix))
                prefix=path[0]; name=path[1]
                _check(item.orig_filename==item.filename and name not in records and not item.flag_bits&1 and item.compress_type==zipfile.ZIP_STORED
                       and item.file_size==item.compress_size and item.header_offset<cd_offset
                       and (name in ("data.pkl","byteorder","version",".data/serialization_id",".format_version",".storage_alignment")
                            or re.fullmatch(r"data/(0|[1-9][0-9]{0,5})",name)))
                records[name]=item
            _check("data.pkl" in records and "byteorder" in records and "version" in records
                   and records["data.pkl"].file_size<=PICKLE_LIMIT
                   and records["byteorder"].file_size<=16 and z.read(records["byteorder"])==b"little"
                   and records["version"].file_size<=16 and z.read(records["version"]).strip() in (b"3",b"4"))
            state,role=_state(_decode(z.read(records["data.pkl"])),labels,spec.task)
            _check(1<=len(state)<=MAX_RECORDS)
            fields={"__metadata__":{"resource":spec.resource,"blueprint":spec.blueprint,
                                    "class_map_digest":class_map_digest(labels)}}
            payload=bytearray()
            cache={}
            for name,tensor in sorted(state.items()):
                storage=tensor.storage
                _check(storage.dtype in _WIDTH)
                width=_WIDTH[storage.dtype]
                entry=records.get("data/"+storage.key)
                _check(entry is not None and entry.file_size==storage.count*width)
                stride=1
                for n,actual in zip(reversed(tensor.shape),reversed(tensor.strides),strict=True):
                    _check(n>0 and (n==1 or actual==stride))
                    stride*=n
                size=stride*width
                _check(len(payload)+size<=LIMIT-PICKLE_LIMIT)
                # Read only the bounded record, never write an extracted file.
                if storage.key not in cache:
                    cache[storage.key]=(storage,z.read(entry))
                prior,value=cache[storage.key]
                _check(prior==storage)
                start=tensor.offset*width
                fields[name]={"dtype":storage.dtype,"shape":list(tensor.shape),
                              "data_offsets":[len(payload),len(payload)+size]}
                payload.extend(value[start:start+size])
            header=canonical_json(fields)
            _check(len(header)<=1<<20)
            result=len(header).to_bytes(8,"little")+header+bytes(payload)
            _check(len(result)<=LIMIT)
            inspect_layout(result)
            return result,role
    except (ValueError,TypeError,KeyError,IndexError,OverflowError,UnicodeError,RecursionError,
            zipfile.BadZipFile,NotImplementedError,struct.error) as error:
        raise ValueError("unsupported_checkpoint_encoding") from error
