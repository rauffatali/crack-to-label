"""Non-executing checkpoint extraction regressions; no framework import."""
import io
import struct
import unittest
import zipfile

from models.ultralytics.train import checkpoint_tensors as conversion
from models.ultralytics.train.tensor_weights import declarations, graph_spec, inspect_layout
from models.ultralytics.train.model_support import enumerate_ultralytics_model_targets
from core.trainer.class_map_identity import class_map_digest


def string(value):
    raw = value.encode("utf-8")
    return b"X" + struct.pack("<I", len(raw)) + raw


def dictionary(*pairs):
    return b"}(" + b"".join(string(key)+value for key,value in pairs) + b"u"


def global_(module, name):
    return b"c" + module.encode() + b"\n" + name.encode() + b"\n"


def tensor(*, stride=1, offset=0, size=1, storage_size=1):
    storage = b"(" + string("storage") + global_("torch", "FloatStorage") + string("0") + string("cpu") + b"K"+bytes([storage_size])+b"tQ"
    return global_("torch._utils","_rebuild_tensor_v2") + b"(" + storage+b"K"+bytes([offset])+b"K"+bytes([size])+b"\x85K"+bytes([stride])+b"\x85\x89"+global_("collections","OrderedDict")+b")RtR"


def module(state):
    return global_("ultralytics.nn.tasks","DetectionModel")+b")\x81"+state+b"b"


def archive(payload, *, storage=b"\0\0\x80?", extra=()):
    out=io.BytesIO()
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_STORED) as z:
        z.writestr("archive/data.pkl",b"\x80\x02"+payload+b".")
        z.writestr("archive/data/0",storage)
        z.writestr("archive/byteorder","little")
        z.writestr("archive/version","3\n")
        for key,value in extra:
            z.writestr(key,value)
    return out.getvalue()


class CheckpointExtraction(unittest.TestCase):
    def setUp(self):
        self.spec=next(graph_spec(m.model_digest) for m in enumerate_ultralytics_model_targets()
                       if graph_spec(m.model_digest).resource=="yolov8n.pt")
        self.labels=["crack"]

    def convert(self,data):
        return conversion.extract(data,self.spec,self.labels)

    def test_numeric_state_dict_is_preserved(self):
        data=archive(dictionary(("model.0.weight",tensor())))
        result,role=self.convert(data)
        self.assertEqual(role,"state_dict")
        self.assertEqual(result[-4:],b"\0\0\x80?")
        self.assertEqual(declarations(result,class_map_digest(self.labels),spec=self.spec),
                         {"resource":self.spec.resource,"blueprint":self.spec.blueprint,
                          "class_map_digest":class_map_digest(self.labels)})
        self.assertEqual(len(inspect_layout(result)),64)

    def test_object_checkpoint_is_read_as_inert_tree_and_ema_selected(self):
        leaf=module(dictionary(("_parameters",dictionary(("weight",tensor()))),
                               ("_buffers",b"}"),("_modules",b"}")))
        root=module(dictionary(("_parameters",b"}"),("_buffers",b"}"),
            ("_modules",dictionary(("model",module(dictionary(("_parameters",b"}"),("_buffers",b"}"),
                ("_modules",dictionary(("0",leaf)))))))),
            ("names",b"}K\0"+string("crack")+b"s")))
        result,role=self.convert(archive(dictionary(("model",b"N"),("ema",root))))
        self.assertEqual(role,"ema")
        self.assertEqual(result[-4:],b"\0\0\x80?")
        self.labels=["different"]
        with self.assertRaises(ValueError):
            self.convert(archive(dictionary(("model",root))))

    def test_executable_globals_are_never_invoked(self):
        data=archive(global_("os","system")+string("not an executable test")+b"\x85R")
        with self.assertRaises(ValueError):
            self.convert(data)

    def test_shared_module_state_has_global_traversal_budget(self):
        # Shared stateless activations are legitimate. A shared, padded DAG
        # must not amplify a small symbolic checkpoint into unbounded work.
        symbol=conversion.Symbol("ultralytics.nn.tasks","DetectionModel")
        def node(children=None,padding=0):
            return conversion.Object(symbol,(),{"_parameters":{str(i):None for i in range(padding)},
                "_buffers":{},"_modules":children or {},"names":["crack"]})
        leaf=node()
        shared=node({"left":leaf,"right":leaf})
        state,role=conversion._state({"model":shared},self.labels,"detect")
        self.assertEqual((state,role),({},"model"))
        for _ in range(10):
            leaf=node({"left":leaf,"right":leaf},256)
        with self.assertRaisesRegex(ValueError,"unsupported_checkpoint_encoding"):
            conversion._state({"model":leaf},self.labels,"detect")

    def test_bad_storage_and_archive_paths_fail_closed(self):
        for data in (archive(dictionary(("model.0.weight",tensor(offset=1)))),
                     archive(dictionary(("model.0.weight",tensor(stride=2,size=2,storage_size=2))),storage=bytes(8)),
                     archive(dictionary(("model.0.weight",tensor())),storage=bytes(8)),
                     archive(dictionary(("model.0.weight",tensor())),extra=(("archive/../escape",b"x"),))):
            with self.subTest(data=len(data)),self.assertRaises(ValueError):
                self.convert(data)
