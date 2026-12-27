"""Native mask shape evidence and backward-compatible evaluation settings."""
import copy
import io
import unittest
from types import SimpleNamespace
import numpy as np
from PIL import Image

from core.trainer import evaluation, training_run as domain
from gui.web.backend.schemas import TrainerEvaluationSettings
from models.ultralytics.train.pixel_evaluation import verify_pixels, truth_mask, make_preview


PROFILE={"schema_version":1,"boundary_tolerance_pixels":1,"cldice_labels":["crack"]}


class CrackShapeEvaluationTests(unittest.TestCase):
    def test_operating_point_is_bound_independently_of_ap(self):
        from models.ultralytics.train.pixel_evaluation import operating_confidence
        settings = {**evaluation.DEFAULT_SETTINGS, "pixel_confidence_ppm": 350000}
        evaluation.validate_settings(settings)
        self.assertEqual(TrainerEvaluationSettings.model_validate(settings).model_dump(), settings)
        self.assertEqual(operating_confidence(settings), 0.35)
        self.assertEqual(operating_confidence(evaluation.DEFAULT_SETTINGS), 0.001)
        self.assertEqual(settings["confidence_ppm"], 1000)
        for invalid in [True, 0, 1000001, None]:
            with self.assertRaises(domain.TrainingRunError):
                evaluation.validate_settings(dict(settings, pixel_confidence_ppm=invalid))
        intent = dict(schema_version=2, source_run_id="0"*12+"4"+"0"*3+"8"+"0"*15,
                      source_output_sha256="b"*64, checkpoint_role="best", checkpoint_sha256="c"*64,
                      checkpoint_bytes=4, dataset="training_validation", selection=None,
                      pixel_mode="off", max_image_pixels=0, settings=settings)
        with self.assertRaises(domain.TrainingRunError):
            evaluation.validate_intent(intent)
        evaluation.validate_intent(dict(intent, pixel_mode="per_class", max_image_pixels=1024))

    def test_profile_is_explicit_and_old_settings_round_trip(self):
        from core.trainer.evaluation import validate_settings
        self.assertEqual(TrainerEvaluationSettings().model_dump(),evaluation.DEFAULT_SETTINGS)
        settings={**evaluation.DEFAULT_SETTINGS,"shape_metrics":PROFILE}
        validate_settings(settings)
        self.assertEqual(TrainerEvaluationSettings.model_validate(settings).model_dump(),settings)
        for changes in ({"schema_version":2},{"boundary_tolerance_pixels":0},
                        {"boundary_tolerance_pixels":True},{"cldice_labels":["crack","crack"]},
                        {"cldice_labels":[""]},{"cldice_labels":["z","a"]}):
            with self.subTest(changes=changes), self.assertRaises(domain.TrainingRunError):
                validate_settings({**settings,"shape_metrics":{**PROFILE,**changes}})

    def test_identical_displaced_and_interrupted_cracks(self):
        from models.ultralytics.train.shape_metrics import compute_cell, decode_cell
        truth=np.zeros((20,30),dtype=bool)
        truth[10,3:27]=True
        same=decode_cell(compute_cell(truth,truth,applicable=True,tolerance=1),
                         truth.sum(),truth.sum(),truth.shape,applicable=True)
        for key in ("cldice","boundary_fscore","boundary_fscore_sensitivity"):
            self.assertEqual(same[key]["value"],1)
        self.assertEqual(same["assd_pixels"]["value"],0)
        self.assertEqual(same["hd95_pixels"]["value"],0)
        displaced=np.roll(truth,2,axis=0)
        shift=decode_cell(compute_cell(truth,displaced,applicable=True,tolerance=1),
                          truth.sum(),displaced.sum(),truth.shape,applicable=True)
        self.assertEqual(shift["cldice"]["value"],0)
        self.assertEqual(shift["boundary_fscore"]["value"],0)
        self.assertEqual(shift["boundary_fscore_sensitivity"]["value"],1)
        self.assertEqual(shift["assd_pixels"]["value"],2)
        self.assertEqual(shift["hd95_pixels"]["value"],2)
        cut=truth.copy()
        cut[:,12:17]=False
        broken=decode_cell(compute_cell(truth,cut,applicable=True,tolerance=1),
                           truth.sum(),cut.sum(),truth.shape,applicable=True)
        self.assertLess(broken["cldice"]["value"],1)
        self.assertEqual(broken["cldice"]["skeleton_precision"],1)

    def test_empty_and_not_applicable_statuses(self):
        from models.ultralytics.train.shape_metrics import decode_cell
        for truth,pred,status,score in ((0,0,"defined_empty_both",1),(3,0,"defined_empty_mismatch",0),(0,3,"defined_empty_mismatch",0)):
            values=decode_cell(None,truth,pred,(20,30),applicable=True)
            self.assertEqual(values["cldice"]["status"],status)
            self.assertEqual(values["boundary_fscore"]["value"],score)
            self.assertIsNone(values["assd_pixels"]["value"])
            self.assertIsNone(values["hd95_pixels"]["value"])
            self.assertEqual(values["assd_pixels"]["status"],"not_evaluable_empty_both" if not truth and not pred else "undefined_one_sided_empty")
            self.assertEqual(decode_cell(None,truth,pred,(20,30),applicable=False)["cldice"]["status"],"not_applicable")

    def test_comparison_group_requires_same_test_inputs_and_settings_not_same_model(self):
        from gui.web.backend.services.training_test_comparison import project_test_result
        value={"kind":"evaluation","run_id":"a"*32,"verification":"verified",
            "output_sha256":"a"*64,"created_at":"2026-01-01T00:00:00Z",
            "evaluation":{"dataset":"independent_test","source_run_id":"b"*32,
                          "source_output_sha256":"b"*64,"checkpoint_role":"best","checkpoint_sha256":"c"*64,
                          "settings":{**evaluation.DEFAULT_SETTINGS,"shape_metrics":PROFILE},
                          "selection":{"snapshot_id":"d"*64,"member_ids":["e"*64]}},
            "population":{"digest":"f"*64,"labels":["crack"],"target_contract":"fixture"},
            "metrics":{"schema_version":3,"images":1,"box":{"map50_95":.6},"mask":{"map50_95":.5}},
            "pixel_metrics":{"classes":[],"shape_profile":PROFILE,"schema_version":2,
                             "mode":"per_class","geometry":"native","prediction":"binary"},
            "algorithm":{"name":"ultralytics_validation","version":2},
            "provenance":{"model_identity":{"model_family":"yolov8","model_scale":"n","architecture_head":"instance_segment"},
                          "task_identity":{"task_kind":"instance_segmentation"},"geometry_policy":{"kind":"fixture"},
                          "framework_version":"8.4.2","device":"cpu","platform":"windows"}}
        value["metrics"]["classes"] = [
            {"class_id":0,"label":"crack","instances":1,
             "box":{"precision":.7,"recall":.6,"map50":.8,"map50_95":.6},
             "mask":{"precision":.6,"recall":.5,"map50":.7,"map50_95":.5}}]
        first=project_test_result(value)
        self.assertNotIn("instance_classes", first)
        linked = project_test_result(value, include_instance_classes=True)
        self.assertEqual(linked, {**first, "instance_classes": value["metrics"]["classes"]})
        self.assertEqual(linked["classes"], [])  # Pixel evidence is a separate contract.
        recorded = {**value, "verification":"recorded"}
        self.assertIsNone(project_test_result(recorded, include_instance_classes=True))
        self.assertEqual(project_test_result(recorded, allow_recorded=True,
            include_instance_classes=True)["instance_classes"], value["metrics"]["classes"])
        other=copy.deepcopy(value)
        other["evaluation"]["source_run_id"]="c"*32
        other["provenance"]["model_identity"]["model_family"]="yolo11"
        self.assertEqual(project_test_result(other)["comparison_group"],first["comparison_group"])
        other["population"]["digest"]="0"*64
        self.assertNotEqual(project_test_result(other)["comparison_group"],first["comparison_group"])
        other=copy.deepcopy(value)
        other["evaluation"]["settings"]["shape_metrics"]["boundary_tolerance_pixels"]=2
        self.assertNotEqual(project_test_result(other)["comparison_group"],first["comparison_group"])
        other["evaluation"]["dataset"]="training_validation"
        self.assertIsNone(project_test_result(other))
        other["evaluation"]["selection"] = None
        other["provenance"]["snapshot_id"] = "d"*64
        validation = project_test_result(other, include_validation=True, include_instance_classes=True)
        self.assertEqual(validation["dataset"], "training_validation")
        self.assertEqual(validation["instance_classes"], other["metrics"]["classes"])

    def test_exact_nearest_distances_match_pairwise(self):
        from models.ultralytics.train.shape_metrics import directed_distances
        rng=np.random.default_rng(42)
        for size in (1,7,48):
            a=rng.integers(0,64,(size,2)).astype(float)
            b=rng.integers(0,64,(size+2,2)).astype(float)
            expected=np.sqrt(np.min(np.sum((a[:,None]-b[None,:])**2,axis=2),axis=1))
            np.testing.assert_allclose(directed_distances(a,b),expected,rtol=0,atol=1e-12)

    def test_shape_rows_replayed_and_missing_or_impossible_cells_rejected(self):
        from models.ultralytics.train.shape_metrics import compute_cell
        shape=(16,16)
        poly=np.array([.25,.25,.5,.25,.5,.5,.25,.5])
        mask=truth_mask(shape,[poly])
        label=("0 "+" ".join(map(str,poly))+"\n").encode()
        png=io.BytesIO()
        Image.new("RGB",(16,16)).save(png,format="PNG")
        a,b="a"*64,"b"*64
        assets={a+".png":png.getvalue(),b+".png":png.getvalue(),a+".txt":label,b+".txt":b""}
        population=SimpleNamespace(members=(a,b),labels=("crack",))
        n=int(mask.sum())
        rows=[{"member_id":a,"shape":[16,16],"counts":[[0,n,n,n]],
               "shape_cells":[[0,*compute_cell(mask,mask,applicable=True,tolerance=1)]],
               "preview_cells":[{"class_id":0,**make_preview(mask,mask)}]},
              {"member_id":b,"shape":[16,16],"counts":[],"shape_cells":[],"preview_cells":[]}]
        result=verify_pixels(rows,population,assets.__getitem__,shape_profile=PROFILE)
        cls=result["classes"][0]
        self.assertEqual(cls["shape_metrics"]["foreground_positive"]["cldice"]["mean"],1)
        self.assertEqual(cls["shape_metrics"]["foreground_positive"]["hd95_pixels"]["defined_count"],1)
        self.assertEqual(cls["shape_metrics"]["all_images"]["hd95_pixels"]["defined_count"],1)
        self.assertEqual(cls["per_image"][1]["shape_metrics"]["hd95_pixels"]["status"],"not_evaluable_empty_both")
        self.assertEqual(cls["per_image"][0]["shape_preview"],make_preview(mask,mask))
        for mutation in (lambda r:r[0]["preview_cells"].clear(),
                         lambda r:r[0]["preview_cells"][0].__setitem__("bits","AAAA"),
                         lambda r:r[0]["preview_cells"][0].__setitem__("height",99),
                         lambda r:r[0].pop("shape_cells"),lambda r:r[0]["shape_cells"].clear(),
                         lambda r:r[0]["shape_cells"][0].__setitem__(1,1.1),
                         lambda r:r[0]["shape_cells"][0].__setitem__(-1,-1),
                         lambda r:r[1]["shape_cells"].append(r[0]["shape_cells"][0])):
            invalid=copy.deepcopy(rows);mutation(invalid)
            with self.assertRaises(domain.TrainingRunError):
                verify_pixels(invalid,population,assets.__getitem__,shape_profile=PROFILE)
        old=[{k:v for k,v in row.items() if k not in ("shape_cells","preview_cells")} for row in rows]
        self.assertNotIn("shape_metrics",verify_pixels(old,population,assets.__getitem__)["classes"][0])

    def test_preview_preserves_thin_cracks_with_bounded_size(self):
        from models.ultralytics.train.pixel_evaluation import _verify_preview
        truth=np.zeros((1080,1920),dtype=bool)
        truth[540,:]=True
        pred=np.roll(truth,1,axis=0)
        preview=make_preview(truth,pred)
        self.assertEqual(preview["width"],96)
        self.assertEqual(preview["height"],54)
        self.assertLess(len(preview["bits"]),3100)
        self.assertEqual(_verify_preview(preview,truth,int(pred.sum())),preview)
        with self.assertRaises(domain.TrainingRunError):
            _verify_preview(preview,np.zeros_like(truth),int(pred.sum()))
