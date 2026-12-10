"""Large local research requests preserve legacy workload contracts."""
import unittest
from core.trainer import training_capacity as c, training_run as d, training_workspace as w
from core.trainer.training_submission_intent import validate_intent
from gui.web.backend.schemas import TrainerStartRequest
from tests.core.trainer.test_training_capacity import extended_workload


class LocalResearchTests(unittest.TestCase):
    def test_six_hundred_images_and_research_epochs_are_admitted(self):
        for device in ("cpu","GPU-00000000-0000-0000-0000-000000000000"):
            body, _ = extended_workload("a"*64,600,100,device=device)
            body["workload"]="local_research"
            body["batch_size"]=8
            parsed=TrainerStartRequest.model_validate(body)
            self.assertEqual(parsed.model_dump(),body)
            validate_intent("training",body)

    def test_legacy_and_strict_bounds_remain(self):
        body,_=extended_workload("a"*64,113,1)
        with self.assertRaises(d.TrainingRunError):
            validate_intent("training",body)
        body["workload"]="local_research"
        body["profile"]="strict-linux-cpu-v1"
        with self.assertRaises(ValueError):
            TrainerStartRequest.model_validate(body)

    def test_large_local_recipe_passes_provider_and_budget_validators(self):
        body,request=extended_workload("a"*64,600,100)
        body["workload"]="local_research"
        value=d._decode(request.encoded)
        value["recipe_profile"]=c.LOCAL_RESEARCH_RECIPE
        req=w.ExecutionRequest(d._canonical(value),request.inputs)
        self.assertEqual(req.to_dict()["recipe_profile"],c.LOCAL_RESEARCH_RECIPE)
        c.production_budget(req)
        self.assertGreater(c.production_timing(value).training,1200)


    def test_large_authenticated_transport_and_request(self):
        import hashlib
        from core.trainer import training_executor_protocol as protocol
        body, request = extended_workload("a"*64, 600, 100)
        value = d._decode(request.encoded)
        value["recipe_profile"] = c.LOCAL_RESEARCH_RECIPE
        members = body["split"]["train_member_ids"] + body["split"]["validation_member_ids"]
        inputs = tuple(sorted((*request.inputs,
            *((f"{member}.{ext}", b"fixture") for member in members for ext in ("png", "txt")))))
        value["files"] = [[name, len(data), hashlib.sha256(data).hexdigest()] for name, data in inputs]
        req = w.ExecutionRequest(d._canonical(value), inputs)
        self.assertGreater(len(req.encoded), 65536)
        c.production_budget(req)
        binding = dict(store_id="11111111111141118111111111111111", scope_id="a"*64,
                       run_id="22222222222242228222222222222222",
                       launch_nonce="33333333333343338333333333333333",
                       controller_id="44444444444444448444444444444444")
        boot = protocol.ProviderBootstrap.create(**binding, request={
            "binding": binding, "request_sha256": req.sha256, "epochs": 100,
            "duration_seconds": c.PRODUCTION_RUNTIME_LIMIT_SECONDS,
            "workspace": {}, "execution": value,
            "trusted_stage": {"path": "fixture", "identity": {"platform": "windows", "device": "1", "inode": "2"}},
        })
        decoder = protocol.FrameDecoder(provider=True, bootstrap=True)
        frame = boot.frame()
        received = []
        for offset in range(0, len(frame), 4096):
            received.extend(decoder.feed(frame[offset:offset+4096]))
        self.assertEqual(len(received), 1)
        self.assertEqual(protocol.ProviderProtocol(boot).request["execution"], value)
        with self.assertRaises(d.TrainingRunError):
            protocol.FrameDecoder(provider=True).feed(frame)
