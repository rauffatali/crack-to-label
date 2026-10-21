"""Exercise the production exception callback with disposable ASGI routes."""
import ast
import logging
from pathlib import Path
import unittest

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel

from gui.web.backend.local_security import install_local_security


class ExceptionSafetyTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[3] / "gui/web/backend/main.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        handler = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef)
                       and n.name == "unhandled_exception_handler")
        self.assertEqual([ast.unparse(d) for d in handler.decorator_list],
                         ["app.exception_handler(Exception)"])
        constructor = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == "app" for t in n.targets))
        self.assertFalse(any(k.arg == "debug" and ast.literal_eval(k.value)
                             for k in constructor.keywords))
        handler.decorator_list = []
        namespace = {"Request": Request, "JSONResponse": JSONResponse,
                     "logger": logging.getLogger("fixture-errors")}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[handler], type_ignores=[])),
                     str(source), "exec"), namespace)
        self.app = FastAPI()
        self.app.add_exception_handler(Exception, namespace[handler.name])
        install_local_security(self.app)
        self.client = TestClient(self.app, base_url="http://127.0.0.1:7878",
                                 raise_server_exceptions=False)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.assertFalse(self.app.debug)

    def assert_sanitized(self, path):
        with self.assertLogs("fixture-errors", level="ERROR"):
            response = self.client.get(path)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": {"code": "internal_error",
            "message": "The request could not be completed."}})
        for secret in ("ValueError", "ResponseValidationError", "private", "nonce", "Traceback"):
            self.assertNotIn(secret, response.text)

    def test_unexpected_endpoint_and_response_validation(self):
        @self.app.get("/failure")
        def failure():
            raise ValueError("private/path/nonce")

        class Expected(BaseModel):
            value: int

        @self.app.get("/serialization", response_model=Expected)
        def serialization():
            return {"value": "private/path/nonce"}

        self.assert_sanitized("/failure")
        self.assert_sanitized("/serialization")

    def test_serialization_exception_and_typed_errors(self):
        class Broken:
            @property
            def __dict__(self):
                raise ValueError("private/path/nonce")

        @self.app.get("/encoding")
        def encoding():
            return Broken()

        self.assert_sanitized("/encoding")
        for code in (404, 409, 422, 503):
            def typed(status=code):
                raise HTTPException(status, detail={"code": "fixture", "message": "Typed failure."})
            self.app.add_api_route("/typed" + str(code), typed)
            response = self.client.get("/typed" + str(code))
            self.assertEqual(response.status_code, code)
            self.assertEqual(response.json()["detail"]["code"], "fixture")
