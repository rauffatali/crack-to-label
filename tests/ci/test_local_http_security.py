"""In-process admission fixtures; no listener, owner storage or worker is used."""

import ast
import asyncio
from pathlib import Path
import unittest

from fastapi import FastAPI, Request, WebSocket
from fastapi.testclient import TestClient
from starlette.middleware.cors import CORSMiddleware
from starlette.websockets import WebSocketDisconnect

from gui.web.backend.local_security import LocalAdmission, install_local_security


class LocalSecurityTests(unittest.TestCase):
    def setUp(self):
        self.effects = []
        self.app = FastAPI()

        @self.app.api_route('/sentinel', methods=['GET', 'POST'])
        async def sentinel(request: Request):
            self.effects.append('route/session/storage')
            await request.body()
            return {'ok': True}

        install_local_security(self.app)
        self.client = TestClient(self.app, base_url='http://127.0.0.1:7878')

    def raw(self, headers, *, method='GET', kind='http', path='/sentinel', app=None):
        sent = []
        reads = []
        scope = dict(type=kind, asgi={'version': '3.0'}, http_version='1.1',
                     method=method, scheme='http' if kind == 'http' else 'ws',
                     path=path, raw_path=path.encode(), query_string=b'', root_path='',
                     headers=headers, server=('127.0.0.1', 7878), client=('127.0.0.1', 32100))

        async def receive():
            reads.append('body/handshake')
            raise AssertionError('denial reached receive')

        async def send(message):
            sent.append(message)

        asyncio.run((app or self.app)(scope, receive, send))
        self.assertEqual(reads, [])
        self.assertEqual(self.effects, [])
        return sent

    def denied(self, headers, *, status=403, **kwargs):
        sent = self.raw(headers, **kwargs)
        self.assertEqual(sent[0]['status'], status)
        self.assertEqual(sent[-1]['body'], b'Local request required.')
        self.assertNotIn(b'access-control-allow-origin', dict(sent[0]['headers']))

    def test_canonical_host_forms(self):
        for host in ['127.0.0.1', '[::1]', 'localhost']:
            for port in ['', ':1', ':65535']:
                with self.subTest(host=host, port=port):
                    r = self.client.get('/sentinel', headers={'Host': host + port})
                    self.assertEqual(r.status_code, 200)
        self.assertEqual(len(self.effects), 9)

    def test_invalid_raw_hosts_before_receive_or_route(self):
        values = [b'', b'evil.example', b'localhost.evil.example', b'127.0.0.1.evil',
                  b'127.1', b'2130706433', b'0177.0.0.1', b'0x7f000001', b'127.000.0.1',
                  b'0.0.0.0', b'[::]', b'192.168.1.2', b'8.8.8.8', b'169.254.0.1',
                  b'::1', b'[::1', b'[::1]]', b'[::ffff:127.0.0.1]', b'[::1%lo0]',
                  b'user@localhost', b'localhost:', b'localhost:0', b'localhost:65536',
                  b'localhost:01', b'localhost:+80', b'localhost:1e2', b'localhost:80:90',
                  b' localhost', b'localhost ', b'localhost\n', b'LOCALHOST', b'localhost.',
                  b'http://localhost', b'localhost/path', b'%6cocalhost', b'localhost\x00', b'\xff']
        for value in values:
            for origin in [[], [(b'origin', b'http://localhost:5173')]]:
                with self.subTest(value=value, origin=origin):
                    self.denied([(b'host', value)] + origin, status=400)

    def test_missing_and_duplicate_host(self):
        for headers in [[], [(b'host', b'localhost'), (b'Host', b'localhost')],
                        [(b'HOST', b'localhost'), (b'host', b'evil.example')]]:
            with self.subTest(headers=headers):
                self.denied(headers, status=400)

    def test_header_names_are_case_insensitive(self):
        r = self.client.get('/sentinel', headers={'HOST': '[::1]:7878', 'ORIGIN': 'http://[::1]:5173'})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers['access-control-allow-origin'], 'http://[::1]:5173')

    def test_local_origins_and_preflight(self):
        for scheme in ['http', 'https']:
            for host in ['127.0.0.1', '[::1]', 'localhost']:
                for port in ['', ':1', ':5173', ':7890', ':65535']:
                    origin = scheme + '://' + host + port
                    with self.subTest(origin=origin):
                        r = self.client.post('/sentinel', headers={'Origin': origin}, content=b'fixture')
                        self.assertEqual(r.status_code, 200)
                        self.assertEqual(r.headers['access-control-allow-origin'], origin)
                        self.assertIn('origin', r.headers['vary'].lower())
                        self.assertEqual(r.headers['access-control-allow-credentials'], 'true')
                        self.assertIn('x-crack-to-label-project-scope', r.headers['access-control-expose-headers'].lower())
                        before = len(self.effects)
                        p = self.client.options('/sentinel', headers={'Origin': origin,
                            'Access-Control-Request-Method': 'POST',
                            'Access-Control-Request-Headers': 'Content-Type, X-Fixture'})
                        self.assertEqual(p.status_code, 200)
                        self.assertEqual(p.headers['access-control-allow-origin'], origin)
                        self.assertIn('origin', p.headers['vary'].lower())
                        self.assertIn('POST', p.headers['access-control-allow-methods'])
                        self.assertIn('x-fixture', p.headers['access-control-allow-headers'].lower())
                        self.assertEqual(len(self.effects), before)

    def test_hostile_origins_direct_and_preflight(self):
        origins = [b'', b'null', b'https://evil.example', b'http://localhost.evil',
                   b'http://127.1', b'http://0x7f000001', b'http://[::ffff:127.0.0.1]',
                   b'http://[::1%lo0]', b'http://user@localhost', b'http://localhost/',
                   b'http://localhost?x', b'http://localhost#x', b'http://localhost:0',
                   b'http://localhost:65536', b'http://localhost:01', b'http://localhost:',
                   b'http://localhost\n', b'http://localhost\\evil', b'//localhost',
                   b'file://localhost', b'HTTP://localhost', b'http://%6cocalhost', b'\xff']
        for origin in origins:
            for method in ['GET', 'POST', 'OPTIONS']:
                headers = [(b'host', b'localhost'), (b'origin', origin)]
                if method == 'OPTIONS':
                    headers.append((b'access-control-request-method', b'POST'))
                with self.subTest(origin=origin, method=method):
                    self.denied(headers, method=method)

    def test_duplicate_origin(self):
        self.denied([(b'host', b'localhost'), (b'origin', b'http://localhost'),
                     (b'Origin', b'http://localhost')])

    def test_missing_http_origin_and_fetch_metadata(self):
        self.assertEqual(self.client.get('/sentinel').status_code, 200)
        self.effects.clear()
        for value in [b'cross-site', b'CROSS-SITE', b' cross-site ']:
            self.denied([(b'host', b'localhost'), (b'sec-fetch-site', value)])

    def test_forwarding_headers_cannot_authorize(self):
        self.denied([(b'host', b'evil.example'), (b'x-forwarded-host', b'localhost'),
                     (b'forwarded', b'host=localhost')], status=400)
        self.denied([(b'host', b'localhost'), (b'origin', b'https://evil.example'),
                     (b'x-forwarded-origin', b'http://localhost')])

    def test_production_installation_and_websocket_families(self):
        backend = Path(__file__).resolve().parents[2] / 'gui' / 'web' / 'backend'
        tree = ast.parse((backend / 'main.py').read_text(encoding='utf-8'))
        installs = [n for n in tree.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                    and isinstance(n.value.func, ast.Name) and n.value.func.id == 'install_local_security']
        self.assertEqual(len(installs), 1)
        self.assertEqual(ast.unparse(installs[0].value), 'install_local_security(app)')
        self.denied([(b'host', b'evil.example')], status=400)
        stack = self.app.middleware_stack
        layers = []
        seen = set()
        for _ in range(32):
            self.assertNotIn(id(stack), seen, 'Middleware chain contains a cycle')
            seen.add(id(stack))
            self.assertTrue(callable(stack), 'Middleware chain contains a non-ASGI layer')
            layers.append(stack)
            if stack is self.app.router:
                break
            self.assertTrue(hasattr(stack, 'app'), 'Middleware chain does not reach the router')
            stack = stack.app
        else:
            self.fail('Middleware chain exceeds the inspection bound')
        admission = [layer for layer in layers if isinstance(layer, LocalAdmission)]
        self.assertEqual(len(admission), 1)
        self.assertIs(type(admission[0]), LocalAdmission)
        self.assertIsInstance(admission[0].app, CORSMiddleware)
        for module in ['ai', 'export', 'dataset', 'collector']:
            tree = ast.parse((backend / 'api' / (module + '.py')).read_text(encoding='utf-8'))
            paths = [d.args[0].value for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef)
                     for d in n.decorator_list if isinstance(d, ast.Call)
                     and isinstance(d.func, ast.Attribute) and d.func.attr == 'websocket']
            self.assertEqual(len(paths), 1)
            path = paths[0].replace('{job_id}', 'fixture')
            app = FastAPI()

            @app.websocket(paths[0])
            async def sentinel(websocket: WebSocket):
                self.effects.append('session/storage/accept')
                await websocket.accept()
                await websocket.close()

            install_local_security(app)
            for headers in [[(b'host', b'localhost')],
                            [(b'host', b'evil.example'), (b'origin', b'http://localhost')],
                            [(b'host', b'localhost'), (b'origin', b'null')],
                            [(b'host', b'localhost'), (b'origin', b'https://evil.example')],
                            [(b'host', b'localhost'), (b'origin', b'http://localhost'),
                             (b'sec-fetch-site', b'cross-site')]]:
                with self.subTest(module=module, headers=headers):
                    messages = self.raw(headers, kind='websocket', path=path, app=app)
                    self.assertEqual(messages, [{'type': 'websocket.close', 'code': 1008,
                                                 'reason': 'Local request required.'}])
            with TestClient(app, base_url='http://localhost') as client:
                with client.websocket_connect('ws://localhost' + path, headers={'Origin': 'http://[::1]:5173'}):
                    pass
            self.assertEqual(self.effects, ['session/storage/accept'])
            self.effects.clear()

    def test_websocket_testclient_denial(self):
        with self.assertRaises(WebSocketDisconnect) as caught:
            with self.client.websocket_connect('/sentinel'):
                self.fail('handshake admitted')
        self.assertEqual(caught.exception.code, 1008)
        self.assertEqual(self.effects, [])

    def test_non_network_scope_passes_through(self):
        seen = []

        async def inner(scope, receive, send):
            seen.append(scope['type'])

        async def unused():
            raise AssertionError('unexpected receive')

        asyncio.run(LocalAdmission(inner)({'type': 'lifespan'}, unused, unused))
        self.assertEqual(seen, ['lifespan'])
