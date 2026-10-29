"""Dependency-light local checks for proxy outbound connector configuration."""

from __future__ import annotations

import ast
import asyncio
import math
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


PROXY = Path(__file__).with_name("disagg_epd_proxy.py")
ENV_NAME = "VLLM_EPD_PROXY_KEEPALIVE_TIMEOUT_S"


class FakeConnector:
    instances: list[FakeConnector] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.closed = False
        self.instances.append(self)

    async def close(self):
        self.closed = True


class FakeSession:
    instances: list[FakeSession] = []

    def __init__(self, *, timeout, connector, connector_owner):
        self.timeout = timeout
        self.connector = connector
        self.connector_owner = connector_owner
        self.closed = False
        self.instances.append(self)

    async def close(self):
        # The shared connector must remain available until all sessions close.
        assert not self.connector.closed
        self.closed = True


def proxy_namespace(prefill: bool = False) -> dict:
    source = ast.parse(PROXY.read_text(encoding="utf-8"))
    names = {"proxy_keepalive_timeout_s", "on_startup", "on_shutdown"}
    functions = [node for node in source.body if isinstance(
        node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names]
    assert len(functions) == len(names)
    for function in functions:
        function.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[]))
    fake_aiohttp = SimpleNamespace(
        ClientTimeout=lambda **kwargs: kwargs,
        TCPConnector=FakeConnector,
        ClientSession=FakeSession,
    )
    namespace = {"os": os, "math": math, "aiohttp": fake_aiohttp,
                 "app": SimpleNamespace(state=SimpleNamespace(
                     p_urls=["http://prefill"] if prefill else [])),
                 "encode_session": None, "prefill_session": None,
                 "decode_session": None, "outbound_connector": None}
    exec(compile(module, str(PROXY), "exec"), namespace)
    return namespace


class ProxyKeepaliveTests(unittest.TestCase):
    def setUp(self):
        FakeConnector.instances.clear()
        FakeSession.instances.clear()

    def test_default_compatibility(self):
        namespace = proxy_namespace()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV_NAME, None)
            self.assertIsNone(namespace["proxy_keepalive_timeout_s"]())

            async def lifecycle():
                await namespace["on_startup"]()
                self.assertEqual(FakeConnector.instances[0].kwargs,
                                 {"limit": 0, "force_close": False})
                self.assertEqual(len(FakeSession.instances), 2)
                await namespace["on_shutdown"]()

            asyncio.run(lifecycle())
        self.assertTrue(all(session.closed for session in FakeSession.instances))
        self.assertTrue(FakeConnector.instances[0].closed)
        self.assertIsNone(namespace["outbound_connector"])

    def test_explicit_timeout_and_shared_lifecycle(self):
        namespace = proxy_namespace(prefill=True)
        with patch.dict(os.environ, {ENV_NAME: "2"}):
            self.assertEqual(namespace["proxy_keepalive_timeout_s"](), 2.0)

            async def lifecycle():
                await namespace["on_startup"]()
                connector = FakeConnector.instances[0]
                self.assertEqual(connector.kwargs,
                                 {"limit": 0, "force_close": False,
                                  "keepalive_timeout": 2.0})
                self.assertEqual(len(FakeSession.instances), 3)
                self.assertTrue(all(session.connector is connector and
                                    session.connector_owner is False
                                    for session in FakeSession.instances))
                await namespace["on_shutdown"]()

            asyncio.run(lifecycle())
        self.assertTrue(all(session.closed for session in FakeSession.instances))
        self.assertTrue(FakeConnector.instances[0].closed)

    def test_invalid_timeout_rejected_before_connector_creation(self):
        namespace = proxy_namespace()
        for value in ("", "0", "-1", "nan", "inf", "-inf", "nope"):
            with self.subTest(value=value), patch.dict(os.environ, {ENV_NAME: value}):
                with self.assertRaisesRegex(ValueError, "positive finite"):
                    asyncio.run(namespace["on_startup"]())
                self.assertEqual(FakeConnector.instances, [])

    def test_e3_configs_pin_identical_timeout(self):
        path = PROXY.with_name("run_e3_sustained_load.py")
        source = ast.parse(path.read_text(encoding="utf-8"))
        assignments = [node for node in source.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id in
                               {"PERF", "DISABLED", "CONFIG"}
                               for target in node.targets)]
        namespace = {}
        exec(compile(ast.fix_missing_locations(ast.Module(
            body=assignments, type_ignores=[])), str(path), "exec"), namespace)
        self.assertEqual(namespace["PERF"][ENV_NAME], "2")
        self.assertEqual(namespace["CONFIG"]["A1"][ENV_NAME], "2")
        self.assertEqual(namespace["CONFIG"]["A5"][ENV_NAME], "2")


if __name__ == "__main__":
    unittest.main()
