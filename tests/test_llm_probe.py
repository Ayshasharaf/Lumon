"""Tests for LLM probe helpers."""
import json
from unittest.mock import MagicMock, patch

from lumon.pipeline.llm_probe import list_models, probe_llm_connection


def test_list_models_parses_openai_shape():
    payload = json.dumps({"data": [{"id": "model-a"}, {"id": "model-b"}]}).encode()

    def fake_open(req, timeout=15):
        resp = MagicMock()
        resp.read.return_value = payload
        resp.__enter__ = lambda s: s
        resp.__exit__ = MagicMock(return_value=False)
        return resp

    with patch("lumon.pipeline.llm_probe.urllib.request.urlopen", fake_open):
        ids = list_models("http://127.0.0.1:1234/v1", "key")
    assert ids == ["model-a", "model-b"]


def test_llm_connection_ok():
    payload = json.dumps({
        "choices": [{"message": {"content": "ok"}}],
    }).encode()

    def fake_open(req, timeout=15):
        resp = MagicMock()
        resp.read.return_value = payload
        resp.__enter__ = lambda s: s
        resp.__exit__ = MagicMock(return_value=False)
        return resp

    with patch("lumon.pipeline.llm_probe.urllib.request.urlopen", fake_open):
        result = probe_llm_connection("http://127.0.0.1:1234/v1", "test-model", "key")
    assert result["ok"] is True
    assert result["sample"] == "ok"
