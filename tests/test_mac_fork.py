from pathlib import Path
import io
import pytest
from skydive_agent.config import load_config
from skydive_agent.audio import asr
from skydive_agent.llm.realtime_bridge import resolve_realtime_provider

def test_defaults_and_agent_isolation(monkeypatch, tmp_path):
    import os
    for key in list(os.environ):
        if key.startswith(("SKYDIVE_", "OPENAI_")):
            monkeypatch.delenv(key)
    (tmp_path / "config.toml").write_bytes((Path(__file__).parents[1] / "config.toml").read_bytes())
    cfg = load_config(tmp_path / "config.toml")
    assert cfg.server.host == "127.0.0.1"
    assert cfg.asr.mode == "parakeet" and not cfg.tts.enabled
    assert cfg.llm.dialect == "codex"
    cfg.llm.model = "gpt-realtime"
    assert not resolve_realtime_provider(cfg.llm)
    assert cfg.context.frame_retention_max_files == 4000

def test_bad_download_never_activated(monkeypatch, tmp_path):
    spec = asr.LOCAL_ASR_PROFILES["sensevoice-small"]
    monkeypatch.setattr(asr.time, "sleep", lambda _: None)
    class Reply(io.BytesIO):
        headers = {}
    monkeypatch.setattr(asr.urllib.request, "urlopen", lambda *a, **k: Reply(b"corrupt"))
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        asr.ensure_local_asr_profile_model(spec["id"], model_dir=tmp_path)
    assert not list(tmp_path.iterdir())
