import pytest
from pydantic import ValidationError

from curate.config import load_config


def test_loads_default_config():
    cfg = load_config("config.yaml")
    assert cfg.decide.cer_accept == 0.10
    assert cfg.limits["groq"].rpd == 100


def test_unknown_key_rejected(tmp_path):
    text = open("config.yaml").read().replace("seed: 42", "seed: 42\ntypo_key: 1")
    p = tmp_path / "c.yaml"
    p.write_text(text)
    with pytest.raises(ValidationError):
        load_config(p)
