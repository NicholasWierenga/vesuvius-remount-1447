"""Offline tests with synthetic bytes only. No real provider or dataset required."""
import hashlib
import io

import pytest

import get_prior as prior


@pytest.fixture
def example(monkeypatch):
    data = b'{"test":true}\r\n'
    monkeypatch.setattr(prior, "SIZE", len(data))
    monkeypatch.setattr(prior, "SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(prior, "urlopen", lambda *a, **kw: pytest.fail("Unexpected HTTP access"))
    return data


def test_offline_copy_and_no_overwrite(tmp_path, example):
    original = tmp_path/"original"
    original.write_bytes(example)
    out = tmp_path/"private"/"copy.json"
    prior.save_prior(out, source=original)
    assert out.read_bytes() == original.read_bytes() == example
    with pytest.raises(FileExistsError):
        prior.save_prior(out)
    with pytest.raises(FileNotFoundError):
        prior.save_prior(tmp_path/"new", source=tmp_path/"missing")
    assert not (tmp_path/"new").exists()


def test_mock_http_exact_url(tmp_path, example, monkeypatch):
    calls = []
    def serve(url, *, timeout):
        assert timeout > 0
        calls.append(url)
        return io.BytesIO(example)
    monkeypatch.setattr(prior, "urlopen", serve)
    out = tmp_path/"copy.json"
    prior.save_prior(out)
    assert calls == ["https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
                     "PHerc0841/transforms/20260319124803-to-20250821151531-r2/fit/transform.json"]
    assert out.read_bytes() == example


@pytest.mark.parametrize("damage", ["short", "extra", "same_size"])
def test_corruption_refused(tmp_path, damage, example, monkeypatch):
    bad = {"short": example[:-1], "extra": example+b"x", "same_size": b"x"+example[1:]}[damage]
    monkeypatch.setattr(prior, "urlopen", lambda *a, **kw: io.BytesIO(bad))
    with pytest.raises(ValueError, match="Unexpected"):
        prior.save_prior(tmp_path/"bad")
    original = tmp_path/"source"
    original.write_bytes(bad)
    with pytest.raises(ValueError, match="Unexpected"):
        prior.save_prior(tmp_path/"bad", source=original)
    assert list(tmp_path.iterdir()) == [original]


def test_release_pin():
    assert prior.SHA256 == "61f199e32bb71b71d916aeb11e4281e347e9ea2a96e29bf8d89dd97ed0f1a323"
    assert prior.SIZE == 164709


def test_interrupted_transfer(tmp_path, monkeypatch):
    def interrupted(*args, **kwargs):
        raise TimeoutError("synthetic timeout")
    monkeypatch.setattr(prior, "urlopen", interrupted)
    with pytest.raises(TimeoutError):
        prior.save_prior(tmp_path / "copy.json")
    assert not list(tmp_path.iterdir())
