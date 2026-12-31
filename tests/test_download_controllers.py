from hashlib import sha256
from io import BytesIO

import pytest

from src.utils import download_controllers as downloader


def test_verify_before_saving_and_reuse_offline(tmp_path, monkeypatch):
    data = b"test controller"
    path = tmp_path / "cartpole.onnx"
    monkeypatch.setattr(downloader, "DIRECTORY", tmp_path)
    monkeypatch.setattr(downloader, "MODELS", {path.name: ("test.onnx", sha256(data).hexdigest())})
    responses = iter([b"corrupt", data])
    monkeypatch.setattr(downloader, "urlopen", lambda url, timeout: BytesIO(next(responses)))

    with pytest.raises(ValueError, match="SHA-256"):
        downloader.download_controllers()
    assert not path.exists()
    downloader.download_controllers()
    downloader.download_controllers()  # No network responses left.
    assert path.read_bytes() == data

    path.write_bytes(b"custom")
    with pytest.raises(ValueError, match="Unexpected contents"):
        downloader.download_controllers()
    assert path.read_bytes() == b"custom"


def test_missing_controller_suggests_download_only_for_benchmarks(tmp_path, monkeypatch):
    from src.utils.load import load_controller

    monkeypatch.setattr(downloader, "DIRECTORY", tmp_path)
    with pytest.raises(FileNotFoundError, match="python -m src.utils.download_controllers"):
        load_controller(str(tmp_path / "cartpole.onnx"))
    with pytest.raises(FileNotFoundError) as error:
        load_controller(str(tmp_path / "other" / "cartpole.onnx"))
    assert "download_controllers" not in str(error.value)
