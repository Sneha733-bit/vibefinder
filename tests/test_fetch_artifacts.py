"""Tests for Render Free artifact bootstrap script and render.yaml configuration."""

import io
from pathlib import Path
import sqlite3
import tarfile
import zipfile

import chromadb
from chromadb.config import Settings as ChromaSettings
import pytest
import yaml

from scripts.fetch_artifacts import (
    ArtifactBootstrapError,
    bootstrap_artifacts,
    main,
    safe_extract_tar,
    safe_extract_zip,
    validate_chroma_store,
    validate_sqlite_db,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_render_yaml_free_tier_configuration() -> None:
    """render.yaml uses free plan, no disk, fetch_artifacts build step, and required env vars."""
    data = yaml.safe_load((ROOT_DIR / "render.yaml").read_text(encoding="utf-8"))
    svc = data["services"][0]
    assert svc["type"] == "web"
    assert svc["runtime"] == "python"
    assert svc["plan"] == "free"
    assert "disk" not in svc
    assert "pip install -r requirements.txt" in svc["buildCommand"]
    assert "python scripts/fetch_artifacts.py" in svc["buildCommand"]
    assert svc["startCommand"] == "uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1"
    assert svc["healthCheckPath"] == "/health"

    env_map = {e["key"]: e for e in svc["envVars"]}
    assert env_map["APP_ENV"]["value"] == "production"
    assert env_map["GROQ_API_KEY"]["sync"] is False
    assert env_map["GROQ_MODEL"]["value"] == "openai/gpt-oss-20b"
    assert env_map["ARTIFACTS_URL"]["sync"] is False


def test_safe_extract_tar_blocks_path_traversal_and_symlinks(tmp_path: Path) -> None:
    """Tar extraction rejects '../' traversal and symlink members."""
    traversal_tar = tmp_path / "traversal.tar.gz"
    with tarfile.open(traversal_tar, "w:gz") as tf:
        info = tarfile.TarInfo("../escape.txt")
        payload = b"bad"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(ArtifactBootstrapError, match="Path traversal"):
        safe_extract_tar(traversal_tar, dest)

    symlink_tar = tmp_path / "symlink.tar.gz"
    with tarfile.open(symlink_tar, "w:gz") as tf:
        info = tarfile.TarInfo("data/link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)

    with pytest.raises(ArtifactBootstrapError, match="special file"):
        safe_extract_tar(symlink_tar, dest)


def test_safe_extract_zip_blocks_path_traversal(tmp_path: Path) -> None:
    """Zip extraction rejects '../' traversal."""
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../outside.txt", "bad")

    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(ArtifactBootstrapError, match="Path traversal"):
        safe_extract_zip(bad_zip, dest)


def _create_valid_artifacts_tree(base_dir: Path) -> None:
    db_path = base_dir / "data" / "processed" / "vibefinder.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE restaurants (restaurant_id TEXT PRIMARY KEY, name TEXT)")
    conn.execute("INSERT INTO restaurants VALUES ('r1', 'Cafe Test')")
    conn.commit()
    conn.close()

    chroma_dir = base_dir / "data" / "vector_store" / "chroma_db"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    col = client.get_or_create_collection(name="vibefinder_restaurants")
    col.add(ids=["c1"], embeddings=[[0.1, 0.2, 0.3]], documents=["Cozy cafe"])


def test_bootstrap_artifacts_downloads_extracts_and_validates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """bootstrap_artifacts extracts a valid archive and validates SQLite + ChromaDB."""
    src_tree = tmp_path / "src_tree"
    _create_valid_artifacts_tree(src_tree)

    archive_path = tmp_path / "bundle.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tf:
        tf.add(src_tree / "data", arcname="data")

    target_root = tmp_path / "target"
    target_root.mkdir()

    def _fake_download(url: str, dest_path: Path, timeout: int = 300) -> Path:
        dest_path.write_bytes(archive_path.read_bytes())
        return dest_path

    monkeypatch.setattr("scripts.fetch_artifacts.download_archive", _fake_download)

    rest_count, vec_count = bootstrap_artifacts(
        target_root=target_root,
        artifacts_url="https://example.com/bundle.tar.gz",
        warm_cache=False,
    )
    assert rest_count == 1
    assert vec_count == 1


def test_bootstrap_fails_clearly_without_artifacts_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing artifacts without ARTIFACTS_URL raises ArtifactBootstrapError."""
    monkeypatch.delenv("ARTIFACTS_URL", raising=False)
    with pytest.raises(ArtifactBootstrapError, match="ARTIFACTS_URL is not set"):
        bootstrap_artifacts(target_root=tmp_path, artifacts_url="", warm_cache=False)


def test_validate_rejects_missing_or_empty_stores(tmp_path: Path) -> None:
    """validate_sqlite_db and validate_chroma_store fail clearly on missing/empty data."""
    with pytest.raises(ArtifactBootstrapError, match="missing or empty"):
        validate_sqlite_db(tmp_path / "missing.db")

    with pytest.raises(ArtifactBootstrapError, match="missing"):
        validate_chroma_store(tmp_path / "missing_chroma")


def test_cli_returns_nonzero_on_bootstrap_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI main() returns 1 when bootstrap_artifacts raises ArtifactBootstrapError."""
    def _fail(**kwargs):
        raise ArtifactBootstrapError("simulated failure")

    monkeypatch.setattr("scripts.fetch_artifacts.bootstrap_artifacts", _fail)
    assert main(["--skip-warm-cache"]) == 1
