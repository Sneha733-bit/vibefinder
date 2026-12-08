"""Fetch and validate pre-built SQLite + ChromaDB artifacts for Render Free builds.

Usage:
    python scripts/fetch_artifacts.py
    python scripts/fetch_artifacts.py --skip-warm-cache
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import get_settings
from app.services.embedding_service import DEFAULT_EMBEDDING_MODEL, EmbeddingService
from app.services.vector_store import DEFAULT_COLLECTION_NAME, get_chroma_collection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("fetch_artifacts")

SQLITE_REL_PATH = Path("data/processed/vibefinder.db")
FASTEMBED_CACHE_REL_PATH = Path("data/raw/fastembed_cache")
DOWNLOAD_CHUNK_BYTES = 1024 * 1024


class ArtifactBootstrapError(RuntimeError):
    """Raised when artifact download, extraction, or validation fails."""


def is_safe_archive_member(member_name: str, target_root: Path) -> Path:
    """Validate an archive entry path and return its resolved destination inside target_root."""
    if not member_name or "\x00" in member_name:
        raise ArtifactBootstrapError(f"Invalid archive member name: {member_name!r}")

    normalized = member_name.replace("\\", "/")
    posix_path = PurePosixPath(normalized)

    if posix_path.is_absolute() or normalized.startswith("/"):
        raise ArtifactBootstrapError(f"Unsafe absolute path in archive: {member_name!r}")
    if len(posix_path.parts) > 0 and ":" in posix_path.parts[0]:
        raise ArtifactBootstrapError(f"Unsafe drive path in archive: {member_name!r}")
    if ".." in posix_path.parts:
        raise ArtifactBootstrapError(f"Path traversal ('..') detected in archive: {member_name!r}")

    rel_parts = [p for p in posix_path.parts if p not in ("", ".")]
    if not rel_parts:
        return target_root.resolve()

    resolved_root = target_root.resolve()
    dest = (resolved_root / Path(*rel_parts)).resolve()
    if not dest.is_relative_to(resolved_root):
        raise ArtifactBootstrapError(f"Archive member escapes target directory: {member_name!r}")
    return dest


def safe_extract_tar(archive_path: Path, target_root: Path) -> int:
    """Safely extract a .tar/.tar.gz/.tgz archive, rejecting symlinks and path traversal."""
    extracted_files = 0
    resolved_root = target_root.resolve()
    with tarfile.open(archive_path, "r:*") as tf:
        members = tf.getmembers()
        for member in members:
            if member.issym() or member.islnk() or member.ischr() or member.isblk() or member.isfifo():
                raise ArtifactBootstrapError(
                    f"Unsupported/unsafe special file in tar archive: {member.name!r}"
                )
            dest = is_safe_archive_member(member.name, resolved_root)
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isreg():
                raise ArtifactBootstrapError(f"Unsupported tar entry type: {member.name!r}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                raise ArtifactBootstrapError(f"Could not read tar member: {member.name!r}")
            with src, dest.open("wb") as out:
                shutil.copyfileobj(src, out, length=DOWNLOAD_CHUNK_BYTES)
            extracted_files += 1
    return extracted_files


def safe_extract_zip(archive_path: Path, target_root: Path) -> int:
    """Safely extract a .zip archive, rejecting symlinks and path traversal."""
    extracted_files = 0
    resolved_root = target_root.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise ArtifactBootstrapError(f"Unsafe symlink in zip archive: {info.filename!r}")
            dest = is_safe_archive_member(info.filename, resolved_root)
            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out, length=DOWNLOAD_CHUNK_BYTES)
            extracted_files += 1
    return extracted_files


def safe_extract_archive(archive_path: Path, target_root: Path) -> int:
    """Detect archive format (.zip or .tar.gz/.tgz/.tar) and extract safely."""
    if zipfile.is_zipfile(archive_path):
        return safe_extract_zip(archive_path, target_root)
    if tarfile.is_tarfile(archive_path):
        return safe_extract_tar(archive_path, target_root)
    raise ArtifactBootstrapError(
        f"Unsupported or corrupted archive format: {archive_path.name}. Expected .tar.gz, .tgz, or .zip."
    )


def download_archive(url: str, dest_path: Path, timeout: int = 300) -> Path:
    """Stream an archive from an HTTP/HTTPS URL to disk without buffering it all in memory."""
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ArtifactBootstrapError(
            "ARTIFACTS_URL must be a valid http:// or https:// URL."
        )

    req = urllib.request.Request(
        url.strip(),
        headers={"User-Agent": "VibeFinder-ArtifactFetcher/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, dest_path.open("wb") as out:
            shutil.copyfileobj(resp, out, length=DOWNLOAD_CHUNK_BYTES)
    except urllib.error.HTTPError as exc:
        raise ArtifactBootstrapError(
            f"Failed to download artifacts (HTTP {exc.code}): {exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise ArtifactBootstrapError(
            f"Failed to download artifacts from ARTIFACTS_URL: {exc.reason}"
        ) from exc

    if not dest_path.exists() or dest_path.stat().st_size == 0:
        raise ArtifactBootstrapError("Downloaded artifacts archive is empty.")
    return dest_path


def validate_sqlite_db(db_path: Path) -> int:
    """Verify the SQLite database exists, is readable, and contains populated restaurants rows."""
    if not db_path.is_file() or db_path.stat().st_size == 0:
        raise ArtifactBootstrapError(
            f"Required SQLite database is missing or empty at '{db_path}'."
        )

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as exc:
        raise ArtifactBootstrapError(f"Cannot open SQLite database '{db_path}': {exc}") from exc

    try:
        table_row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='restaurants'"
        ).fetchone()
        if not table_row:
            raise ArtifactBootstrapError(
                f"SQLite database '{db_path}' is missing required 'restaurants' table."
            )
        count_row = conn.execute("SELECT COUNT(*) FROM restaurants").fetchone()
        count = int(count_row[0]) if count_row else 0
        if count <= 0:
            raise ArtifactBootstrapError(
                f"SQLite database '{db_path}' has 0 rows in 'restaurants'."
            )
        return count
    except sqlite3.Error as exc:
        raise ArtifactBootstrapError(f"SQLite validation failed for '{db_path}': {exc}") from exc
    finally:
        conn.close()


def validate_chroma_store(chroma_dir: Path, collection_name: str = DEFAULT_COLLECTION_NAME) -> int:
    """Verify the ChromaDB directory and collection exist and contain indexed vectors."""
    if not chroma_dir.is_dir():
        raise ArtifactBootstrapError(
            f"Required ChromaDB directory is missing at '{chroma_dir}'."
        )
    if not (chroma_dir / "chroma.sqlite3").is_file():
        raise ArtifactBootstrapError(
            f"ChromaDB directory '{chroma_dir}' is missing 'chroma.sqlite3'."
        )

    try:
        collection = get_chroma_collection(
            chroma_dir=chroma_dir,
            collection_name=collection_name,
            create_if_missing=False,
        )
        count = int(collection.count())
    except Exception as exc:
        raise ArtifactBootstrapError(
            f"ChromaDB collection '{collection_name}' validation failed in '{chroma_dir}': {exc}"
        ) from exc

    if count <= 0:
        raise ArtifactBootstrapError(
            f"ChromaDB collection '{collection_name}' in '{chroma_dir}' is empty (0 vectors)."
        )
    return count


def warm_fastembed_cache(
    cache_dir: Path,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> None:
    """Pre-download the FastEmbed ONNX model into cache_dir during build (not per startup)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Ensuring FastEmbed model '%s' is cached in '%s'...", model_name, cache_dir)
    service = EmbeddingService(
        model_name=model_name,
        cache_dir=str(cache_dir),
    )
    service._get_model()


def bootstrap_artifacts(
    target_root: Path = ROOT_DIR,
    artifacts_url: str | None = None,
    chroma_rel_dir: Path | None = None,
    collection_name: str | None = None,
    warm_cache: bool = True,
    force: bool = False,
) -> tuple[int, int]:
    """Ensure SQLite DB, ChromaDB vector store, and FastEmbed cache are ready."""
    settings = get_settings()
    resolved_chroma_rel = chroma_rel_dir or Path(settings.CHROMA_DB_DIR)
    resolved_collection = collection_name or settings.CHROMA_COLLECTION_NAME

    db_path = (target_root / SQLITE_REL_PATH) if not SQLITE_REL_PATH.is_absolute() else SQLITE_REL_PATH
    chroma_dir = (
        resolved_chroma_rel
        if resolved_chroma_rel.is_absolute()
        else (target_root / resolved_chroma_rel)
    )
    fastembed_dir = target_root / FASTEMBED_CACHE_REL_PATH

    needs_fetch = force or not db_path.is_file() or not (chroma_dir / "chroma.sqlite3").is_file()
    if needs_fetch:
        resolved_url = (artifacts_url if artifacts_url is not None else os.environ.get("ARTIFACTS_URL", "")).strip()
        if not resolved_url:
            raise ArtifactBootstrapError(
                "Pre-built artifacts are missing and ARTIFACTS_URL is not set. "
                "Upload an archive containing 'data/processed/vibefinder.db' and "
                "'data/vector_store/chroma_db/' to a free host (e.g., GitHub Releases or "
                "Hugging Face Hub) and set ARTIFACTS_URL in Render."
            )

        with tempfile.TemporaryDirectory(prefix="vibefinder_artifacts_") as tmp_dir:
            suffix = ".zip" if ".zip" in resolved_url.lower() else ".tar.gz"
            archive_file = Path(tmp_dir) / f"vibefinder_artifacts{suffix}"
            logger.info("Downloading pre-built artifacts from ARTIFACTS_URL...")
            download_archive(resolved_url, archive_file)
            logger.info("Safely extracting artifacts into '%s'...", target_root)
            extracted = safe_extract_archive(archive_file, target_root)
            logger.info("Extracted %d files.", extracted)

    restaurant_count = validate_sqlite_db(db_path)
    vector_count = validate_chroma_store(chroma_dir, resolved_collection)
    logger.info(
        "Validated SQLite (%d restaurants) and ChromaDB '%s' (%d vectors).",
        restaurant_count,
        resolved_collection,
        vector_count,
    )

    if warm_cache:
        warm_fastembed_cache(fastembed_dir)

    return restaurant_count, vector_count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and validate VibeFinder SQLite + ChromaDB artifacts."
    )
    parser.add_argument(
        "--skip-warm-cache",
        action="store_true",
        help="Skip pre-warming FastEmbed ONNX model cache.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-downloading and extracting artifacts even if present.",
    )
    args = parser.parse_args(argv)

    try:
        bootstrap_artifacts(warm_cache=not args.skip_warm_cache, force=args.force)
    except ArtifactBootstrapError as exc:
        logger.error("Artifact bootstrap failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
