"""Dataset downloader that reads per-dataset ``metadata.json`` files.

Metadata schema (``metadata.json`` at the root of each dataset folder)::

    {
      "name": "btc_alpha",
      "description": "Who-trusts-whom network of Bitcoin Alpha users.",
      "source": "https://snap.stanford.edu/data/soc-sign-bitcoin-alpha.html",
      "license": "CC BY-SA 4.0",
      "compatible_methods": ["taddy", "gady"],
      "format": "CSV: source,target,rating,timestamp",
      "files": [
        {
          "name": "soc-sign-bitcoinalpha.csv",
          "url": "https://snap.stanford.edu/data/soc-sign-bitcoinalpha.csv.gz",
          "extract": "gunzip",
          "sha256": null
        }
      ]
    }

``sha256`` always pins the resident file, ``name`` as it sits in the dataset
directory -- for an extracted entry, the extracted file, not the archive. That
is what ``corrupt_files`` (``graflag-data verify``) checks later, so a pinned
value passes both. ``archive_checksum`` optionally pins the download itself,
as ``"md5:<hex>"`` or ``"sha256:<hex>"`` (the form Zenodo publishes), and is
checked before anything is extracted.

A file entry is considered present when ``dataset_dir / file.name`` exists.
If ``extract`` is set, the archive is downloaded to a temp file, then
unpacked into the dataset directory. Supported ``extract`` values:
``gunzip`` (single-file .gz), ``zip``, ``tar``, ``tar.gz`` / ``tgz``,
``tar.bz2``.

Derived datasets (preprocessed from another source) set
``"derived": true`` and typically list no files; running ``fetch`` on such
a dataset is a no-op and emits a warning pointing at the upstream source.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Union


METADATA_FILENAME = "metadata.json"


class DatasetNotReadyError(RuntimeError):
    """Raised when a dataset's files are missing and cannot be fetched."""


@dataclass
class DatasetFile:
    name: str
    url: Optional[str] = None
    extract: Optional[str] = None
    sha256: Optional[str] = None
    # "md5:<hex>" or "sha256:<hex>" of the downloaded file (the archive, for
    # an extracted entry), checked before extraction.
    archive_checksum: Optional[str] = None
    # When set, the file is produced by extracting a multi-file archive.
    # ``members`` names inside the archive to copy out (defaults: all).
    members: Optional[List[str]] = None


@dataclass
class BuildStep:
    """A post-fetch build command that produces files in the dataset dir.

    Used by derived datasets to run a conversion script (e.g.
    ``convert_to_strgnn.py``) once the base dataset has been fetched.
    """

    command: Union[str, List[str]]
    produces: List[str] = field(default_factory=list)
    cwd: Optional[str] = None  # relative to the dataset directory


@dataclass
class DatasetMetadata:
    name: str
    description: str = ""
    source: Optional[str] = None
    source_repo: Optional[str] = None
    license: Optional[str] = None
    compatible_methods: List[str] = field(default_factory=list)
    format: Optional[str] = None
    derived: bool = False
    derived_from: Optional[str] = None
    files: List[DatasetFile] = field(default_factory=list)
    build: Optional[BuildStep] = None
    notes: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict) -> "DatasetMetadata":
        files = [DatasetFile(**f) for f in data.get("files", [])]
        build_raw = data.get("build")
        build = BuildStep(**build_raw) if build_raw else None
        return cls(
            name=data["name"],
            description=data.get("description", ""),
            source=data.get("source"),
            source_repo=data.get("source_repo"),
            license=data.get("license"),
            compatible_methods=list(data.get("compatible_methods", [])),
            format=data.get("format"),
            derived=bool(data.get("derived", False)),
            derived_from=data.get("derived_from"),
            files=files,
            build=build,
            notes=data.get("notes"),
        )


def load_metadata(dataset_dir: os.PathLike) -> DatasetMetadata:
    path = Path(dataset_dir) / METADATA_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"no {METADATA_FILENAME} in {dataset_dir}")
    with path.open("r", encoding="utf-8") as fh:
        return DatasetMetadata.from_dict(json.load(fh))


def missing_files(dataset_dir: os.PathLike, meta: Optional[DatasetMetadata] = None) -> List[DatasetFile]:
    meta = meta or load_metadata(dataset_dir)
    base = Path(dataset_dir)
    return [f for f in meta.files if not (base / f.name).exists()]


def corrupt_files(dataset_dir: os.PathLike,
                  meta: Optional[DatasetMetadata] = None) -> List[DatasetFile]:
    """Resident files whose contents no longer match their declared ``sha256``.

    ``missing_files`` asks only whether a file exists, and ``_verify_sha256``
    runs only against a fresh download -- so a file that was corrupted after it
    landed, or replaced with a different graph of the same name, passed every
    check the library made. That is the opposite of what pinning a checksum is
    for: the pin exists to detect substitution, and substitution is exactly the
    case that happens after the download.

    Not called from :func:`fetch`, deliberately. Hashing every resident file on
    every run would re-read gigabytes before each experiment; this is what
    ``graflag-data verify`` calls, so the cost is paid when it is asked for.

    Files with no declared ``sha256`` are skipped -- unverifiable, not corrupt.
    """
    meta = meta or load_metadata(dataset_dir)
    base = Path(dataset_dir)
    bad = []
    for f in meta.files:
        path = base / f.name
        if not f.sha256 or not path.exists():
            continue
        try:
            _verify_sha256(path, f.sha256)
        except DatasetNotReadyError:
            bad.append(f)
    return bad


def is_ready(dataset_dir: os.PathLike) -> bool:
    try:
        meta = load_metadata(dataset_dir)
    except FileNotFoundError:
        return False
    base = Path(dataset_dir)
    if missing_files(dataset_dir, meta):
        return False
    if meta.build and meta.build.produces:
        return all((base / p).exists() for p in meta.build.produces)
    if not meta.files and meta.derived and not meta.build:
        # Derived dataset with neither download nor build step - treated as
        # pre-populated (upstream supplies the files manually).
        return True
    return True


def fetch(
    dataset_dir: os.PathLike,
    force: bool = False,
    verbose: bool = True,
    _seen: Optional[set] = None,
) -> List[str]:
    """Download any missing files listed in ``metadata.json`` and, if the
    dataset declares a ``build`` step, run it once its inputs are available.

    Returns the list of items that were (re)produced — a mix of file names
    downloaded and build-step ``produces`` entries generated.
    Raises ``DatasetNotReadyError`` if a required file has no download URL,
    a build command fails, or a build step doesn't produce its declared files.

    ``_seen`` is internal: ``derived_from`` is followed recursively, and two
    datasets naming each other used to recurse until RecursionError.
    """
    meta = load_metadata(dataset_dir)
    base = Path(dataset_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)

    _seen = set() if _seen is None else _seen
    if base in _seen:
        raise DatasetNotReadyError(
            f"circular derived_from chain involving {base.name!r}"
        )
    _seen.add(base)
    produced: List[str] = []

    # 1. Ensure the upstream dataset is ready (for derived datasets with a
    #    build step, the build command usually reads from ../<derived_from>/).
    #    Not when that build's outputs are already here: the build will not
    #    run, so its input would be fetched for nothing. The snapshot track's
    #    files are built where scikit-learn is and copied to the share, and a
    #    run on snap_digg_* downloaded digg's raw file on the manager.
    built = bool(meta.build and meta.build.produces) and all(
        (base / p).exists() for p in meta.build.produces
    )
    if meta.derived_from and (force or not built):
        upstream = base.parent / meta.derived_from
        if upstream.is_dir() and (upstream / METADATA_FILENAME).is_file():
            if force or not is_ready(upstream):
                produced.extend(
                    f"{meta.derived_from}/{n}"
                    for n in fetch(upstream, force=force, verbose=verbose,
                                   _seen=_seen)
                )

    # 2. Download declared files (direct-download datasets).
    for f in meta.files:
        target = base / f.name
        if target.exists() and not force:
            if verbose:
                print(f"[OK] {meta.name}: {f.name} already present")
            continue
        if not f.url:
            raise DatasetNotReadyError(
                f"{meta.name}: file {f.name!r} is missing and has no download URL "
                f"(source: {meta.source or meta.source_repo or 'unknown'})"
            )
        _download_file(f, base, verbose=verbose)
        produced.append(f.name)

    # 3. Run the build step if present and outputs are missing.
    if meta.build:
        outputs_present = bool(meta.build.produces) and all(
            (base / p).exists() for p in meta.build.produces
        )
        if force or not outputs_present:
            _run_build(meta, base, verbose=verbose)
            produced.extend(meta.build.produces)
    elif meta.derived and not meta.files:
        if verbose:
            upstream = meta.derived_from or meta.source_repo or meta.source or "upstream source"
            print(
                f"[INFO] {meta.name}: dataset is derived/preprocessed "
                f"(from {upstream}); nothing to download.",
                file=sys.stderr,
            )

    return produced


def _run_build(meta: "DatasetMetadata", base: Path, verbose: bool) -> None:
    build = meta.build
    cwd = base if not build.cwd else (base / build.cwd).resolve()
    cmd = build.command
    if isinstance(cmd, str):
        shell = True
        display = cmd
    else:
        shell = False
        display = " ".join(shlex.quote(c) for c in cmd)
    if verbose:
        print(f"[INFO] {meta.name}: running build -> {display}  (cwd={cwd})")
    result = subprocess.run(cmd, shell=shell, cwd=str(cwd), capture_output=True, text=True)
    if result.returncode != 0:
        raise DatasetNotReadyError(
            f"{meta.name}: build command failed (exit {result.returncode})\n"
            f"  command: {display}\n"
            f"  stderr : {result.stderr.strip()[:2000]}"
        )
    missing = [p for p in build.produces if not (base / p).exists()]
    if missing:
        raise DatasetNotReadyError(
            f"{meta.name}: build ran but did not produce expected files: {missing}"
        )


def fetch_all(
    datasets_root: os.PathLike,
    names: Optional[Iterable[str]] = None,
    force: bool = False,
    verbose: bool = True,
) -> dict:
    """Fetch multiple datasets. Returns a ``{name: [files]}`` report."""
    root = Path(datasets_root)
    targets: List[Path] = []
    if names:
        for n in names:
            p = root / n
            if not p.is_dir():
                raise FileNotFoundError(f"dataset folder not found: {p}")
            targets.append(p)
    else:
        for p in sorted(root.iterdir()):
            if p.is_dir() and (p / METADATA_FILENAME).is_file():
                targets.append(p)

    report: dict = {}
    for p in targets:
        try:
            report[p.name] = fetch(p, force=force, verbose=verbose)
        except DatasetNotReadyError as e:
            if verbose:
                print(f"[WARN] {e}", file=sys.stderr)
            report[p.name] = {"error": str(e)}
    return report


_GDRIVE_FOLDER_CACHE: dict = {}


def _is_gdrive_url(url: str) -> bool:
    return "drive.google.com" in url or url.startswith("gdrive://")


def _download_file(f: DatasetFile, base: Path, verbose: bool) -> None:
    if _is_gdrive_url(f.url):
        _download_gdrive(f, base, verbose=verbose)
        return

    if verbose:
        print(f"[INFO] downloading {f.name} <- {f.url}")

    with tempfile.NamedTemporaryFile(delete=False, dir=base, prefix=".dl-") as tmp:
        tmp_path = Path(tmp.name)
    try:
        _urlretrieve(f.url, tmp_path)
        _place(tmp_path, base, f)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _urlretrieve(url: str, dest: Path) -> None:
    """Download `url` to `dest`, verifying the transfer completed.

    Readiness elsewhere is existence-only, so a short read used to be moved
    into place and then treated as a valid dataset forever. No dataset in this
    file declares a checksum, so this length check is the only integrity
    signal for those.
    """
    req = urllib.request.Request(url, headers={"User-Agent": "graflag-data/1.0"})
    with urllib.request.urlopen(req) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)
        expected = resp.headers.get("Content-Length")

    if expected is not None:
        try:
            expected_bytes = int(expected)
        except (TypeError, ValueError):
            return
        actual = dest.stat().st_size
        if actual != expected_bytes:
            raise RuntimeError(
                f"Incomplete download from {url}: got {actual} bytes, "
                f"expected {expected_bytes}"
            )


def _place(tmp_path: Path, base: Path, f: DatasetFile) -> None:
    """Put a finished download in place, checking what the entry pins.

    ``archive_checksum`` is the download itself and is checked first. ``sha256``
    is the resident file ``f.name``, which is what :func:`corrupt_files` checks
    later. For an extracted entry it used to be checked against the archive
    here and against the extracted file there, so no value could pass both and
    an extracted file could not be pinned at all.
    """
    if f.archive_checksum:
        _verify_checksum(tmp_path, f.archive_checksum)
    if not f.extract:
        if f.sha256:
            _verify_sha256(tmp_path, f.sha256)
        shutil.move(str(tmp_path), str(base / f.name))
        return
    _extract(tmp_path, base, f)
    if f.sha256:
        _verify_resident(base / f.name, f.sha256)


def _verify_resident(path: Path, expected: str) -> None:
    """Check a file now in the dataset dir; on a mismatch remove it, so the
    dataset is not left looking ready with the wrong contents."""
    try:
        _verify_sha256(path, expected)
    except DatasetNotReadyError:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def _verify_checksum(path: Path, spec: str) -> None:
    algo, sep, expected = spec.partition(":")
    algo = algo.strip().lower()
    if not sep or algo not in ("md5", "sha256") or not expected.strip():
        raise DatasetNotReadyError(
            f"archive_checksum {spec!r} for {path.name}: expected 'md5:<hex>' or 'sha256:<hex>'"
        )
    h = hashlib.new(algo)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    got = h.hexdigest()
    if got.lower() != expected.strip().lower():
        raise DatasetNotReadyError(
            f"archive checksum mismatch for {path.name}: expected {algo}:{expected.strip()}, got {algo}:{got}"
        )


def _verify_sha256(path: Path, expected: str) -> None:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    got = h.hexdigest()
    if got.lower() != expected.lower():
        raise DatasetNotReadyError(
            f"checksum mismatch for {path.name}: expected {expected}, got {got}"
        )


def _extract(archive: Path, base: Path, f: DatasetFile) -> None:
    kind = f.extract.lower()
    target = base / f.name

    if kind == "gunzip":
        with gzip.open(archive, "rb") as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        return

    if kind == "zip":
        with zipfile.ZipFile(archive) as zf:
            def _open_zip(m: str):
                try:
                    return zf.open(m)
                except NotImplementedError as e:
                    # zipfile reads stored, deflate, bzip2 and lzma members only.
                    # Zenodo's reddit.zip (7213796) is Deflate64, which Windows'
                    # zip writes for large files; the system tools read it.
                    return _external_unzip(archive, m, e)
            _extract_archive_member(zf.namelist(), f, target, _open_zip)
        return

    if kind in ("tar", "tar.gz", "tgz", "tar.bz2"):
        mode = {"tar": "r", "tar.gz": "r:gz", "tgz": "r:gz", "tar.bz2": "r:bz2"}[kind]
        with tarfile.open(archive, mode) as tf:
            names = tf.getnames()
            def _open(m: str):
                fobj = tf.extractfile(m)
                if fobj is None:
                    raise DatasetNotReadyError(f"archive member {m!r} is not a file")
                return fobj
            _extract_archive_member(names, f, target, _open)
        return

    raise DatasetNotReadyError(f"unknown extract kind: {f.extract!r}")


def _download_gdrive(f: DatasetFile, base: Path, verbose: bool) -> None:
    """Fetch a file from Google Drive.

    Supports two URL shapes:
      1. Folder: ``https://drive.google.com/drive/folders/<ID>``
         Downloads the whole folder once (cached), then copies
         ``f.members[0]`` (or ``f.name``) into ``base / f.name``.
      2. File:   ``https://drive.google.com/file/d/<ID>/view`` or
                 any URL pytesting ``?id=<ID>``
         Downloads that single file, then extracts if ``f.extract`` set.
    """
    try:
        import gdown  # type: ignore
    except ImportError as e:
        raise DatasetNotReadyError(
            "gdown is required for Google Drive URLs. "
            "Install with: pip install gdown"
        ) from e

    url = f.url
    target = base / f.name
    if "/folders/" in url or url.startswith("gdrive://folder/"):
        cache_dir = _GDRIVE_FOLDER_CACHE.get(url)
        if not cache_dir or not Path(cache_dir).is_dir():
            cache_dir = tempfile.mkdtemp(prefix="gdrive-folder-")
            if verbose:
                print(f"[INFO] gdown: downloading folder {url} -> {cache_dir}")
            gdown.download_folder(
                url=url if not url.startswith("gdrive://") else
                    f"https://drive.google.com/drive/folders/{url.split('/')[-1]}",
                output=cache_dir,
                quiet=not verbose,
                use_cookies=False,
            )
            _GDRIVE_FOLDER_CACHE[url] = cache_dir
        member = (f.members[0] if f.members else f.name)
        src = _find_in_tree(Path(cache_dir), member)
        if src is None:
            raise DatasetNotReadyError(
                f"gdrive folder {url} did not contain member {member!r}"
            )
        shutil.copy(src, target)
        if f.sha256:
            _verify_resident(target, f.sha256)
        return

    # Single-file URL
    if verbose:
        print(f"[INFO] gdown: downloading file {url}")
    with tempfile.NamedTemporaryFile(delete=False, dir=base, prefix=".dl-") as tmp:
        tmp_path = Path(tmp.name)
    try:
        gdown.download(url=url, output=str(tmp_path), quiet=not verbose, fuzzy=True)
        # gdown returns None on failure (quota, permission change, the HTML
        # virus-scan interstitial) rather than raising, and NamedTemporaryFile
        # has already created tmp_path -- so the empty file was moved onto the
        # target and the dataset was "ready" at 0 bytes forever. Checking the
        # artifact rather than the return value catches that however gdown
        # chooses to report it.
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(
                f"Google Drive download failed for {f.name} ({url}). "
                f"The file may be quota-limited or no longer shared."
            )
        _place(tmp_path, base, f)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _find_in_tree(root: Path, name: str) -> Optional[Path]:
    """Find a file whose path (relative to root) or basename equals ``name``."""
    direct = root / name
    if direct.is_file():
        return direct
    for p in root.rglob(Path(name).name):
        if p.is_file():
            return p
    return None


# Tried in order when zipfile cannot decompress a member: each streams that one
# member to stdout.
_UNZIP_TOOLS = (
    ("unzip", lambda a, m: ["unzip", "-p", str(a), m]),
    ("7z", lambda a, m: ["7z", "x", "-so", str(a), m]),
    ("bsdtar", lambda a, m: ["bsdtar", "-xOf", str(a), m]),
)


class _ToolStream:
    """A member streamed by an external tool; closing it checks the tool's exit."""

    def __init__(self, cmd):
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def read(self, n=-1):
        return self.proc.stdout.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.proc.stdout.close()
        err = self.proc.stderr.read().decode(errors="replace").strip()
        self.proc.stderr.close()
        code = self.proc.wait()
        if code != 0 and exc[0] is None:
            raise DatasetNotReadyError(
                f"{self.cmd[0]} exited {code} extracting {self.cmd[-1]!r}: {err[-300:]}")
        return False


def _external_unzip(archive: Path, member: str, cause: Exception):
    for tool, build in _UNZIP_TOOLS:
        if shutil.which(tool):
            return _ToolStream(build(archive, member))
    raise DatasetNotReadyError(
        f"archive member {member!r} uses a compression method Python's zipfile cannot "
        f"read ({cause}); install unzip, 7z or bsdtar, which GraFlag uses instead"
    ) from cause


def _extract_archive_member(names, f, target, open_fn) -> None:
    """Copy the declared archive member(s) out into ``target``'s directory.

    ``open_fn(member)`` returns a readable binary stream, which is copied with
    ``shutil.copyfileobj``. It used to return ``bytes``, so the whole member was
    materialised in memory first -- ``streamspot_all`` is ~2.2 GB uncompressed,
    which meant a MemoryError or an OOM kill on the swarm manager.

    Every entry in ``members`` is extracted. Only ``members[0]`` used to be,
    so a metadata author following the documented schema ("names inside the
    archive to copy out") silently lost every file after the first, and the
    dataset was then marked ready.
    """
    if f.members:
        members = list(f.members)
    else:
        matches = [n for n in names if Path(n).name == f.name]
        if matches:
            members = [matches[0]]
        else:
            regulars = [n for n in names if not n.endswith("/")]
            if len(regulars) != 1:
                raise DatasetNotReadyError(
                    f"cannot infer which archive member to extract for {f.name!r}; "
                    f"set 'members' in metadata.json"
                )
            members = [regulars[0]]

    for i, member in enumerate(members):
        if member not in names:
            raise DatasetNotReadyError(
                f"archive member {member!r} not found (declared for {f.name!r})"
            )
        # The first member keeps f.name; any others keep their own basename,
        # so a multi-member entry cannot overwrite itself.
        dest = target if i == 0 else target.parent / Path(member).name
        _reject_escaping_path(dest, target.parent)
        # Written beside the destination and renamed once complete: a copy that
        # failed half-way used to leave a truncated file under the final name,
        # which readiness (existence) then accepted.
        part = dest.with_name(f".{dest.name}.part")
        try:
            with open_fn(member) as src, part.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            os.replace(part, dest)
        finally:
            if part.exists():
                part.unlink()


def _reject_escaping_path(dest: Path, root: Path) -> None:
    """Refuse a destination outside `root` (metadata is not fully trusted)."""
    try:
        dest.resolve().relative_to(root.resolve())
    except ValueError:
        raise DatasetNotReadyError(
            f"refusing to write {dest} outside the dataset directory {root}"
        )
