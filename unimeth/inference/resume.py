"""Durable progress for the single streaming BAM writer."""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import re
import shutil
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path


logger = logging.getLogger(__name__)
_SHARD_SCHEMA_VERSION = 1
_LIVE_SCHEMA_VERSION = 2
_PHASES = ("inference", "inference_done", "bam_ready", "complete")
_PART_PATTERN = re.compile(r"part-\d+\.bam")
_BGZF_EOF = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")
CHECKPOINT_SECONDS = 300
REGISTRATION_RECORDS = 64
REGISTRATION_BYTES = 4 * 1024 * 1024


class ResumeError(RuntimeError):
    """Resume state is missing, incompatible, or inconsistent."""


def resume_dir_for(output: Path) -> Path:
    return output.with_name(f"{output.name}.resume")


@contextmanager
def output_lock(output: Path):
    """Hold a lock for as long as this process can write the output."""
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(f".{output.name}.unimeth.lock")
    with lock.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)

            def change_lock(acquire):
                mode = msvcrt.LK_NBLCK if acquire else msvcrt.LK_UNLCK
                msvcrt.locking(handle.fileno(), mode, 1)
        else:
            import fcntl

            def change_lock(acquire):
                mode = fcntl.LOCK_EX | fcntl.LOCK_NB if acquire else fcntl.LOCK_UN
                fcntl.flock(handle.fileno(), mode)

        try:
            change_lock(True)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            raise ResumeError(f"Output is in use by another UniMeth writer: {output}") from exc
        try:
            yield
        finally:
            change_lock(False)


def sync_file(path: Path) -> None:
    with path.open("r+b") as handle:
        os.fsync(handle.fileno())


def sync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            os.fsync(fd)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
                raise
    finally:
        os.close(fd)


def remove_completed_resume_directory(output: Path) -> None:
    """Remove the resume manifest after the coordinator finishes successfully."""
    directory = resume_dir_for(output)
    manifest = directory / "manifest.json"
    try:
        with output_lock(output):
            if directory.is_symlink() or manifest.is_symlink() or not manifest.is_file():
                return
            with manifest.open(encoding="utf-8") as handle:
                if json.load(handle)["state"]["phase"] != "complete":
                    return
            if any(path != manifest for path in directory.iterdir()):
                logger.warning("Resume directory contains extra files and was kept: %s", directory)
                return
            manifest.unlink()
            directory.rmdir()
            sync_directory(directory.parent)
    except (OSError, ResumeError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Could not remove completed resume directory %s: %s", directory, exc)


def file_stamp(path: Path) -> dict[str, int]:
    if not path.is_file():
        raise FileNotFoundError(path)
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def task_identity(args, sort_bam: bool, prediction_precision: str) -> dict:
    """Fingerprint scientific inputs and settings, excluding scheduling options."""
    import pysam

    from unimeth.ioutils.reader.raw_signal import collect_signal_paths

    def input_file(value):
        path = Path(value).resolve(strict=True)
        return {"path": str(path), **file_stamp(path)}

    bam = input_file(args.bam_dir)
    with pysam.AlignmentFile(bam["path"], "rb", check_sq=False) as handle:
        bam["header_sha256"] = hashlib.sha256(str(handle.header).encode()).hexdigest()
    model = input_file(args.model_dir)
    with open(model["path"], "rb") as handle:
        model["sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    files = collect_signal_paths(
        args.signal_dir,
        suffixes=getattr(args, "signal_suffixes", None),
        label=getattr(args, "signal_label", None),
    )
    # Preserve the file order from signal routing, including distinct symlink names.
    signals = [
        {"source": os.path.abspath(file), **input_file(file)}
        for file in files
    ]
    settings = {
        name: getattr(args, name, None)
        for name in (
            "resolved_bam_mode", "chr", "mapq_thres", "identity_thres",
            "skip_unmapped", "include_supplementary", "limit", "keep_mv",
            "frequency", "dorado_version", "pore_type", "model_type",
            "cpg", "chg", "chh", "m6A", "chunk_size", "overlap", "bin_size",
            "num_bins",
        )
    }
    return {
        "bam": bam,
        "model": model,
        "signals": signals,
        "settings": settings,
        "sort_bam": sort_bam,
        "prediction_precision": prediction_precision,
    }


@dataclass(frozen=True)
class ReaderCursor:
    next_offset: int | None = None
    stats: dict[str, int] = field(default_factory=dict)
    input_complete: bool = False


@dataclass(frozen=True)
class BamPrefix:
    # The EOF block can be overwritten by an append before its manifest commits.
    end: int = 0
    tail_sha256: str = ""

    @classmethod
    def from_file(cls, handle, end: int) -> BamPrefix:
        tail_size = min(end, 65536)
        handle.seek(end - tail_size)
        return cls(end, hashlib.sha256(handle.read(tail_size)).hexdigest())


@dataclass(frozen=True)
class ResumeState:
    cursor: ReaderCursor = field(default_factory=ReaderCursor)
    pending_offsets: tuple[int, ...] = ()
    parts: tuple[dict[str, int], ...] = ()
    records: int = 0
    phase: str = "inference"
    bam: dict[str, int] | None = None
    index: dict[str, int] | None = None
    assembled: dict[str, int] | None = None
    output_prefix: BamPrefix | None = None


class ResumeLedger:
    """The writer's live input prefix and records still in flight."""

    def __init__(self, state: ResumeState):
        self.cursor = state.cursor
        self.pending = set(state.pending_offsets)

    def register(self, cursor: ReaderCursor, offsets: tuple[int, ...]) -> None:
        previous = self.cursor.next_offset
        end = cursor.next_offset
        if (
            self.cursor.input_complete
            or cursor.stats.get("yielded_records", 0)
            != self.cursor.stats.get("yielded_records", 0) + len(offsets)
            or (previous is not None and (end is None or end < previous))
            or any(a >= b for a, b in zip(offsets, offsets[1:]))
            or any(key < 0 or end is None or key >= end
                   or (previous is not None and key < previous) for key in offsets)
        ):
            raise ResumeError("Invalid BAM input registration")
        self.pending.update(offsets)
        self.cursor = cursor

    def finish(self, key: int) -> None:
        try:
            self.pending.remove(key)
        except KeyError:
            raise ResumeError(f"BAM offset {key} is not pending") from None

    def require_finished(self) -> None:
        if not self.cursor.input_complete or self.pending:
            raise ResumeError(
                f"BAM input ended unexpectedly with {len(self.pending)} pending records"
            )


class ResumeDirectory:
    """Read and publish immutable progress under the caller's output lock."""

    def __init__(self, output: Path, identity: dict, other_outputs=(), *, live_output=False):
        self.output = output
        self.identity = identity
        self.directory = resume_dir_for(output)
        self.manifest = self.directory / "manifest.json"
        self.temporary_manifest = self.directory / "manifest.json.tmp"
        if self.directory.is_symlink():
            raise ResumeError(f"Resume directory must not be a symbolic link: {self.directory}")
        if self.manifest.is_file():
            self.state = self._load()
        else:
            if self.directory.exists() and (
                not self.directory.is_dir()
                or any(path != self.temporary_manifest for path in self.directory.iterdir())
            ):
                raise ResumeError(f"Resume directory has no manifest: {self.directory}")
            for value in (output, *other_outputs):
                path = Path(value)
                if path.exists() or path.is_symlink():
                    raise ResumeError(
                        f"Output already exists without a resume manifest: {path}. "
                        "Choose a new output path."
                    )
            self.directory.mkdir(parents=True, exist_ok=True)
            sync_directory(self.directory.parent)
            self.save(ResumeState(output_prefix=BamPrefix() if live_output else None))
        self._check_parts_and_remove_orphans()

    def _load(self) -> ResumeState:
        try:
            with self.manifest.open(encoding="utf-8") as handle:
                data = json.load(handle)
            version = data["schema_version"]
            if version not in (_SHARD_SCHEMA_VERSION, _LIVE_SCHEMA_VERSION):
                raise ResumeError(f"Unsupported resume manifest version: {self.manifest}")
            stored_identity = data["identity"]
            if "signals" in stored_identity:
                # Early manifests could include ".." in the absolute routing path.
                stored_identity = {
                    **stored_identity,
                    "signals": [
                        {**entry, "source": os.path.abspath(entry["source"])}
                        for entry in stored_identity["signals"]
                    ],
                }
            fields = data["state"]
            expected_identity = self.identity
            if fields["phase"] in _PHASES[1:] and "prediction_precision" in stored_identity:
                # Finalization does not run the model and may use another host.
                expected_identity = {
                    **expected_identity,
                    "prediction_precision": stored_identity["prediction_precision"],
                }
            if stored_identity != expected_identity:
                raise ResumeError(
                    "Inputs or prediction settings do not match the resume manifest. "
                    "Repeat the original command or choose a new output path."
                )
            self.identity = stored_identity
            fields["cursor"] = ReaderCursor(**fields["cursor"])
            fields["parts"] = tuple(fields["parts"])
            fields["pending_offsets"] = tuple(fields["pending_offsets"])
            if version == _LIVE_SCHEMA_VERSION:
                fields["output_prefix"] = BamPrefix(**fields["output_prefix"])
            state = ResumeState(**fields)
            prefix = state.output_prefix
            if (
                state.phase not in _PHASES
                or (version == _SHARD_SCHEMA_VERSION and prefix is not None)
                or (prefix is not None and (
                    state.parts or type(prefix.end) is not int or prefix.end < 0
                    or (prefix.end == 0 and (prefix.tail_sha256 or state.records))
                    or (prefix.end > 0 and not re.fullmatch(r"[0-9a-f]{64}", prefix.tail_sha256))
                ))
                or type(state.records) is not int or state.records < 0
                or type(state.cursor.input_complete) is not bool
                or (state.cursor.next_offset is not None
                    and (type(state.cursor.next_offset) is not int
                         or state.cursor.next_offset < 0))
                or any(type(n) is not int or n < 0 for n in state.cursor.stats.values())
                or any(type(key) is not int or state.cursor.next_offset is None
                       or not 0 <= key < state.cursor.next_offset
                       for key in state.pending_offsets)
                or tuple(sorted(set(state.pending_offsets))) != state.pending_offsets
                or state.records + len(state.pending_offsets)
                > state.cursor.stats.get("yielded_records", 0)
                or (state.phase != "inference"
                    and (state.pending_offsets or not state.cursor.input_complete
                         or not (state.parts or (prefix is not None and prefix.end))))
                or (state.phase in ("bam_ready", "complete") and state.bam is None)
                or (state.phase == "complete"
                    and bool(self.identity.get("sort_bam")) != (state.index is not None))
            ):
                raise ValueError("inconsistent phase, cursor or counters")
            return state
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ResumeError(f"Invalid resume manifest: {self.manifest}: {exc}") from exc

    def _part(self, number: int) -> Path:
        return self.directory / f"part-{number:08d}.bam"

    @property
    def parts(self) -> tuple[Path, ...]:
        return tuple(self._part(i) for i in range(len(self.state.parts)))

    @property
    def next_part(self) -> Path:
        return self._part(len(self.state.parts))

    def _check_parts_and_remove_orphans(self) -> None:
        keep = set(self.parts)
        if keep and self.state.phase != "complete":
            for path, expected in zip(self.parts, self.state.parts, strict=True):
                if path.is_symlink() or not path.is_file() or file_stamp(path) != expected:
                    raise ResumeError(f"Committed BAM shard is missing or changed: {path}")
        for path in self.directory.iterdir():
            if (
                path == self.temporary_manifest
                or (_PART_PATTERN.fullmatch(path.name) and path not in keep)
            ) and (path.is_symlink() or path.is_file()):
                path.unlink()

    def save(self, state: ResumeState) -> None:
        fields = asdict(state)
        version = _LIVE_SCHEMA_VERSION
        if state.output_prefix is None:
            fields.pop("output_prefix")
            version = _SHARD_SCHEMA_VERSION
        payload = {
            "schema_version": version,
            "identity": self.identity,
            "state": fields,
        }
        self.temporary_manifest.unlink(missing_ok=True)
        with self.temporary_manifest.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, separators=(",", ":"), allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(self.temporary_manifest, self.manifest)
        sync_directory(self.directory)
        self.state = state

    def start_output(self) -> None:
        """Publish the initial header-only BAM closed by the writer."""
        with self.next_part.open("r+b") as handle:
            end = handle.seek(0, os.SEEK_END) - len(_BGZF_EOF)
            if end <= 0:
                raise ResumeError(f"Incomplete BAM header: {self.next_part}")
            handle.seek(end)
            if handle.read() != _BGZF_EOF:
                raise ResumeError(f"Missing BAM EOF marker: {self.next_part}")
            prefix = BamPrefix.from_file(handle, end)
            os.fsync(handle.fileno())
        os.replace(self.next_part, self.output)
        sync_directory(self.output.parent)
        self.save(replace(self.state, output_prefix=prefix))

    def restore_output(self) -> None:
        """Discard bytes written beyond the last committed BAM prefix."""
        prefix = self.state.output_prefix
        if prefix is None or not prefix.end:
            return
        if self.output.is_symlink() or not self.output.is_file():
            raise ResumeError(f"Checkpoint BAM is missing or changed: {self.output}")
        with self.output.open("r+b") as handle:
            size = handle.seek(0, os.SEEK_END)
            if size < prefix.end or BamPrefix.from_file(handle, prefix.end) != prefix:
                raise ResumeError(f"Checkpoint BAM is missing or changed: {self.output}")
            if size == prefix.end + len(_BGZF_EOF):
                handle.seek(prefix.end)
                if handle.read(len(_BGZF_EOF)) == _BGZF_EOF:
                    return
            handle.seek(prefix.end)
            handle.write(_BGZF_EOF)
            handle.truncate()
            handle.flush()
            os.fsync(handle.fileno())

    def _append_part(self, part: Path, prefix: BamPrefix) -> BamPrefix:
        import pysam

        try:
            with pysam.AlignmentFile(str(part), "rb", check_sq=False) as bam:
                # HTSlib flushes its BAM header to a BGZF boundary when writing.
                start, within_block = divmod(bam.tell(), 1 << 16)
        except (OSError, ValueError) as exc:
            raise ResumeError(f"Cannot read BAM shard {part}: {exc}") from exc
        if within_block:
            raise ResumeError(f"BAM shard header does not end on a BGZF block boundary: {part}")

        output_error = f"Checkpoint BAM is missing or changed: {self.output}"
        with part.open("rb") as source:
            source_end = source.seek(0, os.SEEK_END) - len(_BGZF_EOF)
            if not 0 < start < source_end:
                raise ResumeError(f"BAM shard contains no record data: {part}")
            source.seek(source_end)
            if source.read(len(_BGZF_EOF)) != _BGZF_EOF:
                raise ResumeError(f"BAM shard is missing its BGZF EOF marker: {part}")
            source.seek(start)

            if self.output.is_symlink() or not self.output.is_file():
                raise ResumeError(output_error)
            with self.output.open("r+b") as target:
                size = target.seek(0, os.SEEK_END)
                if size != prefix.end + len(_BGZF_EOF) or BamPrefix.from_file(target, prefix.end) != prefix:
                    raise ResumeError(output_error)
                target.seek(prefix.end)
                if target.read(len(_BGZF_EOF)) != _BGZF_EOF:
                    raise ResumeError(output_error)

                target.seek(prefix.end)
                # Copy compressed records and the new EOF, replacing the old EOF.
                shutil.copyfileobj(source, target, length=1024 * 1024)
                end = target.tell() - len(_BGZF_EOF)
                if end - prefix.end != source_end - start:
                    raise ResumeError(f"Incomplete append from BAM shard: {part}")
                target.truncate()
                target.flush()
                os.fsync(target.fileno())
                return BamPrefix.from_file(target, end)

    def commit_part(self, ledger: ResumeLedger, records: int, *, finished=False) -> None:
        if finished:
            ledger.require_finished()
        part = self.next_part
        prefix = self.state.output_prefix
        parts = self.state.parts
        if prefix is None:
            sync_file(part)
            parts = (*parts, file_stamp(part))
        elif records:
            prefix = self._append_part(part, prefix)
        self.save(replace(
            self.state,
            cursor=ledger.cursor,
            pending_offsets=tuple(sorted(ledger.pending)),
            parts=parts,
            output_prefix=prefix,
            records=self.state.records + records,
            phase="inference_done" if finished else "inference",
        ))
        if prefix is not None:
            part.unlink()
