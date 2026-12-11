"""SLOW5/BLOW5 reader compatibility layer.

The rest of UniMeth consumes a small POD5-like interface:
``read_ids`` plus ``get_read(read_id)`` returning an object with
``signal`` and ``calibration.offset/scale``.  This module adapts pyslow5
records to that interface so the existing data flow can stay unchanged.
"""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class Slow5IndexError(RuntimeError):
    """Raised when pyslow5 cannot use its native ``.idx`` sidecar."""


def _native_index_path(path):
    return Path(f"{Path(path)}.idx")


def _check_native_index_access(path):
    """Fail early when pyslow5 cannot read or create its native index."""
    signal_path = Path(path)
    index_path = _native_index_path(signal_path)
    if index_path.exists():
        if not index_path.is_file():
            raise Slow5IndexError(
                "SLOW5/BLOW5 native index path is not a file:\n"
                f"  {index_path}"
            )
        if not os.access(index_path, os.R_OK):
            raise Slow5IndexError(
                "SLOW5/BLOW5 native index is not readable:\n"
                f"  {index_path}"
            )
        return index_path

    if not os.access(signal_path.parent, os.W_OK):
        raise Slow5IndexError(
            "Required SLOW5/BLOW5 native index is missing:\n"
            f"  {index_path}\n"
            "The signal directory is not writable, so pyslow5 cannot create it.\n"
            "Create the index next to the signal file in a writable location:\n"
            f"  slow5tools index {signal_path}"
        )
    return index_path


def _verify_native_index(index_path, signal_path):
    if not index_path.is_file():
        raise Slow5IndexError(
            "pyslow5 could not create or load the required native index:\n"
            f"  {index_path}\n"
            "Create it next to the signal file and run again:\n"
            f"  slow5tools index {signal_path}"
        )


def _import_pyslow5():
    try:
        import pyslow5
    except ImportError as exc:
        raise ImportError(
            "Reading SLOW5/BLOW5 input requires pyslow5. "
            "Install pyslow5 separately with `pip install pyslow5` "
            "or `conda install -c bioconda pyslow5`. "
            "When installing UniMeth with pip, you can also include pyslow5 "
            "with `pip install \"unimeth[slow5]\"`."
        ) from exc
    except ValueError as exc:
        if "numpy.dtype size changed" in str(exc):
            raise ImportError(
                "pyslow5 is installed but is binary-incompatible with the current "
                "NumPy build. Reinstall pyslow5 in this environment, preferably "
                "with `pip install --no-cache-dir --force-reinstall pyslow5`, or "
                "rebuild it against the installed NumPy."
            ) from exc
        raise
    return pyslow5


def _open_slow5(path):
    signal_path = Path(path)
    if not signal_path.is_file():
        raise FileNotFoundError(f"SLOW5/BLOW5 file not found: {path}")

    _check_native_index_access(signal_path)
    pyslow5 = _import_pyslow5()
    return pyslow5.Open(str(signal_path), "r")


def _record_read_id(record):
    for key in ("read_id", "readID", "read_name"):
        if key in record:
            rid = record[key]
            return rid.decode() if isinstance(rid, bytes) else str(rid)
    raise KeyError("SLOW5 record does not contain a read_id field")


def _normalize_read_id(read_id):
    return read_id.decode() if isinstance(read_id, bytes) else str(read_id)


def _flatten_read_ids(read_ids):
    for read_id in read_ids:
        if isinstance(read_id, (list, tuple, np.ndarray)):
            yield from _flatten_read_ids(read_id)
        elif isinstance(read_id, (str, bytes)):
            yield _normalize_read_id(read_id)


def _iter_indexed_read_ids(signal_file, path):
    try:
        raw_read_ids = signal_file.get_read_ids()
    except Exception as exc:
        raise Slow5IndexError(
            "Unable to read IDs from the SLOW5/BLOW5 native index:\n"
            f"  {_native_index_path(path)}"
        ) from exc

    _verify_native_index(_native_index_path(path), path)
    found = False
    for read_id in _flatten_read_ids(raw_read_ids):
        found = True
        yield read_id
    if not found:
        raise Slow5IndexError(
            "No read IDs were returned from the SLOW5/BLOW5 native index:\n"
            f"  {_native_index_path(path)}"
        )


def _record_signal(record):
    for key in ("signal", "raw_signal", "raw_signal_pa"):
        if key in record:
            return np.asarray(record[key])
    raise KeyError("SLOW5 record does not contain a signal field")


def _calibration_from_record(record):
    digitisation = float(record.get("digitisation", record.get("digitization", 1.0)))
    offset = float(record.get("offset", 0.0))
    signal_range = float(record.get("range", digitisation))

    scale = signal_range / digitisation if digitisation else 1.0
    return SimpleNamespace(offset=offset, scale=scale)


class Slow5Reader:
    """POD5 DatasetReader-compatible wrapper for one SLOW5/BLOW5 file."""

    def __init__(self, path, load_read_ids=True):
        self.path = str(path)
        self._slow5 = _open_slow5(path)
        self.read_ids = []
        self._read_id_set = set()
        if load_read_ids:
            self._build_index()

    def _build_index(self):
        if hasattr(self._slow5, "get_read_ids"):
            self.read_ids = list(_iter_indexed_read_ids(self._slow5, self.path))
            self._read_id_set = set(self.read_ids)
            return

        for record in self._slow5.seq_reads():
            read_id = _record_read_id(record)
            self.read_ids.append(read_id)
        self._read_id_set = set(self.read_ids)

    def get_read(self, read_id):
        read_id = str(read_id)
        record = self._fetch_record(read_id)
        if record is None:
            raise KeyError(f"Read {read_id} not found in {self.path}")

        return self._adapt_record(read_id, record)

    def get_reads(self, read_ids):
        """Fetch a small read-ID batch using the native SLOW5 index."""
        normalized_ids = [_normalize_read_id(read_id) for read_id in read_ids]
        if not normalized_ids:
            return {}

        records = None
        if hasattr(self._slow5, "get_read_list"):
            for kwargs in ({"aux": "all", "pA": False}, {"aux": "all"}, {}):
                try:
                    records = self._slow5.get_read_list(normalized_ids, **kwargs)
                    _verify_native_index(
                        _native_index_path(self.path),
                        self.path,
                    )
                    break
                except TypeError:
                    continue
        if records is None:
            records = (self._fetch_record(read_id) for read_id in normalized_ids)

        return {
            read_id: self._adapt_record(read_id, record)
            for read_id, record in zip(normalized_ids, records)
            if record is not None
        }

    @staticmethod
    def _adapt_record(read_id, record):
        return SimpleNamespace(
            read_id=read_id,
            signal=_record_signal(record),
            calibration=_calibration_from_record(record),
        )

    def _fetch_record(self, read_id):
        if self._read_id_set and read_id not in self._read_id_set:
            return None

        lookup_error = None
        for kwargs in ({"aux": "all", "pA": False}, {"aux": "all"}, {}):
            try:
                return self._slow5.get_read(str(read_id), **kwargs)
            except TypeError:
                continue
            except KeyError:
                break
            except Exception as exc:
                lookup_error = exc
                break

        for record in self._slow5.seq_reads():
            if _record_read_id(record) == str(read_id):
                return record
        if lookup_error is not None:
            raise lookup_error
        return None

    def close(self):
        close = getattr(self._slow5, "close", None)
        if close is not None:
            close()
