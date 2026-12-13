"""Single-host multiprocessing pipeline for BAM-primary inference.

The main process only coordinates child processes and renders progress.  Data
flows through bounded queues owned by one BAM reader, a CPU feature pool, one
global binning/batching process, one model process per visible GPU, and one
output writer.
"""

from __future__ import annotations

import contextlib
import logging
import os
import queue
import signal
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from itertools import chain
from pathlib import Path
from typing import Any

from unimeth.inference.feature_pipeline import NormalizationCheckResult
from unimeth.inference.profiling import batch_profile, create_profile_directory
from unimeth.inference.progress import RecordCompletionTracker, format_compact_count
from unimeth.inference.resume import ReaderCursor


logger = logging.getLogger(__name__)
_QUEUE_POLL_SECONDS = 0.1
_PROCESS_JOIN_SECONDS = 30.0
_TERMINATION_GRACE_SECONDS = 2.0
_FORCE_JOIN_SECONDS = 2.0
_PROGRESS_UPDATE_INTERVAL_SECONDS = 0.5


def _progress_update_due(last_update: float, now: float) -> bool:
    return now - last_update >= _PROGRESS_UPDATE_INTERVAL_SECONDS


@dataclass(frozen=True)
class PipelineLayout:
    """Resolved process counts for one inference invocation."""

    gpu_count: int
    model_workers: int
    feature_workers: int
    bam_read_threads: int
    bam_write_threads: int
    bam_finalize_threads: int
    total_processes: int
    is_auto: bool


def resolve_pipeline_layout(
    configured_feature_workers: int | None,
    gpu_count: int,
) -> PipelineLayout:
    """Resolve global worker counts without creating processes or CUDA state."""
    if gpu_count < 0:
        raise ValueError("gpu_count must be >= 0")
    if configured_feature_workers is not None and configured_feature_workers < 1:
        raise ValueError("num_workers must be >= 1")

    model_workers = max(1, gpu_count)
    is_auto = configured_feature_workers is None
    feature_workers = (
        2 * model_workers
        if is_auto
        else configured_feature_workers
    )
    # BAM input and output run concurrently, so split the configured CPU
    # budget between them.  A value of one is pysam's single-threaded mode.
    bam_read_threads = max(1, feature_workers // 2)
    bam_write_threads = max(1, feature_workers - bam_read_threads)
    # Main coordinator + reader + batcher + writer + both worker pools.
    total_processes = 4 + model_workers + feature_workers
    return PipelineLayout(
        gpu_count=gpu_count,
        model_workers=model_workers,
        feature_workers=feature_workers,
        bam_read_threads=bam_read_threads,
        bam_write_threads=bam_write_threads,
        bam_finalize_threads=feature_workers,
        total_processes=total_processes,
        is_auto=is_auto,
    )


def _is_aligned_bam(args) -> bool:
    bam_mode = getattr(args, "resolved_bam_mode", None)
    if bam_mode is None:
        bam_mode = getattr(args, "bam_mode", None)
    if bam_mode not in ("aligned", "unaligned"):
        raise RuntimeError("BAM mode must be resolved before starting inference")
    return bam_mode == "aligned"


def should_sort_and_index_bam(args) -> bool:
    return _is_aligned_bam(args) and getattr(args, "sort_bam", True)


@dataclass(frozen=True)
class PipelineFailure:
    """An exception raised by one pipeline component."""

    stage: str
    worker_id: int | None
    error_type: str
    message: str
    traceback_text: str


@dataclass(frozen=True)
class ModelBatch:
    """One globally binned and collated CPU batch."""

    batch_id: int
    batch: dict[str, Any]


@dataclass(frozen=True)
class PredictionBatch:
    """CPU prediction values and metadata sent to the sole writer."""

    batch_id: int
    preds: Any
    methy: Any
    read_ids: list[str]
    chrs: list[str] | None
    strands: list[str] | None
    ref_pos: list[list[int]] | None
    read_pos: list[list[int]]
    labels: list[list[int]] | None
    patch_pos: list[list[int]]
    patch_idx: list[int]
    total_patches: list[int]
    output_record_keys: list[int | str]

    @property
    def site_count(self) -> int:
        return int(len(self.preds))


@dataclass(frozen=True)
class FeatureRecordBundle:
    """All inference patches produced for one accepted BAM record."""

    output_record_key: int | str
    patches: tuple[dict, ...]


@dataclass(frozen=True)
class FeatureStreamEnd:
    worker_id: int


@dataclass(frozen=True)
class ModelStreamEnd:
    pass


@dataclass(frozen=True)
class _PrefetchFailure:
    error: BaseException


@dataclass(frozen=True)
class PredictionStreamEnd:
    worker_id: int


@dataclass(frozen=True)
class RegisterInput:
    cursor: ReaderCursor
    offsets: tuple[int, ...]


@dataclass(frozen=True)
class NoOutputRecords:
    offsets: tuple[int, ...]


@dataclass(frozen=True)
class FeatureStreamDrained:
    pass


@dataclass(frozen=True)
class WriterReady:
    cursor: ReaderCursor | None = None
    pending_offsets: tuple[int, ...] = ()
    records: int = 0


@dataclass(frozen=True)
class WriterCheckpoint:
    records: int
    pending_records: int
    elapsed: float


@dataclass(frozen=True)
class ReaderProgress:
    stats: dict[str, int]


@dataclass(frozen=True)
class ReaderDone:
    stats: dict[str, int]
    registration_groups: int = 0
    registered_records: int = 0
    registration_seconds: float = 0.0


@dataclass(frozen=True)
class FeatureWorkerDone:
    worker_id: int
    stats: dict[str, int]
    records_without_patches: int
    yielded_patches: int


class NormalizationWarningReporter:
    """Render at most one normalization warning in the main process."""

    def __init__(self):
        self._warning_emitted = False

    def handle(self, message) -> None:
        if (
            self._warning_emitted
            or not isinstance(message, NormalizationCheckResult)
            or not message.is_suspicious
        ):
            return
        logger.warning(
            "Signal normalization may be incorrect: checked %s read(s), "
            "observed median mean=%.4g and median std=%.4g. Verify "
            "--dorado_version, --frequency, and that the BAM and "
            "POD5/SLOW5 inputs match.",
            message.read_count,
            message.median_mean,
            message.median_std,
        )
        self._warning_emitted = True


@dataclass(frozen=True)
class BatcherDone:
    batches: int
    patches: int


@dataclass(frozen=True)
class GPUWorkerReady:
    worker_id: int
    device: str


@dataclass(frozen=True)
class GPUWorkerDone:
    worker_id: int
    batches: int
    sites: int
    model_seconds: float


@dataclass(frozen=True)
class WriterProgress:
    records: int
    batches: int
    sites: int


@dataclass(frozen=True)
class WriterFinalizing:
    records: int
    batches: int
    sites: int
    incomplete_records: int
    bam_path: str | None
    tsv_path: str | None


@dataclass(frozen=True)
class WriterDone:
    records: int
    batches: int
    sites: int
    incomplete_records: int
    bam_path: str | None
    tsv_path: str | None


class PipelineCancelled(RuntimeError):
    """Internal signal used to unwind a child after another child fails."""


class CancellationFlag:
    """A shared zero-to-one flag without a lock a killed child could retain."""

    def __init__(self, context):
        self._value = context.RawValue("b", 0)

    def is_set(self):
        return bool(self._value.value)

    def set(self):
        self._value.value = 1


class _CoordinatorSignal:
    """Cancel on SIGTERM and let any in-progress child start finish first."""

    def __init__(self, stop_event):
        self.stop_event = stop_event
        self.received = False
        self.cleaning_up = False
        self._previous = None
        self._starting = False

    def install(self):
        if threading.current_thread() is threading.main_thread():
            self._previous = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, self._on_sigterm)

    def restore(self):
        if self._previous is not None:
            signal.signal(signal.SIGTERM, self._previous)

    def _on_sigterm(self, signum, _frame):
        if self.received:
            return  # Allow the first signal's cleanup to finish.
        self.received = True
        self.stop_event.set()
        if not self._starting and not self.cleaning_up:
            raise SystemExit(128 + signum)

    def start(self, process):
        self._starting = True
        try:
            process.start()
        finally:
            self._starting = False
        if self.received:
            raise SystemExit(128 + signal.SIGTERM)


class MultiprocessInferenceError(RuntimeError):
    """Raised in the main process when a pipeline component fails."""

    def __init__(self, failure: PipelineFailure):
        worker = "" if failure.worker_id is None else f" {failure.worker_id}"
        super().__init__(
            f"{failure.stage}{worker} failed with {failure.error_type}: "
            f"{failure.message}\n{failure.traceback_text}"
        )
        self.failure = failure


_MODEL_TENSOR_NAMES = (
    "signals",
    "encoder_mask",
    "decoder_input_ids",
    "signal_pos",
)
_GPU_TENSOR_NAMES = _MODEL_TENSOR_NAMES + ("batch_indices", "pos_indices")
_BAM_UNUSED_BATCH_FIELDS = (
    "chr",
    "strand",
    "ref_pos",
    "labels",
)


def prepare_collated_batch_for_transfer(
    batch: dict[str, Any],
    output_format: str,
) -> dict[str, Any]:
    """Share model tensors and discard metadata unused by the output format."""
    if output_format not in ("bam", "tsv", "both"):
        raise ValueError(f"unsupported output format: {output_format}")

    transferred = dict(batch)
    transferred.pop("signal_read_id", None)
    if output_format == "bam":
        for name in _BAM_UNUSED_BATCH_FIELDS:
            transferred.pop(name, None)
    for name in _MODEL_TENSOR_NAMES:
        transferred[name].share_memory_()
    return transferred


def _put_bounded(target_queue, item, stop_event) -> None:
    while not stop_event.is_set():
        try:
            target_queue.put(item, timeout=_QUEUE_POLL_SECONDS)
            return
        except queue.Full:
            continue
    raise PipelineCancelled("pipeline cancellation requested")


def _get_bounded(source_queue, stop_event):
    while not stop_event.is_set():
        try:
            return source_queue.get(timeout=_QUEUE_POLL_SECONDS)
        except queue.Empty:
            continue
    raise PipelineCancelled("pipeline cancellation requested")


def _check_writer_active(stop_event, parent) -> None:
    if parent is not None and not parent.is_alive():
        stop_event.set()
    if stop_event.is_set():
        raise PipelineCancelled("pipeline cancellation requested")


def _configure_batcher_torch_threads(torch_module) -> None:
    """Match PyTorch DataLoader workers for small collation operations."""
    torch_module.set_num_threads(1)
    torch_module.set_num_interop_threads(1)


def _prepare_prediction_indices(batch: dict[str, Any]) -> None:
    """Flatten sites in writer order after the batch reaches the model worker."""
    import numpy as np
    import torch

    patch_pos = batch["patch_pos"]
    site_counts = [len(positions) for positions in patch_pos]
    batch_indices = np.repeat(np.arange(len(patch_pos), dtype=np.int64), site_counts)
    pos_indices = np.fromiter(
        chain.from_iterable(patch_pos), dtype=np.int64, count=sum(site_counts),
    )
    batch["batch_indices"] = torch.from_numpy(batch_indices)
    batch["pos_indices"] = torch.from_numpy(pos_indices)


def _prefetch_model_batches(
    model_queue,
    prefetch_queue,
    stop_event,
    thread_initializer=None,
) -> None:
    """Fetch and pin one batch ahead while the GPU processes the current one."""
    try:
        if thread_initializer is not None:
            thread_initializer()
        while True:
            message = _get_bounded(model_queue, stop_event)
            if isinstance(message, ModelBatch):
                _prepare_prediction_indices(message.batch)
                for name in _GPU_TENSOR_NAMES:
                    message.batch[name] = message.batch[name].pin_memory()
            _put_bounded(prefetch_queue, message, stop_event)
            if isinstance(message, ModelStreamEnd):
                return
    except PipelineCancelled:
        return
    except BaseException as error:
        try:
            _put_bounded(prefetch_queue, _PrefetchFailure(error), stop_event)
        except PipelineCancelled:
            return


def _report_failure(
    status_queue,
    stop_event,
    stage: str,
    worker_id: int | None,
    error: BaseException,
) -> None:
    failure = PipelineFailure(
        stage=stage,
        worker_id=worker_id,
        error_type=type(error).__name__,
        message=str(error),
        traceback_text=traceback.format_exc(),
    )
    try:
        status_queue.put(failure)
    finally:
        stop_event.set()


def _guarded_worker(
    stage: str,
    worker_id: int | None,
    status_queue,
    stop_event,
    target,
    *args,
) -> None:
    try:
        target(*args)
    except PipelineCancelled:
        return
    except BaseException as error:
        _report_failure(status_queue, stop_event, stage, worker_id, error)


def _reader_worker_impl(
    args,
    record_queue,
    status_queue,
    stop_event,
    consumers: int,
    bam_threads: int,
    resume_start: WriterReady | None = None,
    writer_queue=None,
    registration_ack=None,
) -> None:
    from unimeth.ioutils.reader.bam_stream import (
        BamOffsetReader,
        BamStreamItem,
        BamStreamStats,
        BamStreamReader,
        SerializedBamStreamItem,
        get_signal_read_id,
        get_signal_source_hint,
    )
    from unimeth.inference.feature_pipeline import RecordStreamEnd
    from unimeth.inference.resume import REGISTRATION_BYTES, REGISTRATION_RECORDS

    cursor = resume_start.cursor if resume_start is not None else None
    reader = BamStreamReader(
        args.bam_dir,
        bam_mode=getattr(args, "resolved_bam_mode", getattr(args, "bam_mode", "auto")),
        mapq=getattr(args, "mapq_thres", 1),
        identity=getattr(args, "identity_thres", 0.0),
        include_supplementary=getattr(args, "include_supplementary", False),
        skip_unmapped=getattr(args, "skip_unmapped", True),
        chromosome_filter=getattr(args, "chr", "|"),
        threads=bam_threads,
        limit=getattr(args, "limit", None),
        track_cursor=cursor is not None,
        start_offset=cursor.next_offset if cursor is not None else None,
        initial_stats=cursor.stats if cursor is not None else None,
    )
    lookup_size = max(1, int(getattr(args, "signal_lookup_batch_size", 8)))

    def dispatch(records):
        for start in range(0, len(records), lookup_size):
            _put_bounded(record_queue, tuple(records[start:start + lookup_size]), stop_event)

    if cursor is not None and resume_start.pending_offsets:
        with BamOffsetReader(args.bam_dir) as replay_reader:
            replay = []
            for key in resume_start.pending_offsets:
                bam_record = replay_reader.get_record(key)
                replay.append(SerializedBamStreamItem.from_item(BamStreamItem(
                    key, get_signal_read_id(bam_record),
                    get_signal_source_hint(bam_record), bam_record,
                )))
                if len(replay) >= lookup_size:
                    dispatch(replay)
                    replay = []
            if replay:
                dispatch(replay)

    registration_groups = registered_records = 0
    registration_seconds = 0.0

    def register_and_dispatch(records, *, complete=False):
        nonlocal registration_groups, registered_records, registration_seconds
        registered_at = time.perf_counter()
        _put_bounded(writer_queue, RegisterInput(
            ReaderCursor(reader.next_offset, asdict(reader.stats), complete),
            tuple(item.output_record_key for item in records),
        ), stop_event)
        while not registration_ack.acquire(timeout=_QUEUE_POLL_SECONDS):
            if stop_event.is_set():
                raise PipelineCancelled("pipeline cancellation requested")
        if records:
            registration_groups += 1
            registered_records += len(records)
            registration_seconds += time.perf_counter() - registered_at
            dispatch(records)

    batch = []
    batch_bytes = 0
    last_progress = time.monotonic()
    if cursor is not None and cursor.input_complete:
        reader.stats = BamStreamStats(**cursor.stats)
        items = ()
    else:
        items = iter(reader)
    for item in items:
        serialized = SerializedBamStreamItem.from_item(item)
        batch.append(serialized)
        if cursor is not None:
            batch_bytes += len(serialized.sam_record)
            group_full = (
                len(batch) >= max(lookup_size, REGISTRATION_RECORDS)
                or batch_bytes >= REGISTRATION_BYTES
            )
        else:
            group_full = len(batch) >= lookup_size
        if group_full:
            if cursor is not None:
                register_and_dispatch(batch)
            else:
                dispatch(batch)
            now = time.monotonic()
            if _progress_update_due(last_progress, now):
                status_queue.put(ReaderProgress(asdict(reader.stats)))
                last_progress = now
            batch = []
            batch_bytes = 0
    if cursor is not None and not cursor.input_complete:
        register_and_dispatch(batch, complete=True)
        status_queue.put(ReaderProgress(asdict(reader.stats)))
    elif batch:
        dispatch(batch)
        status_queue.put(ReaderProgress(asdict(reader.stats)))
    for _ in range(consumers):
        _put_bounded(record_queue, RecordStreamEnd(), stop_event)
    status_queue.put(ReaderDone(
        asdict(reader.stats), registration_groups, registered_records, registration_seconds,
    ))


def _feature_worker_impl(
    worker_id: int,
    args,
    record_queue,
    feature_queue,
    status_queue,
    stop_event,
) -> None:
    import pysam

    from unimeth.inference.feature_pipeline import (
        BamFeatureBatchProcessor,
        NormalizationCheckSampler,
        iter_record_batches,
    )

    with pysam.AlignmentFile(args.bam_dir, "rb", check_sq=False) as bam_file:
        bam_header = bam_file.header
    processor = BamFeatureBatchProcessor(
        worker_id,
        args.signal_routing_plan,
        args,
    )
    normalization_check = NormalizationCheckSampler(worker_id)
    records_without_patches = 0
    yielded_patches = 0
    try:
        for serialized_batch in iter_record_batches(record_queue, stop_event):
            bam_batch = tuple(item.restore(bam_header) for item in serialized_batch)
            skipped = (
                {item.output_record_key for item in bam_batch}
                if getattr(args, "resume", False) else None
            )
            for bundle in processor.process(bam_batch):
                patches = tuple(bundle.patches)
                if normalization_check is not None:
                    normalization_result = normalization_check.observe(patches)
                    if normalization_result is not None:
                        status_queue.put(normalization_result)
                        normalization_check = None
                if patches:
                    yielded_patches += len(patches)
                    if skipped is not None:
                        skipped.remove(bundle.output_record_key)
                else:
                    records_without_patches += 1
                    if skipped is not None:
                        continue
                _put_bounded(
                    feature_queue,
                    FeatureRecordBundle(bundle.output_record_key, patches),
                    stop_event,
                )
            if skipped:
                _put_bounded(feature_queue, NoOutputRecords(tuple(skipped)), stop_event)
    finally:
        processor.close()
    _put_bounded(feature_queue, FeatureStreamEnd(worker_id), stop_event)
    status_queue.put(
        FeatureWorkerDone(
            worker_id=worker_id,
            stats=asdict(processor.stats),
            records_without_patches=records_without_patches,
            yielded_patches=yielded_patches,
        )
    )


def _batcher_worker_impl(
    args,
    output_format: str,
    feature_queue,
    model_queue,
    status_queue,
    stop_event,
    feature_workers: int,
    model_workers: int,
    consumer_release_event,
    writer_queue=None,
) -> None:
    import torch

    from unimeth.config import get_total_stride
    from unimeth.inference.batching import InferenceBinning, collate_inference

    _configure_batcher_torch_threads(torch)
    binning = InferenceBinning(args)
    pending = []
    batch_id = 0
    patch_count = 0
    ended = 0
    batch_size = max(1, int(args.batch_size))
    total_stride = get_total_stride(getattr(args, "model_type", "default"))

    def emit_pending() -> None:
        nonlocal pending, batch_id
        collated = collate_inference(
            pending,
            total_stride=total_stride,
        )
        transferred = prepare_collated_batch_for_transfer(
            collated,
            output_format,
        )
        _put_bounded(
            model_queue,
            ModelBatch(batch_id, transferred),
            stop_event,
        )
        batch_id += 1
        pending = []

    def emit(sample: dict) -> None:
        nonlocal pending, patch_count
        pending.append(sample)
        patch_count += 1
        if len(pending) >= batch_size:
            emit_pending()

    while ended < feature_workers:
        message = _get_bounded(feature_queue, stop_event)
        if isinstance(message, FeatureStreamEnd):
            ended += 1
            continue
        if isinstance(message, NoOutputRecords) and writer_queue is not None:
            _put_bounded(writer_queue, message, stop_event)
            continue
        if not isinstance(message, FeatureRecordBundle):
            raise TypeError(f"unexpected feature message: {type(message).__name__}")
        for patch in message.patches:
            for sample in binning.get_data(patch):
                if not (isinstance(sample, dict) and sample.get("__reads_complete__")):
                    emit(sample)

    for sample in binning.flush():
        emit(sample)
    if pending:
        emit_pending()
    if writer_queue is not None:
        _put_bounded(writer_queue, FeatureStreamDrained(), stop_event)
    for _ in range(model_workers):
        _put_bounded(model_queue, ModelStreamEnd(), stop_event)
    status_queue.put(BatcherDone(batches=batch_id, patches=patch_count))
    # PyTorch shared-memory senders must outlive every process using their tensors.
    while not consumer_release_event.acquire(timeout=_QUEUE_POLL_SECONDS):
        if stop_event.is_set():
            return


def _extract_predictions(
    decoder_input_ids,
    logits,
    batch_indices,
    pos_indices,
    label_indices,
):
    """Extract site probabilities using index tensors on the same device as logits."""
    import torch

    if pos_indices.numel() == 0:
        return (
            torch.empty(0, device=logits.device, dtype=torch.float32),
            torch.empty(0, device=logits.device, dtype=torch.long),
        )

    selected_logits = logits[batch_indices, pos_indices]
    relevant_logits = selected_logits.index_select(-1, label_indices)
    preds = torch.softmax(relevant_logits, dim=-1)[:, 1]
    methy = decoder_input_ids[batch_indices, pos_indices]
    return preds, methy


def _gpu_worker_impl(
    worker_id: int,
    device_index: int | None,
    args,
    model_queue,
    prediction_queue,
    status_queue,
    stop_event,
) -> None:
    import torch

    from unimeth.config import tokenizer
    from unimeth.model.loader import load_model

    if device_index is None:
        device = torch.device("cpu")
    else:
        torch.cuda.set_device(device_index)
        device = torch.device("cuda", device_index)

    model = load_model(
        config=getattr(args, "model_type", "default"),
        model_path=getattr(args, "model_dir", None),
        mode="inference",
        device=device,
        attention_backend="sdpa",
    )
    model.eval()
    label_indices = torch.tensor(
        [tokenizer["-"], tokenizer["+"]], dtype=torch.long, device=device,
    )
    status_queue.put(GPUWorkerReady(worker_id, str(device)))

    batches = 0
    sites = 0
    model_seconds = 0.0
    profile_timing = os.environ.get("UNIMETH_LOG_LEVEL", "INFO").upper() == "DEBUG"
    prefetch_thread = None
    input_queue = model_queue
    if device.type == "cuda":
        input_queue = queue.Queue(maxsize=1)
        prefetch_thread = threading.Thread(
            target=_prefetch_model_batches,
            name=f"unimeth-model-prefetch-{worker_id}",
            args=(
                model_queue,
                input_queue,
                stop_event,
                lambda: torch.cuda.set_device(device_index),
            ),
            daemon=True,
        )
        prefetch_thread.start()

    with batch_profile(getattr(args, "_profile_dir", None), device) as profile:
        while True:
            message = _get_bounded(input_queue, stop_event)
            if isinstance(message, _PrefetchFailure):
                raise message.error
            if isinstance(message, ModelStreamEnd):
                break
            if not isinstance(message, ModelBatch):
                raise TypeError(f"unexpected model message: {type(message).__name__}")

            batch = message.batch
            if profile is not None:
                profile.prepare(batch)
            if device.type == "cuda":
                for name in _GPU_TENSOR_NAMES:
                    batch[name] = batch[name].to(device, non_blocking=True)
                autocast = torch.amp.autocast("cuda", dtype=torch.bfloat16)
            else:
                _prepare_prediction_indices(batch)
                autocast = contextlib.nullcontext()

            started = time.perf_counter()
            with torch.inference_mode(), autocast:
                if profile is not None:
                    profile.start_forward()
                logits = model(
                    signals=batch["signals"],
                    encoder_mask=batch["encoder_mask"],
                    decoder_input_ids=batch["decoder_input_ids"],
                    signal_pos=batch["signal_pos"],
                )
                if profile is not None:
                    profile.end_forward()
                preds, methy = _extract_predictions(
                    batch["decoder_input_ids"],
                    logits,
                    batch["batch_indices"],
                    batch["pos_indices"],
                    label_indices,
                )
            if profile_timing and device.type == "cuda":
                torch.cuda.synchronize(device)
            model_seconds += time.perf_counter() - started

            preds_np = preds.float().cpu().numpy()
            methy_np = methy.long().cpu().numpy()
            if profile is not None:
                profile.write(message.batch_id, len(preds_np))
            result = PredictionBatch(
                batch_id=message.batch_id,
                preds=preds_np,
                methy=methy_np,
                read_ids=batch["read_id"],
                chrs=batch.get("chr"),
                strands=batch.get("strand"),
                ref_pos=batch.get("ref_pos"),
                read_pos=batch["read_pos"],
                labels=batch.get("labels"),
                patch_pos=batch["patch_pos"],
                patch_idx=batch["patch_idx"],
                total_patches=batch["total_patches"],
                output_record_keys=batch["output_record_key"],
            )
            _put_bounded(prediction_queue, result, stop_event)
            batches += 1
            sites += result.site_count

    if prefetch_thread is not None:
        prefetch_thread.join()
    _put_bounded(prediction_queue, PredictionStreamEnd(worker_id), stop_event)
    status_queue.put(
        GPUWorkerDone(
            worker_id=worker_id,
            batches=batches,
            sites=sites,
            model_seconds=model_seconds,
        )
    )


def _write_bam_predictions(writer, message):
    writer.write_batch(
        preds=message.preds,
        methy=message.methy,
        read_ids=message.read_ids,
        chrs=message.chrs,
        strands=message.strands,
        ref_pos=message.ref_pos,
        read_pos=message.read_pos,
        patch_pos=message.patch_pos,
        patch_idx=message.patch_idx,
        total_patches=message.total_patches,
        output_record_keys=message.output_record_keys,
    )


def _stream_resumable_bam(
    args, store, prediction_queue, status_queue, stop_event,
    model_workers, bam_write_threads, registration_ack,
) -> tuple[int, int]:
    from multiprocessing import parent_process

    from unimeth.inference.resume import CHECKPOINT_SECONDS, ResumeError, ResumeLedger
    from unimeth.ioutils.reader.bam_stream import BamOffsetReader
    from unimeth.ioutils.writer.bam_aggregation import AggregationBAMWriter

    parent = parent_process()
    ledger = ResumeLedger(store.state)
    ended = set()
    feature_done = False
    batches = sites = part_start = 0
    last_progress = time.monotonic()
    last_reported = (store.state.records, 0, 0, ledger.cursor.next_offset)
    deadline = None
    dirty = False

    store.restore_output()
    with BamOffsetReader(args.bam_dir) as reader, AggregationBAMWriter(
        output_path=str(store.next_part),
        template_bam_path=args.bam_dir,
        record_reader=reader,
        keep_mv=getattr(args, "keep_mv", False),
        threads=bam_write_threads,
        pending_offsets=ledger.pending,
    ) as writer:
        if store.state.output_prefix is not None and not store.state.output_prefix.end:
            writer.close_output()
            store.start_output()
            writer.open_output(str(store.next_part))
        status_queue.put(WriterReady(
            store.state.cursor, store.state.pending_offsets, store.state.records,
        ))
        while len(ended) < model_workers or not feature_done or not ledger.cursor.input_complete:
            _check_writer_active(stop_event, parent)
            try:
                message = prediction_queue.get(timeout=_QUEUE_POLL_SECONDS)
            except queue.Empty:
                message = None
            if message is not None and deadline is None:
                deadline = time.monotonic() + CHECKPOINT_SECONDS
            if isinstance(message, RegisterInput):
                ledger.register(message.cursor, message.offsets)
                dirty = True
                registration_ack.release()
            elif isinstance(message, NoOutputRecords):
                for key in message.offsets:
                    if key in writer.buffer:
                        raise ResumeError(f"BAM offset {key} has patches and a skip message")
                    ledger.finish(key)
                dirty = True
            elif isinstance(message, FeatureStreamDrained):
                if feature_done:
                    raise ResumeError("Duplicate feature stream end")
                feature_done = True
            elif isinstance(message, PredictionStreamEnd):
                if message.worker_id in ended or not 0 <= message.worker_id < model_workers:
                    raise ResumeError(f"Unexpected model worker end: {message.worker_id}")
                ended.add(message.worker_id)
            elif isinstance(message, PredictionBatch):
                pending_before = len(ledger.pending)
                _write_bam_predictions(writer, message)
                dirty |= len(ledger.pending) != pending_before
                batches += 1
                sites += message.site_count
            elif message is not None:
                raise TypeError(f"Unexpected BAM writer message: {type(message).__name__}")

            now = time.monotonic()
            written = writer.stats["records_written"]
            if _progress_update_due(last_progress, now):
                records = store.state.records + written - part_start
                progress = (records, batches, sites, ledger.cursor.next_offset)
                if progress != last_reported:
                    status_queue.put(WriterProgress(records, batches, sites))
                    last_reported = progress
                last_progress = now
            if dirty and deadline is not None and now >= deadline:
                writer.close_output()
                store.commit_part(ledger, written - part_start)
                status_queue.put(WriterCheckpoint(
                    store.state.records, len(ledger.pending), time.monotonic() - now,
                ))
                writer.open_output(str(store.next_part))
                part_start = written
                dirty = False
                deadline = time.monotonic() + CHECKPOINT_SECONDS

        _check_writer_active(stop_event, parent)
        ledger.require_finished()
        if writer.buffer:
            raise ResumeError("BAM output still contains incomplete records")
        writer.close_output()
        store.commit_part(ledger, writer.stats["records_written"] - part_start, finished=True)
    return batches, sites


def _writer_worker_impl(
    args,
    output_format: str,
    prediction_queue,
    status_queue,
    stop_event,
    model_workers: int,
    bam_write_threads: int,
    bam_finalize_threads: int,
) -> None:
    from multiprocessing import parent_process

    from unimeth.ioutils.reader.bam_stream import BamOffsetReader
    from unimeth.ioutils.writer.bam_aggregation import AggregationBAMWriter
    from unimeth.ioutils.writer.bam_finalize import (
        finalize_single_bam,
        normalize_bam_path,
    )
    from unimeth.ioutils.writer.tsv import DirectTSVWriter

    bam_final = bam_work = None
    tsv_final = tsv_work = None
    if output_format in ("bam", "both"):
        bam_final = str(normalize_bam_path(args.bam_out_dir or args.out_dir))
        bam_work = bam_final
    if output_format in ("tsv", "both"):
        import torch

        tsv_final = str(args.tsv_out_dir or args.out_dir)
        if getattr(args, "gzip", False) and not tsv_final.endswith(".gz"):
            tsv_final = f"{tsv_final}.gz"
        tsv_work = tsv_final

    stack = contextlib.ExitStack()
    bam_writer = tsv_writer = None
    failed = True
    try:
        if bam_work is not None:
            sort_bam = should_sort_and_index_bam(args)
            Path(bam_work).parent.mkdir(parents=True, exist_ok=True)
            bam_writer = stack.enter_context(
                AggregationBAMWriter(
                    output_path=bam_work,
                    template_bam_path=args.bam_dir,
                    record_reader=BamOffsetReader(
                        args.bam_dir,
                        threads=1,
                    ),
                    keep_mv=getattr(args, "keep_mv", False),
                    threads=bam_write_threads,
                )
            )
        if tsv_work is not None:
            Path(tsv_work).parent.mkdir(parents=True, exist_ok=True)
            tsv_writer = stack.enter_context(
                DirectTSVWriter(
                    tsv_work,
                    gzip_output=tsv_final.endswith(".gz"),
                )
            )

        ended = 0
        batches = 0
        sites = 0
        record_tracker = RecordCompletionTracker() if bam_writer is None else None
        records = 0
        last_progress = time.monotonic()
        parent = parent_process()
        while ended < model_workers:
            _check_writer_active(stop_event, parent)
            try:
                message = prediction_queue.get(timeout=_QUEUE_POLL_SECONDS)
            except queue.Empty:
                continue
            if isinstance(message, PredictionStreamEnd):
                ended += 1
                continue
            if not isinstance(message, PredictionBatch):
                raise TypeError(
                    f"unexpected prediction message: {type(message).__name__}"
                )

            if tsv_writer is not None:
                if any(
                    value is None
                    for value in (
                        message.chrs,
                        message.strands,
                        message.ref_pos,
                        message.labels,
                    )
                ):
                    raise RuntimeError(
                        "TSV prediction metadata is missing from a model batch"
                    )
                tsv_writer.write_batch(
                    preds=torch.from_numpy(message.preds),
                    methy=torch.from_numpy(message.methy),
                    read_ids=message.read_ids,
                    chrs=message.chrs,
                    strands=message.strands,
                    ref_pos=message.ref_pos,
                    read_pos=message.read_pos,
                    labels=message.labels,
                    patch_pos=message.patch_pos,
                )
            if bam_writer is not None:
                _write_bam_predictions(bam_writer, message)
                records = int(bam_writer.stats["records_written"])
            else:
                records += record_tracker.update_batch(
                    message.output_record_keys,
                    message.patch_idx,
                    message.total_patches,
                )
            batches += 1
            sites += message.site_count
            now = time.monotonic()
            if _progress_update_due(last_progress, now):
                status_queue.put(WriterProgress(records, batches, sites))
                last_progress = now

        if stop_event.is_set():
            raise PipelineCancelled("pipeline cancellation requested")
        failed = False
    finally:
        if failed:
            stack.__exit__(PipelineCancelled, PipelineCancelled(), None)
        else:
            stack.close()

    incomplete = (
        int(bam_writer.stats["reads_flushed_incomplete"])
        if bam_writer is not None
        else 0
    )
    if bam_writer is not None:
        records = int(bam_writer.stats["records_written"])
    status_queue.put(
        WriterFinalizing(
            records=records,
            batches=batches,
            sites=sites,
            incomplete_records=incomplete,
            bam_path=bam_final,
            tsv_path=tsv_final,
        )
    )
    if bam_work is not None:
        finalize_single_bam(
            bam_final,
            bam_work,
            threads=bam_finalize_threads,
            sort_and_index=sort_bam,
            index_threads=bam_finalize_threads,
        )
    if tsv_work is not None:
        if Path(tsv_work).resolve() != Path(tsv_final).resolve():
            os.replace(tsv_work, tsv_final)
    status_queue.put(
        WriterDone(
            records=records,
            batches=batches,
            sites=sites,
            incomplete_records=incomplete,
            bam_path=bam_final,
            tsv_path=tsv_final,
        )
    )


def _reader_worker(
    args,
    record_queue,
    status_queue,
    stop_event,
    consumers: int,
    bam_threads: int,
    resume_start=None,
    writer_queue=None,
    registration_ack=None,
) -> None:
    _guarded_worker(
        "BAM reader",
        None,
        status_queue,
        stop_event,
        _reader_worker_impl,
        args,
        record_queue,
        status_queue,
        stop_event,
        consumers,
        bam_threads,
        resume_start,
        writer_queue,
        registration_ack,
    )


def _feature_worker(worker_id, args, record_queue, feature_queue, status_queue, stop_event) -> None:
    _guarded_worker(
        "feature worker",
        worker_id,
        status_queue,
        stop_event,
        _feature_worker_impl,
        worker_id,
        args,
        record_queue,
        feature_queue,
        status_queue,
        stop_event,
    )


def _batcher_worker(
    args,
    output_format: str,
    feature_queue,
    model_queue,
    status_queue,
    stop_event,
    feature_workers,
    model_workers,
    consumer_release_event,
    writer_queue=None,
) -> None:
    _guarded_worker(
        "batcher",
        None,
        status_queue,
        stop_event,
        _batcher_worker_impl,
        args,
        output_format,
        feature_queue,
        model_queue,
        status_queue,
        stop_event,
        feature_workers,
        model_workers,
        consumer_release_event,
        writer_queue,
    )


def _gpu_worker(worker_id, device_index, args, model_queue, prediction_queue, status_queue, stop_event) -> None:
    _guarded_worker(
        "GPU worker" if device_index is not None else "model worker",
        worker_id,
        status_queue,
        stop_event,
        _gpu_worker_impl,
        worker_id,
        device_index,
        args,
        model_queue,
        prediction_queue,
        status_queue,
        stop_event,
    )


def _writer_worker(
    args,
    output_format,
    prediction_queue,
    status_queue,
    stop_event,
    model_workers,
    bam_write_threads,
    bam_finalize_threads,
    registration_ack=None,
    start_writing=None,
    prediction_precision="cpu-fp32",
) -> None:
    _guarded_worker(
        "writer",
        None,
        status_queue,
        stop_event,
        _locked_writer_worker_impl,
        args,
        output_format,
        prediction_queue,
        status_queue,
        stop_event,
        model_workers,
        bam_write_threads,
        bam_finalize_threads,
        registration_ack,
        start_writing,
        prediction_precision,
    )


def _locked_writer_worker_impl(
    args, output_format, prediction_queue, status_queue, stop_event,
    model_workers, bam_write_threads, bam_finalize_threads, registration_ack,
    start_writing=None,
    prediction_precision="cpu-fp32",
) -> None:
    from unimeth.inference.resume import ResumeDirectory, ResumeError, output_lock, resume_dir_for
    from multiprocessing import parent_process

    pipeline = MultiprocessInferencePipeline(args, output_format)
    outputs = pipeline._final_output_paths()
    artifacts = pipeline._output_artifact_paths(outputs)
    parent = parent_process()
    with contextlib.ExitStack() as locks:
        for path in sorted(set(outputs)):
            locks.enter_context(output_lock(path))
        if not getattr(args, "resume", False):
            force = getattr(args, "force", False)
            for path in outputs:
                sidecar = resume_dir_for(path)
                if sidecar.exists() or sidecar.is_symlink():
                    raise ResumeError(
                        f"Resume state exists for {path}. Use --resume or choose a new output path."
                    )
            pipeline._check_output_artifacts(artifacts, force=force)
            status_queue.put(WriterReady())
            if start_writing is not None:
                while not start_writing.acquire(timeout=_QUEUE_POLL_SECONDS):
                    _check_writer_active(stop_event, parent)
                _check_writer_active(stop_event, parent)
                pipeline._check_output_artifacts(artifacts, force=force)
            if force:
                for path in artifacts:
                    path.unlink(missing_ok=True)
            return _writer_worker_impl(
                args, output_format, prediction_queue, status_queue, stop_event,
                model_workers, bam_write_threads, bam_finalize_threads,
            )

        from unimeth.inference.resume import task_identity
        from unimeth.ioutils.writer.bam_finalize import finalize_resume_bam

        (bam_final,) = outputs
        sort_bam = should_sort_and_index_bam(args)
        store = ResumeDirectory(
            bam_final, task_identity(args, sort_bam, prediction_precision),
            artifacts[1:], live_output=True,
        )
        batches = sites = 0
        if store.state.phase == "inference":
            batches, sites = _stream_resumable_bam(
                args, store, prediction_queue, status_queue, stop_event,
                model_workers, bam_write_threads, registration_ack,
            )
            status_queue.put(WriterFinalizing(
                store.state.records, batches, sites, 0, str(bam_final), None,
            ))
        elif store.state.phase != "complete":
            status_queue.put(WriterFinalizing(
                store.state.records, batches, sites, 0, str(bam_final), None,
            ))
        finalize_resume_bam(
            store, sort_and_index=sort_bam, threads=bam_finalize_threads,
            check_active=lambda: _check_writer_active(stop_event, parent),
        )
        status_queue.put(WriterDone(store.state.records, batches, sites, 0, str(bam_final), None))


class MultiprocessInferencePipeline:
    """Coordinate the single-reader, multi-model, single-writer pipeline."""

    def __init__(self, args, output_format: str):
        if output_format not in ("bam", "tsv", "both"):
            raise ValueError(f"unsupported output format: {output_format}")
        if getattr(args, "resume", False):
            if getattr(args, "force", False):
                raise ValueError("--force cannot be combined with --resume")
            if output_format != "bam":
                raise ValueError("--resume requires --output_format bam")
            if not getattr(args, "model_dir", None):
                raise ValueError("--resume requires a fixed model checkpoint (--model)")
        self.args = args
        self.output_format = output_format
        if output_format in ("bam", "both"):
            from unimeth.ioutils.writer.bam_finalize import normalize_bam_path

            bam_path = Path(
                normalize_bam_path(args.bam_out_dir or args.out_dir)
            ).resolve()
            if bam_path == Path(args.bam_dir).resolve():
                raise ValueError("BAM output path must differ from the input BAM path")
        if output_format == "both":
            tsv_path = Path(args.tsv_out_dir or args.out_dir).resolve()
            if getattr(args, "gzip", False) and tsv_path.suffix != ".gz":
                tsv_path = Path(f"{tsv_path}.gz")
            if bam_path == tsv_path:
                raise ValueError(
                    "BAM and TSV outputs must use different paths when "
                    "--output_format both is selected"
                )

    @staticmethod
    def _visible_devices() -> tuple[int | None, ...]:
        import torch

        count = torch.cuda.device_count()
        return tuple(range(count)) if count else (None,)

    @staticmethod
    def _external_world_size() -> int:
        try:
            return int(os.environ.get("WORLD_SIZE", "1"))
        except ValueError:
            return 1

    def validate_launch(self) -> None:
        """Reject external multi-process launchers before shared setup begins."""
        if self._external_world_size() > 1:
            raise RuntimeError(
                "Do not use accelerate launch for inference. Run `unimeth infer` "
                "once; UniMeth will use all GPUs visible in CUDA_VISIBLE_DEVICES."
            )

    def _final_output_paths(self) -> tuple[Path, ...]:
        from unimeth.ioutils.writer.bam_finalize import normalize_bam_path

        paths = []
        if self.output_format in ("bam", "both"):
            paths.append(normalize_bam_path(self.args.bam_out_dir or self.args.out_dir))
        if self.output_format in ("tsv", "both"):
            final = str(self.args.tsv_out_dir or self.args.out_dir)
            if getattr(self.args, "gzip", False) and not final.endswith(".gz"):
                final = f"{final}.gz"
            paths.append(Path(final))
        # Resolving an output symlink would lock its target while cleanup
        # unlinks the symlink and the writer creates a different file.
        for path in paths:
            if path.is_symlink():
                raise ValueError(f"Output path must not be a symbolic link: {path}")
        return tuple(path.parent.resolve() / path.name for path in paths)

    @staticmethod
    def _bam_index_paths(final: Path) -> set[Path]:
        return {
            Path(f"{final}.bai"), Path(f"{final}.csi"),
            final.with_suffix(".bai"), final.with_suffix(".csi"),
        }

    def _output_artifact_paths(self, outputs: tuple[Path, ...]) -> tuple[Path, ...]:
        if self.output_format == "tsv":
            return outputs

        from unimeth.ioutils.writer.bam_finalize import bam_sorting_path

        bam = outputs[0]
        return (*outputs, bam_sorting_path(bam), *sorted(self._bam_index_paths(bam)))

    def _check_output_artifacts(self, artifacts: tuple[Path, ...], *, force: bool) -> None:
        from unimeth.inference.resume import ResumeError

        if Path(self.args.bam_dir).resolve() in artifacts:
            raise ResumeError(f"Cannot overwrite the input BAM: {self.args.bam_dir}")
        for path in artifacts:
            if not (path.exists() or path.is_symlink()):
                continue
            if path.is_symlink() or not path.is_file():
                raise ResumeError(f"Output path must be a regular file: {path}")
            if not force:
                raise ResumeError(
                    f"Output already exists: {path}. Use --force to overwrite or choose a new output path."
                )

    @staticmethod
    def _stop_processes(processes, stop_event, *, grace=_PROCESS_JOIN_SECONDS) -> None:
        stop_event.set()

        def join_until(children, seconds):
            deadline = time.monotonic() + seconds
            for child in children:
                child.join(timeout=max(0.0, deadline - time.monotonic()))
            return [child for child in children if child.is_alive()]

        started = [process for process in processes if process.pid is not None]
        remaining = join_until(started, grace)
        for process in remaining:
            process.terminate()
        remaining = join_until(remaining, _FORCE_JOIN_SECONDS)
        for process in remaining:
            process.kill()
        remaining = join_until(remaining, _FORCE_JOIN_SECONDS)
        if remaining:
            logger.warning("Pipeline processes still alive: %s", ", ".join(p.name for p in remaining))

    @staticmethod
    def _raise_on_dead_child(processes) -> None:
        for process in processes:
            if process.exitcode not in (None, 0):
                raise RuntimeError(
                    f"pipeline process {process.name!r} exited with code "
                    f"{process.exitcode} without reporting an error"
                )

    @staticmethod
    def _apply_status_message(
        message,
        reader_stats,
        feature_done,
        gpu_done,
    ):
        """Collect terminal diagnostics that may arrive just after writer completion."""
        batcher_done = None
        if isinstance(message, (ReaderProgress, ReaderDone)):
            reader_stats.clear()
            reader_stats.update(message.stats)
            if isinstance(message, ReaderDone) and message.registration_groups:
                logger.debug(
                    "Resume input registration: %s groups, %.1f records/group, %.3fs waiting",
                    message.registration_groups,
                    message.registered_records / message.registration_groups,
                    message.registration_seconds,
                )
        elif isinstance(message, FeatureWorkerDone):
            feature_done.append(message)
        elif isinstance(message, BatcherDone):
            batcher_done = message
        elif isinstance(message, GPUWorkerDone):
            gpu_done.append(message)
        return batcher_done

    def run(self, prepare=None) -> WriterDone:
        self.validate_launch()

        import torch.multiprocessing as multiprocessing
        from tqdm import tqdm

        from unimeth.inference.resume import remove_completed_resume_directory

        devices = self._visible_devices()
        gpu_count = len(devices) if devices[0] is not None else 0
        raw_workers = getattr(self.args, "num_workers", None)
        configured_workers = (
            None
            if getattr(self.args, "num_workers_auto", raw_workers is None)
            else int(raw_workers)
        )
        layout = resolve_pipeline_layout(configured_workers, gpu_count)
        model_workers = layout.model_workers
        feature_workers = layout.feature_workers
        bam_read_threads = layout.bam_read_threads
        bam_write_threads = layout.bam_write_threads
        bam_finalize_threads = layout.bam_finalize_threads
        device_label = (
            f"{layout.gpu_count} "
            f'{"GPU" if layout.gpu_count == 1 else "GPUs"}'
            if layout.gpu_count
            else "CPU"
        )
        logger.info(
            "Inference pipeline: %s, %s feature worker(s) (%s), "
            "BAM threads read=%s/write=%s/finalize=%s, "
            "%s processes total (including main)",
            device_label,
            feature_workers,
            "auto" if layout.is_auto else "configured",
            bam_read_threads,
            bam_write_threads,
            bam_finalize_threads,
            layout.total_processes,
        )

        context = multiprocessing.get_context("spawn")
        stop_event = CancellationFlag(context)
        # Released by the coordinator only after every model consumer has exited.
        batch_consumers_done = context.Semaphore(0)
        status_queue = context.Queue()
        record_queue = context.Queue(maxsize=max(2, feature_workers * 2))
        feature_queue = context.Queue(maxsize=max(4, feature_workers * 2))
        model_queue = context.Queue(maxsize=max(2, model_workers * 2))
        prediction_queue = context.Queue(maxsize=max(2, model_workers * 2))
        resume = getattr(self.args, "resume", False)
        registration_ack = context.Semaphore(0) if resume else None
        start_writing = None if resume else context.Semaphore(0)

        writer = context.Process(
            target=_writer_worker,
            name="unimeth-writer",
            args=(
                self.args,
                self.output_format,
                prediction_queue,
                status_queue,
                stop_event,
                model_workers,
                bam_write_threads,
                bam_finalize_threads,
                registration_ack,
                start_writing,
                "cuda-bf16" if gpu_count else "cpu-fp32",
            ),
        )
        gpu_processes = [
            context.Process(
                target=_gpu_worker,
                name=f"unimeth-model-{worker_id}",
                args=(
                    worker_id,
                    device_index,
                    self.args,
                    model_queue,
                    prediction_queue,
                    status_queue,
                    stop_event,
                ),
            )
            for worker_id, device_index in enumerate(devices)
        ]
        batcher = context.Process(
            target=_batcher_worker,
            name="unimeth-batcher",
            args=(
                self.args,
                self.output_format,
                feature_queue,
                model_queue,
                status_queue,
                stop_event,
                feature_workers,
                model_workers,
                batch_consumers_done,
                prediction_queue if resume else None,
            ),
        )
        feature_processes = [
            context.Process(
                target=_feature_worker,
                name=f"unimeth-feature-{worker_id}",
                args=(
                    worker_id,
                    self.args,
                    record_queue,
                    feature_queue,
                    status_queue,
                    stop_event,
                ),
            )
            for worker_id in range(feature_workers)
        ]
        processes = [writer, *gpu_processes, batcher, *feature_processes]

        ready = set()
        termination = _CoordinatorSignal(stop_event)
        completed_resume_output = None
        try:
            termination.install()
            termination.start(writer)
            while True:
                try:
                    message = status_queue.get(timeout=_QUEUE_POLL_SECONDS)
                except queue.Empty:
                    self._raise_on_dead_child([writer])
                    if writer.exitcode == 0:
                        raise RuntimeError("writer exited before reporting its resume state")
                    continue
                if isinstance(message, PipelineFailure):
                    raise MultiprocessInferenceError(message)
                if isinstance(message, WriterFinalizing):
                    logger.info("Resuming BAM finalization: %s", message.bam_path)
                if isinstance(message, WriterDone):
                    writer.join(timeout=_PROCESS_JOIN_SECONDS)
                    self._raise_on_dead_child([writer])
                    if writer.is_alive():
                        raise RuntimeError("Output finalized, but the writer did not exit")
                    logger.info("Output finalized: %s", message.bam_path)
                    if resume:
                        completed_resume_output = message.bam_path
                    return message
                if isinstance(message, WriterReady):
                    break
            resume_start = message if resume else None
            if resume_start is not None:
                logger.info(
                    "Resume state: %s BAM records saved, %s pending input records",
                    f"{resume_start.records:,}", f"{len(resume_start.pending_offsets):,}",
                )
            if prepare is not None:
                prepare()
            self.args._profile_dir = None
            if os.environ.get("UNIMETH_PROFILE") == "1":
                self.args._profile_dir = create_profile_directory(self._final_output_paths()[0])
                logger.info("Batch profiles: %s", self.args._profile_dir)
            if start_writing is not None:
                start_writing.release()
            reader = context.Process(
                target=_reader_worker,
                name="unimeth-bam-reader",
                args=(
                    self.args, record_queue, status_queue, stop_event, feature_workers,
                    bam_read_threads, resume_start, prediction_queue if resume else None,
                    registration_ack,
                ),
            )
            processes.append(reader)
            for process in gpu_processes:
                termination.start(process)

            while len(ready) < model_workers:
                try:
                    message = status_queue.get(timeout=_QUEUE_POLL_SECONDS)
                except queue.Empty:
                    self._raise_on_dead_child([writer, *gpu_processes])
                    if writer.exitcode == 0:
                        raise RuntimeError(
                            "writer exited before model workers became ready"
                        )
                    for worker_id, process in enumerate(gpu_processes):
                        if process.exitcode == 0 and worker_id not in ready:
                            raise RuntimeError(
                                f"model worker {worker_id} exited before reporting ready"
                            )
                    continue
                if isinstance(message, PipelineFailure):
                    raise MultiprocessInferenceError(message)
                if isinstance(message, GPUWorkerReady):
                    ready.add(message.worker_id)

            termination.start(batcher)
            for process in feature_processes:
                termination.start(process)
            termination.start(reader)

            description = {
                "bam": "Inference (BAM)",
                "tsv": "Inference",
                "both": "Inference (TSV+BAM)",
            }[self.output_format]
            saved_records = resume_start.records if resume_start is not None else 0
            progress = tqdm(desc=description, unit=" record", dynamic_ncols=True, initial=saved_records)
            started = time.perf_counter()
            reader_stats = {"total_records": 0, "yielded_records": 0}
            if resume_start is not None and resume_start.cursor is not None:
                reader_stats.update(resume_start.cursor.stats)
            writer_done = None
            feature_done = []
            gpu_done = []
            batcher_done = None
            inference_logged = False
            batcher_released = False
            normalization_warning = NormalizationWarningReporter()

            def collect_status(message):
                nonlocal batcher_done
                if isinstance(message, PipelineFailure):
                    raise MultiprocessInferenceError(message)
                normalization_warning.handle(message)
                collected = self._apply_status_message(
                    message, reader_stats, feature_done, gpu_done,
                )
                if collected is not None:
                    batcher_done = collected

            def release_batcher_if_ready():
                nonlocal batcher_released
                if batcher_released or not all(process.exitcode == 0 for process in gpu_processes):
                    return False
                batch_consumers_done.release()
                batcher_released = True
                return True

            def report_progress(records, sites):
                elapsed = max(time.perf_counter() - started, 1e-9)
                progress.update(max(0, records - int(progress.n)))
                progress.set_postfix_str(
                    f"{reader_stats['total_records']:,} scan, "
                    f"{reader_stats['yielded_records']:,} pass, "
                    f"{format_compact_count(sites)} sites, {sites / elapsed:,.0f} sites/s"
                )

            def log_inference_complete(message):
                elapsed = time.perf_counter() - started
                if resume:
                    logger.info(
                        "Inference complete: %s new records (%s total), %s batches, %s sites, %.1fs",
                        message.records - saved_records, message.records,
                        message.batches, message.sites, elapsed,
                    )
                else:
                    logger.info(
                        "Inference complete: %s records, %s batches, %s sites, %.1fs",
                        message.records, message.batches, message.sites, elapsed,
                    )

            try:
                if resume_start is not None and reader_stats["total_records"]:
                    report_progress(saved_records, 0)
                while writer_done is None:
                    if inference_logged and not batcher_released:
                        release_batcher_if_ready()
                    try:
                        message = status_queue.get(timeout=_QUEUE_POLL_SECONDS)
                    except queue.Empty:
                        self._raise_on_dead_child(processes)
                        if writer.exitcode == 0:
                            raise RuntimeError(
                                "writer exited without reporting completion"
                            )
                        continue
                    collect_status(message)
                    if isinstance(message, WriterCheckpoint):
                        with tqdm.external_write_mode(file=sys.stderr):
                            logger.info(
                                "Resume checkpoint: %s BAM records saved, %s pending (%.2fs)",
                                f"{message.records:,}", f"{message.pending_records:,}", message.elapsed,
                            )
                    elif isinstance(message, WriterProgress):
                        report_progress(message.records, message.sites)
                    elif isinstance(message, WriterFinalizing):
                        progress.update(max(0, message.records - int(progress.n)))
                        progress.close()
                        log_inference_complete(message)
                        inference_logged = True
                        if message.bam_path is not None:
                            logger.info("Finalizing BAM output...")
                    elif isinstance(message, WriterDone):
                        writer_done = message
                        logger.info(
                            "Output finalized: %s",
                            message.bam_path or message.tsv_path,
                        )
            finally:
                progress.close()

            # A child may be flushing diagnostics. Drain status until it exits.
            join_deadline = time.monotonic() + _PROCESS_JOIN_SECONDS
            while any(process.is_alive() for process in processes):
                self._raise_on_dead_child(processes)
                if release_batcher_if_ready():
                    join_deadline = time.monotonic() + _PROCESS_JOIN_SECONDS
                remaining = join_deadline - time.monotonic()
                if remaining <= 0:
                    alive = [process.name for process in processes if process.is_alive()]
                    raise RuntimeError(
                        "Output files are finalized, but pipeline processes did not exit: "
                        + ", ".join(alive)
                    )
                try:
                    message = status_queue.get(timeout=min(_QUEUE_POLL_SECONDS, remaining))
                except queue.Empty:
                    continue
                collect_status(message)
            for process in processes:
                process.join(timeout=0)
            self._raise_on_dead_child(processes)

            while True:
                try:
                    message = status_queue.get_nowait()
                except queue.Empty:
                    break
                collect_status(message)

            if not inference_logged:
                log_inference_complete(writer_done)
            logger.debug(
                "BAM records: total=%s, passed=%s",
                reader_stats.get("total_records", 0),
                reader_stats.get("yielded_records", 0),
            )
            logger.debug(
                "BAM filters: unmapped=%s, secondary=%s, duplicate=%s, "
                "supplementary=%s, mapq=%s, identity=%s, chromosome=%s",
                reader_stats.get("filtered_unmapped", 0),
                reader_stats.get("filtered_secondary", 0),
                reader_stats.get("filtered_duplicate", 0),
                reader_stats.get("filtered_supplementary", 0),
                reader_stats.get("filtered_mapq", 0),
                reader_stats.get("filtered_identity", 0),
                reader_stats.get("filtered_chromosome", 0),
            )
            if batcher_done is not None:
                logger.debug(
                    "Global batching: patches=%s, batches=%s",
                    batcher_done.patches,
                    batcher_done.batches,
                )
            if gpu_done:
                logger.debug(
                    "Model workers: %s",
                    ", ".join(
                        f"gpu{item.worker_id}={item.batches} batches/{item.model_seconds:.2f}s"
                        for item in sorted(gpu_done, key=lambda value: value.worker_id)
                    ),
                )
            if feature_done:
                feature_totals = {
                    name: sum(item.stats.get(name, 0) for item in feature_done)
                    for name in (
                        "lookup_batches",
                        "signal_missing_records",
                        "signal_source_hint_missing_records",
                        "hard_clipped_reconciled_records",
                        "signal_sequence_mismatch_records",
                        "feature_empty_records",
                        "feature_records",
                    )
                }
                logger.debug(
                    "Streaming features: signal_missing=%s, "
                    "signal_source_hint_missing=%s, hard_clipped_reconciled=%s, "
                    "signal_sequence_mismatch=%s, feature_empty=%s, "
                    "no_patches=%s, feature_records=%s, yielded_patches=%s, "
                    "lookup_batches=%s",
                    feature_totals["signal_missing_records"],
                    feature_totals["signal_source_hint_missing_records"],
                    feature_totals["hard_clipped_reconciled_records"],
                    feature_totals["signal_sequence_mismatch_records"],
                    feature_totals["feature_empty_records"],
                    sum(item.records_without_patches for item in feature_done),
                    feature_totals["feature_records"],
                    sum(item.yielded_patches for item in feature_done),
                    feature_totals["lookup_batches"],
                )
            if writer_done.incomplete_records:
                logger.warning(
                    "%s incomplete record(s) were written with partial MM/ML tags",
                    f"{writer_done.incomplete_records:,}",
                )
            if writer_done.bam_path is not None:
                logger.info("Final BAM: %s", writer_done.bam_path)
            if writer_done.tsv_path is not None:
                logger.info("Final TSV: %s", writer_done.tsv_path)
            if resume:
                completed_resume_output = writer_done.bam_path
            return writer_done
        except BaseException:
            termination.cleaning_up = True
            completed_resume_output = None
            if termination.received:
                logger.info("Received SIGTERM. Stopping inference workers...")
            self._stop_processes(
                processes, stop_event,
                grace=_TERMINATION_GRACE_SECONDS if termination.received else _PROCESS_JOIN_SECONDS,
            )
            raise
        finally:
            termination.cleaning_up = True
            try:
                for value in (
                    record_queue,
                    feature_queue,
                    model_queue,
                    prediction_queue,
                    status_queue,
                ):
                    try:
                        value.close()
                        value.join_thread()
                    except Exception:
                        pass
                if completed_resume_output is not None:
                    remove_completed_resume_directory(Path(completed_resume_output))
            finally:
                termination.restore()
