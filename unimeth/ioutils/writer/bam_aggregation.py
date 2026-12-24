"""
Aggregation BAM writer for inference results.

Writes methylation predictions to BAM format with MM/ML tags.
Features:
- Per-record aggregation: collects all patches for one BAM record before writing
- Bitmap tracking: uses patch_idx/total_patches to detect completeness
- Stable BAM virtual offsets identify the original output record
"""
import time
import logging
from array import array
from collections import OrderedDict, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Any


import pysam
import numpy as np
if TYPE_CHECKING:
    import torch

from unimeth.config import tokenizer, methy_types
from unimeth.utils.bam_tags import get_MM_ML

logger = logging.getLogger(__name__)
_INCOMPLETE_READ_DEBUG_LIMIT = 10


@dataclass
class PatchPrediction:
    """Single patch prediction data."""
    prob: float  # Methylation probability (0-1)
    methy_type: str  # Token like '[CpG]', '[CHG]', etc.
    read_pos: int
    ref_pos: int
    chr: str
    strand: str
    patch_idx: int  # Index within read


@dataclass
class ReadBuffer:
    """Buffer for aggregating patches of a single BAM record."""
    read_id: str
    expected: int  # Total patches expected
    output_record_key: int | str
    received: Dict[int, List[PatchPrediction]] = field(default_factory=lambda: defaultdict(list))
    create_time: float = field(default_factory=time.time)
    
    @property
    def is_complete(self) -> bool:
        return len(self.received) == self.expected
    
    def add_patch(self, patch_idx: int, pred: PatchPrediction):
        """Add predictions for a patch. A patch may contain multiple sites."""
        self.received[patch_idx].append(pred)


class AggregationBAMWriter:
    """
    BAM writer with per-read aggregation support.
    
    Records are aggregated by stable BAM virtual offset until all patches are
    received, then written to BAM with MM/ML tags.
    
    Args:
        output_path: Path to output BAM file
        template_bam_path: Path to template BAM for header copying
        record_reader: Offset reader for fetching original BAM records
        keep_mv: Whether to retain mv tags in output modBAM
    """
    
    def __init__(
        self,
        output_path: str,
        template_bam_path: str,
        record_reader,
        keep_mv: bool = False,
        threads: int = 1,
        *,
        pending_offsets: set[int] | None = None,
    ):
        if record_reader is None:
            raise ValueError("record_reader is required")
        self.output_path = output_path
        self.record_reader = record_reader
        self.keep_mv = keep_mv
        self.threads = max(1, int(threads or 1))
        self.pending_offsets = pending_offsets
        template = pysam.AlignmentFile(template_bam_path, "rb", check_sq=False)
        try:
            header = template.header
            self.header = (
                header.to_dict()
                if hasattr(header, "to_dict")
                else deepcopy(header)
            )
        finally:
            template.close()
        hd = self.header.setdefault("HD", {"VN": "1.6"})
        hd["SO"] = "unsorted"
        hd.pop("GO", None)
        hd.pop("SS", None)
        self.output_bam = None
        self.open_output(output_path)
        
        # Buffer state: OrderedDict maintains insertion order
        self.buffer: Dict[Any, ReadBuffer] = OrderedDict()
        
        # Statistics
        self.stats = {
            'reads_completed': 0,
            'reads_flushed_incomplete': 0,
            'reads_discarded_on_error': 0,
            'records_written': 0,
        }
        # Token to methylation type mapping
        self.token_to_type = {tokenizer[t]: t for t in methy_types}

    def open_output(self, output_path: str) -> None:
        if self.output_bam is not None:
            raise RuntimeError("Close the current BAM shard before opening another")
        self.output_path = output_path
        self.output_bam = pysam.AlignmentFile(
            output_path, "wb", header=self.header, threads=self.threads,
        )

    def close_output(self) -> None:
        """Close the current BAM file while retaining all buffered patches."""
        if self.output_bam is not None:
            handle, self.output_bam = self.output_bam, None
            handle.close()
    
    def write_batch(
        self,
        preds: "torch.Tensor | np.ndarray",
        methy: "torch.Tensor | np.ndarray",
        read_ids: List[str],
        chrs: List[str] | None,
        strands: List[str] | None,
        ref_pos: List[List[int]] | None,
        read_pos: List[List[int]],
        patch_pos: List[List[int]],
        patch_idx: List[int],
        total_patches: List[int],
        output_record_keys: List[int | str],
    ) -> int:
        """
        Process a batch of predictions.
        
        Args:
            preds: Tensor of shape [N_sites] with methylation probabilities
            methy: Tensor of shape [N_sites] with methylation type token IDs
            read_ids, chrs, strands: Per-read metadata
            ref_pos, read_pos, patch_pos: Per-read lists of positions
            patch_idx, total_patches: Per-read patch indices
            
        Returns:
            Number of sites processed
        """
        # Move to CPU for processing
        preds_np = preds if isinstance(preds, np.ndarray) else preds.cpu().numpy()
        methy_np = methy if isinstance(methy, np.ndarray) else methy.cpu().numpy()
        pending_offsets = self.pending_offsets
        
        # Flatten the per-read structure
        idx = 0
        sites_processed = 0
        
        for i, read_id in enumerate(read_ids):
            output_record_key = output_record_keys[i]
            buffer_key = output_record_key
            num_sites = len(patch_pos[i])

            # Initialize buffer for new read
            if buffer_key not in self.buffer:
                self.buffer[buffer_key] = ReadBuffer(
                    read_id,
                    total_patches[i],
                    output_record_key,
                )

            buf = self.buffer[buffer_key]
            p_idx = patch_idx[i] if isinstance(patch_idx[i], int) else patch_idx[i][0]
            if pending_offsets is not None and (
                buffer_key not in pending_offsets
                or buf.expected != total_patches[i]
                or not 0 <= p_idx < buf.expected
                or p_idx in buf.received
            ):
                raise RuntimeError(f"Invalid or duplicate patch {p_idx} for BAM offset {buffer_key}")

            if num_sites == 0:
                # Empty patch: mark as received so it counts toward completeness
                buf.received[p_idx]  # defaultdict auto-creates empty list
                if buf.is_complete:
                    self._flush_complete_read(buffer_key)
                continue

            # Add all sites from this patch
            for j in range(num_sites):
                pred_data = PatchPrediction(
                    prob=float(preds_np[idx]),
                    methy_type=self.token_to_type.get(int(methy_np[idx]), '[CpG]'),
                    read_pos=int(read_pos[i][j]),
                    ref_pos=int(ref_pos[i][j]) if ref_pos is not None else -1,
                    chr=chrs[i] if chrs is not None else "",
                    strand=strands[i] if strands is not None else "",
                    patch_idx=p_idx,
                )
                buf.add_patch(p_idx, pred_data)
                idx += 1
                sites_processed += 1

            # Check if read is complete
            if buf.is_complete:
                self._flush_complete_read(buffer_key)
        
        if pending_offsets is not None and (idx != len(preds_np) or idx != len(methy_np)):
            raise RuntimeError("BAM prediction values do not match patch positions")
        return sites_processed
    
    def _flush_complete_read(self, record_key):
        """Flush a complete read to BAM."""
        if record_key not in self.buffer:
            return
        
        buf = self.buffer.pop(record_key)

        # Generate MM/ML and write
        self._write_read_to_bam(buf)
        if self.pending_offsets is not None:
            self.pending_offsets.remove(record_key)
        self.stats['reads_completed'] += 1

    def _extract_positions_scores(
        self,
        preds: list,
        base_char: str,
        fwd_seq: str,
        bam_read
    ) -> tuple:
        """
        Extract base-type indices and scores for predictions of a specific base type.

        The MM tag encodes skip counts between modified bases, where each skip is the
        number of unmodified same-type bases. So positions must be the 0-based index
        of each modified base within the list of all same-type bases in the read.

        Args:
            preds: List of PatchPrediction objects
            base_char: Base character ('C' or 'A')
            fwd_seq: Forward sequence of the read
            bam_read: pysam AlignedSegment

        Returns:
            Tuple of (base_indices, scores): base_indices[i] is the position of the
            i-th modified base within all occurrences of base_char in fwd_seq.
        """
        # Find all forward-sequence positions of base_char
        all_fwd_positions = [i for i, c in enumerate(fwd_seq) if c == base_char]
        if not all_fwd_positions:
            return [], []

        pred_by_read_pos = {p.read_pos: p for p in preds if p.read_pos is not None}

        base_indices = []
        scores = []

        for base_idx, read_pos in enumerate(all_fwd_positions):
            if read_pos in pred_by_read_pos:
                base_indices.append(base_idx)
                scores.append(pred_by_read_pos[read_pos].prob * 100)

        return base_indices, scores

    def _write_read_to_bam(self, buf: ReadBuffer):
        """Write a read's aggregated predictions to BAM."""
        output_record_key = buf.output_record_key
        try:
            bam_read = self.record_reader.get_record(output_record_key)
        except (KeyError, OSError, ValueError) as exc:
            if self.pending_offsets is not None:
                raise RuntimeError(
                    f"BAM record {output_record_key} could not be loaded"
                ) from exc
            logger.warning("BAM record %s could not be loaded: %s", output_record_key, exc)
            return
        
        # Get forward sequence (original orientation)
        fwd_seq = bam_read.get_forward_sequence()
        if fwd_seq is None:
            return
        fwd_seq = fwd_seq.upper()
        
        # MM/ML tags are read-coordinate, so unaligned reads can still be written.
        # if bam_read.reference_name is None:
        #     return

        # Collect all predictions, grouped by canonical base type (C vs A).
        c_preds: list = []   # CpG + CHG + CHH
        a_preds: list = []   # m6A
        for patch_idx in sorted(buf.received.keys()):
            for pred in buf.received[patch_idx]:
                if pred.methy_type == '[m6A]':
                    a_preds.append(pred)
                else:
                    c_preds.append(pred)

        # ML entries follow the same group order as MM. Set the complete pair
        # once: setting tags separately for A would overwrite C predictions.
        mm_groups = []
        ml_values = array('B')
        for preds, base, mod_name in (
            (c_preds, 'C', 'C+m?,'), (a_preds, 'A', 'A+a?,'),
        ):
            positions, scores = self._extract_positions_scores(preds, base, fwd_seq, bam_read)
            if positions:
                mm, ml = get_MM_ML(positions, scores, mod_name)
                mm_groups.append(mm)
                ml_values.extend(ml)

        if ml_values:
            bam_read.set_tag('MM', ''.join(mm_groups), value_type='Z')
            bam_read.set_tag('ML', ml_values)
            # MM/ML coordinates describe the current BAM record SEQ. Rewrite MN
            # as well because hard-clipped supplementary records may carry the
            # parent record's stale sequence length.
            bam_read.set_tag('MN', len(fwd_seq), value_type='i')
            if not self.keep_mv and bam_read.has_tag('mv'):
                bam_read.set_tag('mv', None)
            self.output_bam.write(bam_read)
            self.stats['records_written'] += 1
    
    def close(self):
        """Close writer and flush remaining reads."""
        if self.pending_offsets is not None:
            try:
                self.close_output()
            finally:
                self.record_reader.close()
            if self.buffer:
                raise RuntimeError("Incomplete BAM records at end of resumable inference")
            return
        logger.info(f"Closing BAM writer, flushing {len(self.buffer)} remaining reads")
        
        # Preserve partial records at a normal end while reporting them clearly.
        incomplete_count = 0
        for record_key in list(self.buffer.keys()):
            buf = self.buffer[record_key]
            if not buf.is_complete:
                incomplete_count += 1
                if incomplete_count <= _INCOMPLETE_READ_DEBUG_LIMIT:
                    logger.debug(
                        "At close, read %s incomplete: %s/%s; "
                        "writing partial MM/ML tags",
                        buf.read_id,
                        len(buf.received),
                        buf.expected,
                    )
                self.stats['reads_flushed_incomplete'] += 1
                self._write_read_to_bam(buf)
            else:
                self._write_read_to_bam(buf)
                self.stats['reads_completed'] += 1

        omitted_count = incomplete_count - _INCOMPLETE_READ_DEBUG_LIMIT
        if omitted_count > 0:
            logger.debug(
                "%s additional incomplete read(s) omitted from per-read DEBUG output",
                omitted_count,
            )
        
        self.buffer.clear()
        try:
            self.close_output()
        finally:
            self.record_reader.close()
        
        # Log statistics
        logger.info(
            f"BAM writer stats: completed={self.stats['reads_completed']}, "
            f"written={self.stats['records_written']}, "
            f"incomplete={self.stats['reads_flushed_incomplete']}, "
            f"discarded_on_error={self.stats['reads_discarded_on_error']}"
        )

    def _close_after_error(self, exc_type):
        """Close output BAM without writing buffered partial reads after an error."""
        buffered_reads = len(self.buffer)
        incomplete_reads = sum(1 for buf in self.buffer.values() if not buf.is_complete)
        exc_name = getattr(exc_type, "__name__", str(exc_type))

        if buffered_reads:
            logger.warning(
                "Closing BAM writer after %s; discarding %d buffered reads "
                "(%d incomplete) to avoid partial MM/ML tags",
                exc_name,
                buffered_reads,
                incomplete_reads,
            )
            self.stats['reads_discarded_on_error'] += buffered_reads

        self.buffer.clear()
        try:
            self.close_output()
        finally:
            self.record_reader.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self.close()
        else:
            self._close_after_error(exc_type)
        return False
