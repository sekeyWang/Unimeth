"""Opt-in per-batch timing and memory statistics for inference workers."""

from __future__ import annotations

import csv
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


def create_profile_directory(output: Path) -> Path:
    """Keep separate runs, including resumed runs, in separate directories."""
    return Path(tempfile.mkdtemp(prefix=f"{output.name}.profile-", dir=output.parent))


@contextmanager
def batch_profile(directory: Path | None, device):
    if directory is None:
        yield None
        return

    name = f"profile_gpu{device.index}.tsv" if device.type == "cuda" else "profile_cpu.tsv"
    with (directory / name).open("x", newline="", encoding="utf-8") as stream:
        yield _BatchProfile(stream, device)


class _BatchProfile:
    def __init__(self, stream, device):
        import torch

        self.writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        self.writer.writerow((
            "batch_id", "batch_size", "sites", "signal_length", "encoder_length",
            "decoder_length", "encoder_padding_ratio", "decoder_padding_ratio",
            "forward_ms", "allocated_mib", "reserved_mib", "peak_allocated_mib",
        ))
        self.device = device
        self.cuda = torch.cuda if device.type == "cuda" else None
        if self.cuda is not None:
            self.start = self.cuda.Event(enable_timing=True)
            self.end = self.cuda.Event(enable_timing=True)

    def prepare(self, batch) -> None:
        """Read padding on the host before the batch moves to the device."""
        import numpy as np

        encoder = batch["encoder_mask"].numpy()
        decoder = batch["decoder_input_ids"].numpy()
        self.batch_size = encoder.shape[0]
        self.lengths_and_padding = (
            batch["signals"].shape[1], encoder.shape[1], decoder.shape[1],
            f"{1 - np.count_nonzero(encoder) / encoder.size:.6f}",
            f"{np.count_nonzero(decoder == -100) / decoder.size:.6f}",
        )
        if self.cuda is not None:
            self.cuda.reset_peak_memory_stats(self.device)

    def start_forward(self) -> None:
        if self.cuda is not None:
            self.start.record()
        else:
            self.started = time.perf_counter()

    def end_forward(self) -> None:
        if self.cuda is not None:
            self.end.record()
        else:
            self.forward_ms = (time.perf_counter() - self.started) * 1000

    def write(self, batch_id: int, sites: int) -> None:
        if self.cuda is not None:
            # The blocking prediction copies have already waited for the forward
            # on this stream, except when both outputs are empty.
            if not sites:
                self.end.synchronize()
            forward_ms = self.start.elapsed_time(self.end)
            memory = (
                self.cuda.memory_allocated(self.device),
                self.cuda.memory_reserved(self.device),
                self.cuda.max_memory_allocated(self.device),
            )
            memory_mib = tuple(f"{value / (1024 ** 2):.3f}" for value in memory)
        else:
            forward_ms = self.forward_ms
            memory_mib = ("", "", "")
        self.writer.writerow((
            batch_id, self.batch_size, sites, *self.lengths_and_padding,
            f"{forward_ms:.4f}", *memory_mib,
        ))
