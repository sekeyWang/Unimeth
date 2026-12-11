"""
Finalize BAM part files produced during inference.
"""
import os
from dataclasses import replace
from pathlib import Path


def normalize_bam_path(bam_path: str | Path) -> Path:
    """Return a BAM output path with a .bam suffix."""
    path = Path(bam_path)
    if path.suffix == '.bam':
        return path
    return Path(f"{path}.bam")


def bam_part_path(bam_path: str | Path, rank: int, part_suffix: str | None = None) -> Path:
    """Return the rank-specific BAM part path for a final BAM path."""
    path = normalize_bam_path(bam_path)
    suffix = f"_{part_suffix}" if part_suffix else ""
    return path.with_name(f"{path.stem}_rank{rank}{suffix}{path.suffix}")


def bam_part_glob(bam_path: str | Path) -> str:
    """Return the glob pattern for rank-specific BAM part paths."""
    path = normalize_bam_path(bam_path)
    return str(path.with_name(f"{path.stem}_rank*{path.suffix}"))


def merged_unsorted_path(bam_path: str | Path) -> Path:
    """Return the temporary unsorted BAM path for a final BAM path."""
    path = normalize_bam_path(bam_path)
    return path.with_name(f"{path.stem}.merged_unsorted{path.suffix}")


def bam_sorting_path(bam_path: str | Path) -> Path:
    """Return the visible temporary path used while sorting a streamed BAM."""
    path = normalize_bam_path(bam_path)
    return path.with_name(f"{path.stem}.unimeth-sorting{path.suffix}")


def finalize_single_bam(
    bam_path: str,
    work_path: str,
    threads: int = 8,
    sort_and_index: bool = True,
    index_threads: int | None = None,
) -> None:
    """Finalize the sole writer's BAM stream without merging rank parts."""
    import pysam

    final_path = normalize_bam_path(bam_path)
    threads = max(1, int(threads or 1))
    if sort_and_index:
        work_path = Path(work_path)
        if work_path.resolve() == final_path.resolve():
            sorting_path = bam_sorting_path(final_path)
            if sorting_path.exists():
                sorting_path.unlink()
            pysam.sort(
                "-@",
                str(threads),
                "-o",
                str(sorting_path),
                str(work_path),
            )
            os.replace(sorting_path, final_path)
        else:
            pysam.sort("-@", str(threads), "-o", str(final_path), str(work_path))
            os.remove(work_path)
        if index_threads is None:
            pysam.index(str(final_path))
        else:
            index_threads = max(1, min(threads, int(index_threads or 1)))
            pysam.index("-@", str(index_threads), str(final_path))
        return
    if Path(work_path).resolve() != final_path.resolve():
        os.replace(work_path, final_path)


def finalize_part_bams(
    bam_path: str,
    part_files: list[str],
    threads: int = 8,
    sort_and_index: bool = True,
) -> None:
    """Merge, sort, and index BAM part files using pysam."""
    if not part_files:
        return

    import pysam

    final_path = normalize_bam_path(bam_path)
    threads = max(1, int(threads or 1))

    if len(part_files) == 1:
        finalize_single_bam(
            str(final_path),
            part_files[0],
            threads=threads,
            sort_and_index=sort_and_index,
        )
    else:
        if sort_and_index:
            merged_unsorted = merged_unsorted_path(final_path)
            pysam.merge("-@", str(threads), "-f", str(merged_unsorted), *part_files)
            pysam.sort("-@", str(threads), "-o", str(final_path), str(merged_unsorted))
            os.remove(merged_unsorted)
        else:
            pysam.merge("-@", str(threads), "-f", str(final_path), *part_files)
        for part_file in part_files:
            os.remove(part_file)

    if sort_and_index and len(part_files) > 1:
        pysam.index(str(final_path))


def finalize_resume_bam(store, *, sort_and_index: bool, threads: int, check_active=None) -> None:
    """Finish a checkpoint BAM or assemble a legacy shard-based run."""
    import pysam

    from unimeth.inference.resume import ResumeError, file_stamp, sync_directory, sync_file

    if store.state.phase == "inference":
        raise ResumeError("Cannot finalize BAM while inference is incomplete")
    output = store.output
    live_output = store.state.output_prefix is not None
    index = Path(f"{output}.bai")
    list_path = store.directory / "parts.txt"
    assembled = store.directory / "assembled.bam"
    bam_tmp = store.directory / "finalizing.bam"
    index_tmp = store.directory / "finalizing.bai"
    sort_prefix = store.directory / "sort-spill"
    threads = max(1, int(threads))

    def verify_active():
        if check_active is not None:
            check_active()

    def remove_sort_spills():
        for path in store.directory.glob(f"{sort_prefix.name}.*.bam"):
            if path.is_symlink() or path.is_file():
                path.unlink()

    def matches(path, stamp):
        return stamp is not None and path.is_file() and file_stamp(path) == stamp

    def concatenate(destination):
        destination.unlink(missing_ok=True)
        list_path.unlink(missing_ok=True)
        with list_path.open("w", encoding="utf-8", newline="\n") as handle:
            for part in store.parts:
                handle.write(f"{part}\n")
        pysam.cat("-b", str(list_path), "-o", str(destination))

    def check_bam(path, index_path=None):
        kwargs = {"index_filename": str(index_path)} if index_path is not None else {}
        with pysam.AlignmentFile(str(path), "rb", check_sq=False, **kwargs) as handle:
            handle.check_truncation()
            if index_path is not None:
                handle.check_index()

    if store.state.phase == "inference_done":
        verify_active()
        if live_output:
            store.restore_output()
        bam_tmp.unlink(missing_ok=True)
        candidate = bam_tmp
        if sort_and_index:
            remove_sort_spills()
            if live_output:
                source = output
            elif len(store.parts) == 1:
                source = store.parts[0]
            else:
                if not matches(assembled, store.state.assembled):
                    concatenate(assembled)
                    check_bam(assembled)
                    sync_file(assembled)
                    verify_active()
                    store.save(replace(store.state, assembled=file_stamp(assembled)))
                source = assembled
            pysam.sort(
                "-@", str(threads), "-T", str(sort_prefix), "-o", str(bam_tmp), str(source),
            )
        elif live_output:
            candidate = output
        else:
            concatenate(bam_tmp)
        check_bam(candidate)
        sync_file(candidate)
        verify_active()
        if not live_output:
            os.replace(candidate, output)
            sync_directory(output.parent)
            candidate = output
        # For a live BAM, persist the sorted candidate before replacing the unsorted source.
        store.save(replace(store.state, phase="bam_ready", bam=file_stamp(candidate)))

    if live_output and store.state.phase == "bam_ready" and matches(bam_tmp, store.state.bam):
        verify_active()
        os.replace(bam_tmp, output)
        sync_directory(output.parent)
        sync_directory(store.directory)

    if not matches(output, store.state.bam):
        raise ResumeError(f"Final BAM is missing or changed: {output}")
    if store.state.phase == "bam_ready":
        verify_active()
        index_stamp = None
        if sort_and_index:
            index_tmp.unlink(missing_ok=True)
            pysam.index("-@", str(threads), "-o", str(index_tmp), str(output))
            check_bam(output, index_tmp)
            sync_file(index_tmp)
            verify_active()
            os.replace(index_tmp, index)
            sync_directory(index.parent)
            index_stamp = file_stamp(index)
        store.save(replace(store.state, phase="complete", index=index_stamp))

    if sort_and_index and not matches(index, store.state.index):
        raise ResumeError(f"Final BAM index is missing or changed: {index}")
    check_bam(output, index if sort_and_index else None)
    for path in (*store.parts, list_path, assembled, bam_tmp, index_tmp):
        path.unlink(missing_ok=True)
    remove_sort_spills()
