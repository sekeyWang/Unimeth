"""
Unified argument parsing configuration for all modes.
"""
import argparse
import datetime

from packaging.version import InvalidVersion, Version

from .modification_names import add_methylation_flags


def parse_dorado_version(value: str) -> str:
    """Validate and normalize a full Dorado semantic version."""
    try:
        version = Version(value)
    except InvalidVersion as exc:
        raise argparse.ArgumentTypeError(f'invalid Dorado version: {value}') from exc
    if len(version.release) != 3:
        raise argparse.ArgumentTypeError(
            "Dorado version must use major.minor.patch format, for example '0.7.1'"
        )
    return str(version)


def _parse_yes_no(value: str) -> bool:
    """Parse an explicit yes/no CLI value into a boolean."""
    normalized = value.lower()
    if normalized == 'yes':
        return True
    if normalized == 'no':
        return False
    raise argparse.ArgumentTypeError("expected 'yes' or 'no'")


def _parse_positive_int(value: str) -> int:
    """Parse a strictly positive integer CLI value."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected an integer greater than zero")
    return parsed


class _InferenceArgumentParser(argparse.ArgumentParser):
    """Resolve inference defaults before merging the shared training configuration."""

    def parse_known_args(self, args=None, namespace=None):
        parsed, remaining = super().parse_known_args(args, namespace)
        if parsed.max_bin_length is None:
            parsed.max_bin_length = parsed.batch_size
        return parsed, remaining


def create_argument_parser(mode: str) -> argparse.ArgumentParser:
    """
    Create an argument parser for the specified mode.
    
    Args:
        mode: One of 'pretrain', 'finetune', 'calibration', 'inference'
    
    Returns:
        Configured ArgumentParser instance
    """
    # Mode-specific descriptions
    descriptions = {
        'inference': 'UniMeth Inference - Predict DNA methylation from nanopore data',
        'pretrain': 'UniMeth Pretraining - Self-supervised training on unlabeled data',
        'finetune': 'UniMeth Fine-tuning - Supervised training with WGBS labels',
        'calibration': 'UniMeth Calibration - Calibrate model on target dataset',
    }
    
    # Mode-specific epilog (examples)
    epilogs = {
        'inference': '''
Examples:
  # BAM output with the default model
  unimeth infer \\
      --pod5 data.pod5 --bam data.bam \\
      --model model.pt --out results.bam \\
      --cpg 1 --chg 1 --chh 1 \\
      --pore_type R10.4.1 --frequency 5khz --dorado_version 0.7.1

  # Multi-GPU BAM output
  CUDA_VISIBLE_DEVICES=0,1,2,3 unimeth infer \\
      --pod5 data.pod5 --bam data.bam \\
      --model model.pt --out results.bam \\
      --cpg 1 --chg 1 --chh 1 \\
      --pore_type R10.4.1 --frequency 5khz --dorado_version 0.7.1

  # TSV output with the distilled model
  unimeth infer \\
      --pod5 data.pod5 --bam data.bam \\
      --model distilled_model.pt --out results.tsv --output_format tsv \\
      --model_type distilled \\
      --cpg 1 --batch_size 512 \\
      --pore_type R10.4.1 --frequency 5khz --dorado_version 0.7.1

Model Types:
  default   - 100M params, d_model=384, 12 layers, 4x CNN downsample
  distilled -  62M params, d_model=256,  6 layers, 8x CNN downsample (faster)
        ''',
    }
    
    parser_cls = _InferenceArgumentParser if mode == 'inference' else argparse.ArgumentParser
    parser = parser_cls(
        description=descriptions.get(mode, f'UniMeth {mode} mode'),
        epilog=epilogs.get(mode),
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Common data arguments
    parser.add_argument('--bam_dir', '--bam', dest='bam_dir', type=str,
                        help='Path to BAM file (must contain mv/ts tags)')
    parser.add_argument('--pod5_dir', '--pod5', dest='pod5_dir', type=str,
                        help='Path to POD5 file or directory containing raw signal files')
    if mode == 'inference':
        parser.add_argument('--slow5_dir', '--slow5', dest='slow5_dir', type=str,
                            help='Path to SLOW5/BLOW5 file or directory containing raw signal files')
    parser.add_argument('--chr', type=str, default='|', 
                        help='Chromosome filter: "|"=all, "|Chr1,Chr2"=include only, "Chr1,Chr2|"=exclude')
    if mode == 'inference':
        parser.add_argument('--max_bin_length', type=int,
                            help='Max sequences per bin before yielding (default: same as --batch_size).')
    else:
        parser.add_argument('--max_bin_length', type=int, default=512,
                            help='Max sequences per bin before yielding (default: 512). '
                                 'Smaller values reduce GPU idle wait at the cost of more padding.')
    parser.add_argument('--use_binning', type=int, default=1,
                        help='Enable length-based binning for DataLoader (1=yes, 0=no). Disabling reduces latency but may increase padding.')
    
    # Common model arguments
    parser.add_argument('--model_dir', '--model', dest='model_dir', type=str,
                        help='Path to model checkpoint (.pt, .bin, or pytorch_model.bin)')
    parser.add_argument(
        '--batch_size',
        type=int,
        default=256 if mode == 'inference' else None,
        help='Batch size per GPU (default: 256)',
    )
    parser.add_argument('--pore_type', type=str, choices=['R9.4.1', 'R10.4.1'],
                        help='Nanopore chemistry type')
    parser.add_argument('--frequency', type=str, choices=['4khz', '5khz'],
                        help='Sampling frequency of the data')
    parser.add_argument('--dorado_version', type=parse_dorado_version,
                        help=('Dorado basecaller semantic version override (e.g., 0.7.1, affects signal norm); '
                              'inference auto-detects it from the BAM header when omitted'))
    
    # Training-specific arguments
    if mode in ['pretrain', 'finetune', 'calibration']:
        parser.add_argument('--train_pod5_dir', '--train_pod5', dest='train_pod5_dir', type=str,
                            help='Path to training POD5 directory')
        parser.add_argument('--val_pod5_dir', '--val_pod5', dest='val_pod5_dir', type=str,
                            help='Path to validation POD5 directory')
        parser.add_argument('--max_steps', type=int, help='Maximum training steps')
        parser.add_argument('--val_num', type=int, help='Number of validation samples')
    
    # Methylation type flags (for finetune, calibration, inference)
    if mode in ['finetune', 'calibration', 'inference']:
        add_methylation_flags(parser)
    
    # Fine-tuning specific
    if mode in ['finetune', 'calibration']:
        parser.add_argument('--plant', type=int, default=0, 
                           help='Use plant-specific unbalanced loss (1=yes)')
    
    # Inference-specific arguments
    if mode == 'inference':
        parser.add_argument('--out_dir', '--out', dest='out_dir', type=str,
                           help='Output file path (.txt for TSV, .bam for BAM)')
        parser.add_argument('--limit', type=int, default=None, 
                           help='Process only the first N BAM records that pass filtering')
        parser.add_argument('--output_format', type=str, choices=['tsv', 'bam', 'both'],
                           default='bam', help='Output format: bam (default), tsv, or both (dual output for verification)')
        output_mode = parser.add_mutually_exclusive_group()
        output_mode.add_argument('--resume', action='store_true',
                                 help='Save or reuse checkpoints for BAM inference (requires a model checkpoint)')
        output_mode.add_argument('--force', action='store_true',
                                 help='Replace existing output files for a new inference run')
        parser.add_argument('--tsv_out_dir', '--tsv_out', dest='tsv_out_dir', type=str, default=None,
                           help='TSV output path when --output_format both (defaults to --out_dir)')
        parser.add_argument('--gzip', action='store_true',
                           help='Compress TSV output with gzip (.gz). Applies to --output_format tsv or both')
        parser.add_argument('--bam_out_dir', '--bam_out', dest='bam_out_dir', type=str, default=None,
                           help='BAM output path when --output_format both (defaults to --out_dir)')
        parser.add_argument('--model_type', type=str, choices=['default', 'distilled'],
                           default='default', 
                           help='Model architecture: default (100M params) or distilled (62M params, faster)')
        parser.add_argument('--num_workers', type=_parse_positive_int, default=None,
                           help='Total feature worker processes and BAM I/O thread cap '
                                '(default: auto, 2 per visible GPU)')
        parser.add_argument('--bam_mode', choices=['auto', 'aligned', 'unaligned'], default='auto',
                           help='BAM interpretation: auto-detect, aligned, or unaligned (default: auto)')
        parser.add_argument('--sort_bam', type=_parse_yes_no, default=True, metavar='{yes,no}',
                           help='Coordinate-sort and index aligned BAM output (default: yes)')
        parser.add_argument('--mapq', dest='mapq_thres', type=int, default=1,
                           help='Minimum mapping quality in aligned BAM mode (default: 1)')
        parser.add_argument('--identity', dest='identity_thres', type=float, default=0.0,
                           help='Minimum alignment identity in aligned BAM mode (default: 0.0)')
        parser.add_argument('--include_supplementary', action='store_true',
                           help='Process supplementary records in aligned BAM mode (default: skip)')
        parser.add_argument('--skip_unmapped', type=_parse_yes_no, default=True, metavar='{yes,no}',
                           help='Skip unmapped records in aligned BAM mode (default: yes)')
        parser.add_argument('--keep_mv', '--keep-mv', dest='keep_mv', action='store_true',
                           help='Keep mv tag in output modBAM (default: remove mv tag)')
        parser.add_argument('--signal_index', type=str, default=None,
                           help='Signal route index path (default: .unimeth-signal-index.sqlite in a multi-file signal directory)')
    
    # Run name with timestamp
    current_time = datetime.datetime.now()
    formatted_time = current_time.strftime("%Y%m%d_%H%M%S")
    parser.add_argument('--run_name', default=f'run_{formatted_time}',
                       help='Run name for logging and checkpoint naming')
    
    return parser


def merge_with_default_config(args: argparse.Namespace, default_config: dict) -> argparse.Namespace:
    """
    Merge parsed arguments with default configuration.
    
    Args:
        args: Parsed arguments
        default_config: Default configuration dictionary
    
    Returns:
        args with default values filled in
    """
    for key, value in default_config.items():
        if not hasattr(args, key) or getattr(args, key) is None:
            setattr(args, key, value)
    return args
