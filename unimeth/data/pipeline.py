"""
Read processing pipeline.

Provides functions for processing reads into model input format.
"""
from functools import lru_cache

import numpy as np
from packaging.version import Version

from unimeth.config import tokenizer
from .patcher import patch_sequence
from .sites import get_methy_type


DORADO_NORMALIZATION_BOUNDARY = Version('0.7.1')
DORADO_PA_TAGS_BOUNDARY = Version('0.9.2')


@lru_cache(maxsize=8)
def _uses_legacy_dorado_normalization(dorado_version: str) -> bool:
    return Version(dorado_version) <= DORADO_NORMALIZATION_BOUNDARY


@lru_cache(maxsize=8)
def _uses_pa_bam_tag_coordinates(dorado_version: str) -> bool:
    return Version(dorado_version) >= DORADO_PA_TAGS_BOUNDARY


def weight_bis(num):
    """Calculate weight for bisulfite label based on distance from 50."""
    return 10 * ((num - 50) / 50) ** 2


def get_norm_params(feature, frequency, dorado_version):
    """
    Get signal normalization parameters.
    
    Args:
        feature: Feature dictionary with calibration values
        frequency: Sampling frequency ('4khz' or '5khz')
        dorado_version: Dorado basecaller semantic version
        
    Returns:
        Tuple of (shift, scale)
    """
    shift_dacs_to_pa, scale_dacs_to_pa = feature['shift_dacs_to_pa'], feature['scale_dacs_to_pa']
    shift_pa_to_norm, scale_pa_to_norm = feature['shift_pa_to_norm'], feature['scale_pa_to_norm']
    
    dorado_version = str(dorado_version)
    if frequency == '5khz' and _uses_legacy_dorado_normalization(dorado_version):
        # Dorado <= 0.7.1 uses the legacy 5 kHz tag convention.
        shift = 1 - shift_pa_to_norm
        scale = 1 / scale_pa_to_norm
    elif frequency == '5khz' and not _uses_pa_bam_tag_coordinates(dorado_version):
        # Dorado 0.7.2-0.9.1 stores sm/sd in raw DAC coordinates.
        shift = shift_pa_to_norm
        scale = scale_pa_to_norm
    else:
        # Dorado >= 0.9.2 stores sm/sd in pA; 4 kHz already uses this conversion.
        shift = (shift_pa_to_norm / scale_dacs_to_pa) - shift_dacs_to_pa
        scale = scale_pa_to_norm / scale_dacs_to_pa
    
    return shift, scale


def add_tokens(bases, signal_event, pred_pos, ref_pos=None, bis_label=None,
               detect_cpg=0, detect_chg=0, detect_chh=0, detect_m6a=0):
    """
    Add methylation type tokens to sequence.
    
    Args:
        bases: List of bases
        signal_event: List of signal events
        pred_pos: Positions of methylation sites
        ref_pos: Reference positions (optional)
        bis_label: Bisulfite labels (optional)
        detect_cpg/chg/chh/m6a: Detection flags
        
    Returns:
        Tuple of (data_dict, meta_data)
    """
    new_bases, new_signal_event = [], []
    meta_data = []
    start = 0
    for i, pos_p in enumerate(pred_pos):
        methy_type = get_methy_type(bases, pos_p, detect_cpg, detect_chg, detect_chh, detect_m6a)
        if methy_type is None:
            continue

        end = pos_p + 1
        new_bases.extend(bases[start:end])
        new_signal_event.extend(signal_event[start:end])
        new_bases.append(methy_type)
        new_signal_event.append([])
        meta_data.append({
            'ref_pos': None if ref_pos is None else ref_pos[i],
            'labels': -1 if bis_label is None else bis_label[i],
            'read_pos': pos_p,
        })
        start = end

    if meta_data:
        new_bases.extend(bases[start:])
        new_signal_event.extend(signal_event[start:])
        bases[:] = new_bases
        signal_event[:] = new_signal_event

    data_dict = {
        'bases': bases,
        'signal_event': signal_event,
    }
    return data_dict, meta_data


from unimeth.config import get_total_stride as _compute_total_stride


def _get_total_stride(args):
    """Get total stride from args based on model_type."""
    model_type = getattr(args, 'model_type', 'default')
    return _compute_total_stride(model_type)


def get_inference_datasets(feature, args):
    """
    Generate inference datasets from a feature.
    
    Args:
        feature: Feature dictionary
        args: Arguments with overlap, chunk_size, etc.
        
    Yields:
        Inference data dictionaries
    """
    new_feature, meta_data = add_tokens(
        bases=feature['bases'],
        signal_event=feature['signal_event'],
        pred_pos=feature['pred_pos'],
        ref_pos=feature['ref_pos'],
        bis_label=feature['bis_label'],
        detect_cpg=args.cpg,
        detect_chg=args.chg,
        detect_chh=args.chh,
        detect_m6a=args.m6A
    )
    
    shift, scale = get_norm_params(feature, args.frequency, args.dorado_version)
    total_stride = _get_total_stride(args)
    
    # Apply same filters as Binning.get_data() so total_patches matches what Binning will yield
    bin_max = getattr(args, 'bin_size', 500) * getattr(args, 'num_bins', 15)
    patches = [
        patch for patch in patch_sequence(
            mode=args.mode,
            bases=new_feature['bases'],
            signal_event=new_feature['signal_event'],
            shift=shift,
            scale=scale,
            meta_data=meta_data,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            total_stride=total_stride
        )
        if len(patch['patch_pos']) > 0
        and len(patch['signals']) >= 50
        and len(patch['signals']) < bin_max
    ]
    total_patches = len(patches)

    for patch_idx, patch in enumerate(patches):
        inference_data = {
            'read_id': feature['read_id'],
            'signal_read_id': feature.get('signal_read_id', feature['read_id']),
            'output_record_key': feature.get('output_record_key', feature['read_id']),
            'chr': feature['chr'],
            'strand': feature['strand'],
            'signals': patch['signals'],
            'signal_pos': patch['signal_pos'],
            'decoder_input_ids': patch['decoder_input_ids'],
            'patch_pos': patch['patch_pos'],
            'read_pos': patch['read_pos'],
            'ref_pos': patch['ref_pos'],
            'labels': patch['labels'],
            'patch_idx': patch_idx,
            'total_patches': total_patches,
        }
        yield inference_data


def get_finetune_datasets(feature, args):
    """
    Generate finetune datasets from a feature.
    
    Args:
        feature: Feature dictionary
        args: Arguments with overlap, chunk_size, thresholds, etc.
        
    Yields:
        Training data dictionaries
    """
    read_label = feature['bis_label']
    new_feature, meta_data = add_tokens(
        bases=feature['bases'],
        signal_event=feature['signal_event'],
        pred_pos=feature['pred_pos'],
        bis_label=read_label,
        detect_cpg=args.cpg,
        detect_chg=args.chg,
        detect_chh=args.chh,
        detect_m6a=args.m6A
    )
    
    shift, scale = get_norm_params(feature, args.frequency, args.dorado_version)
    total_stride = _get_total_stride(args)
    
    for patch in patch_sequence(
        mode=args.mode,
        bases=new_feature['bases'],
        signal_event=new_feature['signal_event'],
        shift=shift,
        scale=scale,
        meta_data=meta_data,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        total_stride=total_stride
    ):
        label_tokens, weight = [], []
        for x in patch['labels']:
            if x == -1:
                label_tokens.append(tokenizer['[MASK]'])
                weight.append(0)
            elif x <= args.negative_thres:
                label_tokens.append(tokenizer['-'])
                weight.append(weight_bis(x))
            elif x >= args.positive_thres:
                label_tokens.append(tokenizer['+'])
                weight.append(weight_bis(x))
            else:
                label_tokens.append(tokenizer['[MASK]'])
                weight.append(0)
        
        if (np.array(label_tokens) == tokenizer['[MASK]']).all():
            continue
        
        train_data = {
            'signals': patch['signals'],
            'signal_pos': patch['signal_pos'],
            'decoder_input_ids': patch['decoder_input_ids'],
            'patch_pos': patch['patch_pos'],
            'labels': label_tokens,
            'weight': weight,
        }
        yield train_data


def get_pretrain_datasets(feature, args):
    """
    Generate pretrain datasets from a feature.
    
    Args:
        feature: Feature dictionary
        args: Arguments with overlap, chunk_size, etc.
        
    Yields:
        Training data dictionaries
    """
    shift, scale = get_norm_params(feature, args.frequency, args.dorado_version)
    total_stride = _get_total_stride(args)
    
    for patch in patch_sequence(
        mode=args.mode,
        bases=list(feature['bases']),
        signal_event=feature['signal_event'],
        shift=shift,
        scale=scale,
        meta_data=[],
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        total_stride=total_stride
    ):
        train_data = {
            'signals': patch['signals'],
            'signal_pos': patch['signal_pos'],
            'decoder_input_ids': patch['decoder_input_ids']
        }
        yield train_data


def get_datasets(feature, args):
    """
    Generate datasets from a feature based on mode.
    
    Args:
        feature: Feature dictionary
        args: Arguments with mode
        
    Yields:
        Data dictionaries
    """
    if args.mode == 'pretrain':
        yield from get_pretrain_datasets(feature, args)
    elif args.mode in ('finetune', 'calibration'):
        yield from get_finetune_datasets(feature, args)
    elif args.mode == 'inference':
        yield from get_inference_datasets(feature, args)
