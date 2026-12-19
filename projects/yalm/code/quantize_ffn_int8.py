"""Offline symmetric per-output-channel INT8 FFN conversion from FP16 .yalm.

Only W1/W2/W3 change. Other tensors are copied byte-for-byte. Nearest-even,
[-127,127], FP32 scales, all-zero rows use scale=1. No calibration questions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def quantize(weights):
    source = np.asarray(weights, dtype=np.float32)
    if source.ndim != 2 or not np.isfinite(source).all():
        raise ValueError('Expected a finite rank-two FFN matrix')
    maximum = np.max(np.abs(source), axis=1)
    scales = np.where(maximum == 0, np.float32(1), maximum / np.float32(127)).astype(np.float32)
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError('Invalid INT8 scale')
    packed = np.clip(np.rint(source / scales[:, None]), -127, 127).astype(np.int8)
    return packed, scales


def convert(source, output, manifest):
    if output.exists() or manifest.exists():
        raise FileExistsError('Use new output and manifest paths')
    if source.resolve() == output.resolve():
        raise ValueError('Source must not be overwritten')
    tensors, changed, unchanged = {}, [], {}
    with safe_open(str(source), framework='numpy') as model:
        metadata = dict(model.metadata())
        if metadata.get('dtype') != 'fp16' or metadata.get('ffn_quantization', 'none') != 'none':
            raise ValueError('Expected an unquantized FP16 source')
        if metadata.get('act_type') != 'silu' or int(metadata.get('n_experts', 0)):
            raise ValueError('Only dense SILU FFNs are supported')
        for name in model.keys():
            tensor = model.get_tensor(name)
            if re.fullmatch(r'model\.layers\.\d+\.mlp\.w[123]\.weight', name):
                if tensor.dtype != np.float16:
                    raise ValueError('Expected FP16 FFN weights')
                packed, scale = quantize(tensor)
                tensors[name] = packed
                tensors[name.replace('.weight', '.scale')] = scale
                restored = packed.astype(np.float32) * scale[:, None]
                changed.append({'name': name, 'shape': list(tensor.shape),
                    'source_bytes': tensor.nbytes, 'quantized_bytes': packed.nbytes + scale.nbytes,
                    'max_abs_weight_error': float(np.max(np.abs(restored - tensor.astype(np.float32)))),
                    'rmse_weight_error': float(np.sqrt(np.mean((restored - tensor.astype(np.float32)) ** 2, dtype=np.float64)))})
            else:
                tensors[name] = tensor
                unchanged[name] = hashlib.sha256(tensor.tobytes()).hexdigest()
        if len(changed) != int(metadata['n_layers']) * 3:
            raise ValueError('Incomplete FFN matrix set')
    metadata['ffn_quantization'] = 'int8-per-output-channel-v1'
    metadata['ffn_source_sha256'] = sha256(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output), metadata=metadata)
    with safe_open(str(output), framework='numpy') as model:
        for name, digest in unchanged.items():
            if hashlib.sha256(model.get_tensor(name).tobytes()).hexdigest() != digest:
                raise ValueError('Non-FFN tensor changed: ' + name)
    report = {'format': metadata['ffn_quantization'], 'source': str(source),
        'source_sha256': metadata['ffn_source_sha256'], 'output': str(output),
        'output_sha256': sha256(output), 'source_file_bytes': source.stat().st_size,
        'output_file_bytes': output.stat().st_size, 'matrices': changed,
        'non_ffn_tensors_byte_identical': True, 'unchanged_tensor_sha256': unchanged,
        'automatic_adoption': False}
    manifest.write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    report = convert(args.source, args.output, args.manifest)
    print(json.dumps({k: report[k] for k in ('format', 'source_file_bytes', 'output_file_bytes',
        'non_ffn_tensors_byte_identical', 'output_sha256')}), flush=True)


if __name__ == '__main__':
    main()
