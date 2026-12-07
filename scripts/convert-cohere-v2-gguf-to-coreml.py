# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["coremltools==9.0", "gguf>=0.17", "numpy>=1.26", "scikit-learn"]
# ///
"""Export a Cohere Transcribe 2 encoder from transcribe.cpp GGUF weights.

The graph mirrors src/arch/cohere_v2/encoder.cpp up to the final RMSNorm. The
output packs three [T, d] tensors along the feature axis: the final-normed
encoder output, then the outputs of the blocks the CTC and word boundary heads
read. enc_dec_proj and both heads stay in ggml.

RMSNorm runs as LayerNorm over [x, -x] (zero mean, so the variance is
mean(x^2)): the ANE's LayerNorm keeps its statistics in range where an FP16
mean of squares overflows.

The layers are split into chained programs (a Core ML pipeline) when the FP16
weights are too large for one ANE program. --extra-frames adds smaller
fixed-shape functions to one int8 or palettized program (macOS 15).
"""

import argparse
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

import coremltools as ct
import gguf
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.optimize.coreml import (
    OpLinearQuantizerConfig,
    OpPalettizerConfig,
    OptimizationConfig,
    linear_quantize_weights,
    palettize_weights,
)

STAGE_BYTES = 320_000_000
# The 2B residual stream passes 6900 by block 24, past where fp16 RMSNorm's mean of x^2 overflows.
RESIDUAL_SCALE = 64.0


def convert_functions(source, output, frames, bits, int8):
    desc = ct.utils.MultiFunctionDescriptor()
    names = []
    with tempfile.TemporaryDirectory() as tmp:
        for n in frames:
            path = Path(tmp) / f"{n}.mlpackage"
            convert(source, path, n, 1, bits, int8)
            name = f"frames_{n}" if names else "main"
            desc.add_function(
                str(path), src_function_name="main", target_function_name=name
            )
            names.append(name)
        metadata = dict(
            ct.models.MLModel(
                str(Path(tmp) / f"{frames[0]}.mlpackage"), skip_model_load=True
            ).user_defined_metadata
        )
        desc.default_function_name = "main"
        combined = Path(tmp) / "combined.mlpackage"
        ct.utils.save_multifunction(desc, str(combined))
        model = ct.models.MLModel(str(combined), skip_model_load=True)
        model.user_defined_metadata.update(metadata)
        model.user_defined_metadata["transcribe.functions"] = ",".join(names[1:])
        if output.exists():
            shutil.rmtree(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(output))
    print("Saved", output, flush=True)


def convert(source, output, max_frames, stages, bits, int8, variant=None):
    r = gguf.GGUFReader(str(source))
    if r.fields["general.architecture"].contents() != "cohere_v2":
        raise ValueError("Expected a transcribe.cpp cohere_v2 GGUF")
    prefix = "stt.cohere_v2.encoder."
    meta = {
        k: f.contents()
        for k, f in r.fields.items()
        if k.startswith(("stt.cohere_v2.", "stt.variant"))
    }
    d = int(meta[prefix + "d_model"])
    heads = int(meta[prefix + "n_heads"])
    hd = int(meta[prefix + "head_dim"])
    layers = int(meta[prefix + "n_layers"])
    mels = int(meta[prefix + "num_mel_bins"])
    channels = int(meta[prefix + "subsampling_channels"])
    kernel = int(meta[prefix + "conv_kernel"])
    theta = float(meta[prefix + "rope_theta"])
    ffn_scale = float(meta[prefix + "ffn_residual_scale"])
    bn_eps = float(meta[prefix + "conv_bn_eps_f64"])
    eps = float(meta[prefix + "rms_norm_eps_f64"])
    taps = [
        int(meta["stt.cohere_v2.ts.ctc.layer"]),
        int(meta["stt.cohere_v2.ts.boundary.layer"]),
    ]
    if (
        int(meta[prefix + "subsampling_factor"]) != 8
        or int(meta[prefix + "subsampling_kernel"]) != 3
        or int(meta[prefix + "subsampling_stride"]) != 2
        or meta[prefix + "rope_style"] != "neox"
        or not meta[prefix + "qk_norm"]
        or heads * hd != d
    ):
        raise ValueError("Unexpected encoder configuration")
    T = (max_frames + 7) // 8
    weights = {t.name: t for t in r.tensors if t.name.startswith("enc.")}

    def w(name):
        t = weights[name]
        return np.ascontiguousarray(
            gguf.dequantize(t.data, t.tensor_type).reshape(
                tuple(int(v) for v in t.shape[::-1])
            ),
            dtype=np.float32,
        )

    def lin(x, name, bias=True, scale=1.0):
        args = {"x": x, "weight": w(name + ".weight") * np.float32(scale)}
        if bias and name + ".bias" in weights:
            args["bias"] = w(name + ".bias") * np.float32(scale)
        return mb.linear(**args)

    def rms(x, gamma, epsilon=eps / RESIDUAL_SCALE**2):
        n = gamma.shape[0]
        y = mb.layer_norm(
            x=mb.concat(values=[x, mb.mul(x=x, y=np.float32(-1))], axis=-1),
            axes=[-1],
            epsilon=epsilon,
        )
        rank = len(x.shape)
        y = mb.slice_by_index(x=y, begin=[0] * rank, end=list(x.shape[:-1]) + [n])
        return mb.mul(x=y, y=gamma)

    def silu(x):
        return mb.mul(x=x, y=mb.sigmoid(x=x))

    def conv(x, name, strides, pad, groups=1):
        return mb.conv(
            x=x,
            weight=w(name + ".weight"),
            bias=w(name + ".bias"),
            strides=strides,
            pad_type="custom",
            pad=pad,
            groups=groups,
        )

    inv = 1.0 / theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd)
    freqs = np.arange(T, dtype=np.float64)[:, None] * inv[None, :]
    emb = np.concatenate([freqs, freqs], axis=1)
    cos = np.cos(emb).astype(np.float32).reshape(1, T, 1, hd)
    sin = np.sin(emb).astype(np.float32).reshape(1, T, 1, hd)

    def rope(x):
        x1 = mb.slice_by_index(x=x, begin=[0, 0, 0, 0], end=[1, T, heads, hd // 2])
        x2 = mb.slice_by_index(x=x, begin=[0, 0, 0, hd // 2], end=[1, T, heads, hd])
        rot = mb.concat(values=[mb.mul(x=x2, y=np.float32(-1)), x1], axis=-1)
        return mb.add(x=mb.mul(x=x, y=cos), y=mb.mul(x=rot, y=sin))

    def halve(length):
        return mb.floor_div(
            x=mb.add(x=length, y=np.array([1], np.int32)), y=np.array([2], np.int32)
        )

    def time_mask(x, length):
        mask = mb.less(x=np.arange(x.shape[2], dtype=np.int32), y=length)
        return mb.mul(
            x=x,
            y=mb.reshape(x=mb.cast(x=mask, dtype="fp32"), shape=[1, 1, x.shape[2], 1]),
        )

    def subsample(logmel, length):
        x = mb.expand_dims(
            x=mb.transpose(x=logmel, perm=[0, 2, 1]), axes=[1]
        )  # [1, 1, T, F]
        x = conv(x, "enc.pre_encode.conv.0", [2, 2], [1, 1, 1, 1])
        length = halve(length)
        x = silu(time_mask(x, length))
        for dw, pw in [(2, 3), (5, 6)]:
            x = conv(
                x, f"enc.pre_encode.conv.{dw}", [2, 2], [1, 1, 1, 1], groups=channels
            )
            length = halve(length)
            x = time_mask(x, length)
            x = conv(x, f"enc.pre_encode.conv.{pw}", [1, 1], [0, 0, 0, 0])
            x = silu(time_mask(x, length))
        x = mb.reshape(
            x=mb.transpose(x=x, perm=[0, 2, 1, 3]), shape=[1, T, channels * x.shape[3]]
        )
        return lin(x, "enc.pre_encode.out", scale=1 / RESIDUAL_SCALE), length

    def ffn(h, name):
        g = lin(h, name + ".gate_proj")
        u = lin(h, name + ".up_proj")
        return lin(
            mb.mul(x=silu(g), y=u),
            name + ".down_proj",
            scale=ffn_scale / RESIDUAL_SCALE,
        )

    def blocks(x, length, layer_range, keep):
        valid = mb.less(x=np.arange(T, dtype=np.int32), y=length)
        key_mask = mb.reshape(
            x=mb.select(
                cond=valid, a=np.zeros(T, np.float32), b=np.full(T, -10000, np.float32)
            ),
            shape=[1, 1, 1, T],
        )
        frame_mask = mb.reshape(x=mb.cast(x=valid, dtype="fp32"), shape=[1, 1, T])
        taps_out = {}
        for i in layer_range:
            n = f"enc.blocks.{i}"
            x = mb.add(x=x, y=ffn(rms(x, w(n + ".norm_ff1.weight")), n + ".ff1"))
            h = rms(x, w(n + ".norm_attn.weight"))
            q, k, v = [
                mb.reshape(
                    x=lin(h, f"{n}.attn.linear_{p}", bias=False),
                    shape=[1, T, heads, hd],
                )
                for p in "qkv"
            ]
            q = rope(rms(q, w(n + ".attn.q_norm.weight"), eps))
            k = rope(rms(k, w(n + ".attn.k_norm.weight"), eps))
            q, k, v = [mb.transpose(x=t, perm=[0, 2, 1, 3]) for t in (q, k, v)]
            scores = mb.add(
                x=mb.mul(
                    x=mb.matmul(x=q, y=k, transpose_y=True), y=np.float32(hd**-0.5)
                ),
                y=key_mask,
            )
            o = mb.matmul(x=mb.softmax(x=scores, axis=-1), y=v)
            o = mb.reshape(x=mb.transpose(x=o, perm=[0, 2, 1, 3]), shape=[1, T, d])
            x = mb.add(x=x, y=lin(o, n + ".attn.linear_out", scale=1 / RESIDUAL_SCALE))
            c = lin(rms(x, w(n + ".norm_conv.weight")), n + ".conv.pointwise1")
            a, b = mb.split(x=c, num_splits=2, axis=-1)
            c = mb.transpose(
                x=mb.mul(x=a, y=mb.sigmoid(x=b)), perm=[0, 2, 1]
            )  # [1, d, T]
            c = mb.mul(x=c, y=frame_mask)
            dw = w(n + ".conv.depthwise.weight").reshape(d, 1, kernel)
            pad = (kernel - 1) // 2
            c = mb.conv(
                x=c,
                weight=dw,
                bias=w(n + ".conv.depthwise.bias"),
                strides=[1],
                pad_type="custom",
                pad=[pad, pad],
                groups=d,
            )
            scale = w(n + ".conv.bn.weight") / np.sqrt(
                w(n + ".conv.bn.running_var") + np.float32(bn_eps)
            )
            shift = w(n + ".conv.bn.bias") - w(n + ".conv.bn.running_mean") * scale
            c = silu(
                mb.add(
                    x=mb.mul(x=c, y=scale.reshape(1, d, 1)), y=shift.reshape(1, d, 1)
                )
            )
            c = lin(
                mb.transpose(x=c, perm=[0, 2, 1]),
                n + ".conv.pointwise2",
                scale=1 / RESIDUAL_SCALE,
            )
            x = mb.add(x=x, y=c)
            x = mb.add(x=x, y=ffn(rms(x, w(n + ".norm_ff2.weight")), n + ".ff2"))
            if i in keep:
                taps_out[i] = x
        return x, taps_out

    def build_stage(first, last, layer_range, carried):
        specs = [
            mb.TensorSpec(shape=(1, mels, max_frames))
            if first
            else mb.TensorSpec(shape=(1, T, d), dtype=types.fp16)
        ]
        specs += [mb.TensorSpec(shape=(1, T, d), dtype=types.fp16) for _ in carried]
        specs.append(mb.TensorSpec(shape=(1,), dtype=types.int32))

        def body(x, extra, mel_length):
            if first:
                x, length = subsample(x, mel_length)
            else:
                x = mb.cast(x=x, dtype="fp32")
                length = halve(halve(halve(mel_length)))
            tapped = {i: mb.cast(x=t, dtype="fp32") for i, t in zip(carried, extra)}
            x, new = blocks(x, length, layer_range, taps)
            tapped.update(new)
            if last:
                fin = rms(x, w("enc.final_norm.weight"))
                up = [mb.mul(x=tapped[i], y=np.float32(RESIDUAL_SCALE)) for i in taps]
                out = mb.concat(values=[fin, *up], axis=-1)
                return mb.identity(x=mb.cast(x=out, dtype="fp32"), name="output")
            outs = [mb.identity(x=mb.cast(x=x, dtype="fp16"), name="hidden")]
            for i in sorted(tapped):
                outs.append(
                    mb.identity(x=mb.cast(x=tapped[i], dtype="fp16"), name=f"tap_{i}")
                )
            return tuple(outs)

        # mb.program reads the argument names, so each tap count gets its own signature.
        decorate = mb.program(input_specs=specs, opset_version=ct.target.macOS13)
        if len(carried) == 0:
            return decorate(lambda x, mel_length: body(x, [], mel_length))
        if len(carried) == 1:
            return decorate(lambda x, tap_a, mel_length: body(x, [tap_a], mel_length))
        return decorate(
            lambda x, tap_a, tap_b, mel_length: body(x, [tap_a, tap_b], mel_length)
        )

    if stages <= 0:
        per_block = 2 * (3 * d * int(meta[prefix + "d_ff"]) * 2 + 7 * d * d)
        total = per_block * layers // (2 if (bits or int8) else 1)
        stages = max(1, -(-total // (STAGE_BYTES * (2 if (bits or int8) else 1))))
    bounds = [round(layers * s / stages) for s in range(stages + 1)]
    models = []
    for s in range(stages):
        first, last = s == 0, s == stages - 1
        carried = [i for i in taps if i < bounds[s]]
        program = build_stage(first, last, range(bounds[s], bounds[s + 1]), carried)
        new_taps = sorted(
            set(carried) | {i for i in taps if bounds[s] <= i < bounds[s + 1]}
        )
        prog_inputs = list(program.functions["main"].inputs.keys())
        inputs = [
            ct.TensorType(
                name=prog_inputs[0], dtype=np.float32 if first else np.float16
            ),
            *[ct.TensorType(name=n, dtype=np.float16) for n in prog_inputs[1:-1]],
            ct.TensorType(name=prog_inputs[-1], dtype=np.int32),
        ]
        out_names = ["output"] if last else ["hidden"] + [f"tap_{i}" for i in new_taps]
        model = ct.convert(
            program,
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.macOS13,
            compute_precision=ct.precision.FLOAT16,
            inputs=inputs,
            outputs=[
                ct.TensorType(name=o, dtype=np.float32 if last else np.float16)
                for o in out_names
            ],
            skip_model_load=True,
        )
        if int8:
            config = OpLinearQuantizerConfig(
                mode="linear_symmetric", dtype="int8", granularity="per_channel"
            )
            model = linear_quantize_weights(
                model, OptimizationConfig(global_config=config)
            )
        elif bits:
            model = palettize_weights(
                model,
                OptimizationConfig(
                    global_config=OpPalettizerConfig(mode="kmeans", nbits=bits)
                ),
            )
        spec = model.get_spec()
        rename = {
            prog_inputs[0]: f"hidden_{s - 1}" if s else "logmel_data",
            prog_inputs[-1]: "mel_length",
        }
        for n, i in zip(prog_inputs[1:-1], carried):
            rename[n] = f"tap_{i}_{s - 1}"
        if not last:
            rename["hidden"] = f"hidden_{s}"
            for i in new_taps:
                rename[f"tap_{i}"] = f"tap_{i}_{s}"
        for old, new in rename.items():
            if old != new:
                ct.utils.rename_feature(spec, old, new)
        models.append(
            ct.models.MLModel(spec, weights_dir=model.weights_dir, skip_model_load=True)
        )
        print(f"Built stage {s + 1}/{stages}", flush=True)
    model = models[0] if stages == 1 else ct.utils.make_pipeline(*models)
    model.user_defined_metadata["transcribe.variant"] = variant or str(
        meta["stt.variant"]
    )
    with source.open("rb") as f:
        model.user_defined_metadata["transcribe.gguf.sha256"] = hashlib.file_digest(
            f, "sha256"
        ).hexdigest()
    model.user_defined_metadata["transcribe.gguf.filename"] = source.name
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output))
    print("Saved", output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=3504,
        help="Mel-frame capacity; 3504 holds a 35 s piece",
    )
    parser.add_argument(
        "--stages",
        type=int,
        default=0,
        help="Chained Core ML programs (default: by encoder size)",
    )
    parser.add_argument("--palettize-bits", type=int, default=0, choices=[0, 4, 6, 8])
    parser.add_argument("--int8", action="store_true", help="Per-channel int8 weights")
    parser.add_argument(
        "--extra-frames",
        type=int,
        nargs="*",
        default=[],
        help="Smaller capacities as extra functions",
    )
    parser.add_argument(
        "--compile", action="store_true", help="Compile with Xcode's coremlcompiler"
    )
    args = parser.parse_args()
    if args.output.suffix != ".mlpackage":
        parser.error("--output must end in .mlpackage")
    if args.int8 and args.palettize_bits:
        parser.error("--int8 and --palettize-bits are exclusive")
    if args.extra_frames:
        if not (args.int8 or args.palettize_bits) or args.stages > 1:
            parser.error("--extra-frames needs one --int8 or --palettize-bits program")
        frames = [args.max_frames, *sorted(set(args.extra_frames), reverse=True)]
        convert_functions(
            args.gguf, args.output, frames, args.palettize_bits, args.int8
        )
    else:
        convert(
            args.gguf,
            args.output,
            args.max_frames,
            args.stages,
            args.palettize_bits,
            args.int8,
        )
    if args.compile:
        subprocess.run(
            [
                "xcrun",
                "coremlcompiler",
                "compile",
                str(args.output),
                str(args.output.parent),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
