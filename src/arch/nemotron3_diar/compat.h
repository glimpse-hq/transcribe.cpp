// arch/nemotron3_diar/compat.h - loads GGUFs converted from the HF
// Transformers checkpoint before this port adopted the NeMo tensor names
// (Glimpse's published nemotron-3-diarization files). Those store separate
// q/k/v and one Linear per upsampler tap, and no frontend buffers.

#pragma once

#include "weights.h"

struct ggml_backend;
struct ggml_backend_buffer;

namespace transcribe::nemotron3_diar {

bool is_transformers_layout(const gguf_context * gguf);

transcribe_status read_transformers_hparams(const gguf_context * gguf, Nemotron3DiarHParams & hp);

// Fill `w` from the older names. The fused qkv and the upsampler kernel have
// no counterpart in the file, so they get storage of their own in *out_ctx /
// *out_buffer; q/k/v in ctx_meta become views into the fused tensors and must
// be allocated after this call.
transcribe_status build_transformers_weights(ggml_context *               ctx_meta,
                                             const Nemotron3DiarHParams & hp,
                                             ggml_backend *               backend,
                                             Nemotron3DiarWeights &       w,
                                             ggml_context **              out_ctx,
                                             ggml_backend_buffer **       out_buffer);

// Interleave the three tap matrices into w.upsample_w once ctx_meta holds data.
transcribe_status fill_transformers_upsample(ggml_context * ctx_meta, Nemotron3DiarWeights & w);

}  // namespace transcribe::nemotron3_diar
