#pragma once
// Port of the scanner.metadata_* classification functions.

#include "core/PyCompat.h"

#include <map>
#include <optional>
#include <string>

namespace autotuner::gguf {

bool isStandaloneDrafter(const Json &md);        // metadata_is_standalone_drafter
bool isMtpOnlyHead(const Json &md);              // metadata_is_mtp_only_head
bool isDrafterFile(const Json &md);              // metadata_is_drafter_file
bool hasEmbeddedMtp(const Json &md);             // metadata_has_embedded_mtp
long long layerCount(const Json &md);            // metadata_layer_count
long long nativeContext(const Json &md);         // metadata_native_context
// metadata_sampling: ordered field -> value (top_k returned as float(int)).
std::map<std::string, double> sampling(const Json &md);
bool supportsRopeScale(const Json &md);          // metadata_supports_rope_scale
bool isHybridArchitecture(const Json &md);       // metadata_is_hybrid_architecture
bool isDiffusionArchitecture(const Json &md);    // metadata_is_diffusion_architecture
long long attentionLayerCount(const Json &md);   // metadata_attention_layer_count

// Load-time-expanded looped architectures (inkling2_loop, 5.7.2).
struct LoopParams {
    long long nPhys = 0, coreStart = 0, coreEnd = 0, nPasses = 0;
};
std::optional<LoopParams> loopParams(const Json &md);   // metadata_loop_params
long long effectiveLayerCount(const Json &md);          // metadata_effective_layer_count
Json expandLoopArray(const Json &md, const Json &values); // metadata_expand_loop_array (values: array)
bool isAllSlidingWindow(const Json &md);                // metadata_is_all_sliding_window
bool supportsThinking(const Json &md, const std::string &filename = {});
bool supportsToolUse(const Json &md, const std::string &filename = {});

// 5.7.6: a GGUF holding only the external per_layer_token_embd.weight table
// (metadata_is_ple_only_shard, llama_model_loader is_ple_only, PR #31185).
bool isPleOnlyShard(const Json &md);
// 5.7.6: _model_declares_read_lazy_table (TENSOR_READ_LAZY archs, PLE/engram keys).
bool declaresReadLazyTable(const Json &md);

// 5.7.8: shape the model expects for per_layer_token_embd.weight
// (_expected_ple_tensor_spec, llama.cpp qwen4exp.cpp). `exactRows` is set when
// the model embeds its own table; otherwise converter padding is allowed.
struct PleTensorSpec {
    long long headDim = 0;
    long long rows = 0;
    bool exactRows = false;
};
std::optional<PleTensorSpec> expectedPleTensorSpec(const Json &md);
bool pleDimsCompatible(const PleTensorSpec &expected, long long dim0, long long rows); // _ple_dims_compatible
// __ple_tensor_dims__ as (dim0, rows); nullopt when absent or malformed.
std::optional<std::pair<long long, long long>> pleTensorDims(const Json &md);

// 5.7.9: a llama.cpp LoRA adapter GGUF (metadata_is_lora_adapter); control
// vectors and models are not adapters.
bool isLoraAdapter(const Json &md);

bool isDrafterArch(const std::string &lowerArch); // arch in _DRAFTER_ARCHS
bool isRecurrentArch(const std::string &lowerArch); // arch in _RECURRENT_ARCHS
std::string architectureOf(const Json &md);       // str(md.get("general.architecture","") or "")

} // namespace autotuner::gguf
