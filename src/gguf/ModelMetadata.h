#pragma once
// Port of the scanner.metadata_* classification functions.

#include "core/PyCompat.h"

#include <map>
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
bool supportsThinking(const Json &md, const std::string &filename = {});
bool supportsToolUse(const Json &md, const std::string &filename = {});

bool isDrafterArch(const std::string &lowerArch); // arch in _DRAFTER_ARCHS
bool isRecurrentArch(const std::string &lowerArch); // arch in _RECURRENT_ARCHS
std::string architectureOf(const Json &md);       // str(md.get("general.architecture","") or "")

} // namespace autotuner::gguf
