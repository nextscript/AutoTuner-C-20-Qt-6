"""Generate parity fixtures and golden outputs from the *Python* reference.

Development-time tool only: the native product never runs Python. This script
writes small synthetic GGUF files to ``tests/fixtures/gguf`` and records what
the unmodified Python modules (scanner.py, settings_loader.py, localization.py,
theme_manager.py) return for them. ``test_parity`` then checks that the C++
port produces identical results.

Usage (from the repository root):
    python tests/parity/generate_golden.py
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent.parent
REPO = python_repo()
FIXTURES = NATIVE / "tests" / "fixtures"
MODELS = FIXTURES / "gguf"
EXTRA = FIXTURES / "gguf-extra"
SIDECAR = FIXTURES / "gguf-sidecar"
GOLDEN = FIXTURES / "golden"

os.environ["AUTOTUNER_METADATA_CACHE"] = "off"
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(REPO))

import scanner  # noqa: E402
import settings_loader  # noqa: E402

# ---------------------------------------------------------------------------
# Minimal GGUF v3 writer

U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
_FMT = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i",
        F32: "<f", BOOL: "<?", U64: "<Q", I64: "<q", F64: "<d"}


def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _value(vtype: int, value) -> bytes:
    if vtype in _FMT:
        return struct.pack(_FMT[vtype], value)
    if vtype == STR:
        return _s(value)
    if vtype == ARR:
        etype, items = value
        out = struct.pack("<I", etype) + struct.pack("<Q", len(items))
        for item in items:
            out += _value(etype, item)
        return out
    raise ValueError(vtype)


def write_gguf(path: Path, kv, tensors=(), data_sizes=None, version=3, alignment=32,
               truncate_at=None):
    """kv: list of (key, type, value); tensors: list of (name, ggml_type, size[, dims])."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = b"GGUF" + struct.pack("<I", version)
    body += struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kv))
    for key, vtype, value in kv:
        body += _s(key) + struct.pack("<I", vtype) + _value(vtype, value)
    offset = 0
    for name, ggml_type, size, *rest in tensors:
        dims = rest[0] if rest else [max(1, size)]
        body += _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        body += struct.pack("<I", ggml_type) + struct.pack("<Q", offset)
        offset += size
    pad = (-len(body)) % alignment
    body += b"\0" * pad + b"\0" * offset
    if truncate_at is not None:
        body = body[:truncate_at]
    path.write_bytes(body)


def arch_kv(arch, blocks, ctx=4096, extra=()):
    return [("general.architecture", STR, arch), (f"{arch}.block_count", U32, blocks),
            (f"{arch}.context_length", U32, ctx), *extra]


def blk_tensors(n, extra=()):
    tensors = [("token_embd.weight", 1, 64)]
    for i in range(n):
        tensors.append((f"blk.{i}.attn_q.weight", 1, 32))
    tensors.extend(extra)
    tensors.append(("output.weight", 1, 64))
    return tensors


def build_fixtures():
    if MODELS.exists():
        shutil.rmtree(MODELS)
    m = MODELS
    tool_tpl = "{%- if tools %}<tool_call>{% endif %}"
    think_tpl = "<think>{{ messages }}</think>"

    write_gguf(m / "plain" / "Llama-3-8B-Instruct-Q4_K_M.gguf",
               arch_kv("llama", 4, 8192, [("tokenizer.chat_template", STR, tool_tpl),
                                          ("general.sampling.temp", F32, 0.6),
                                          ("general.sampling.top_k", I32, 20)]),
               blk_tensors(4))
    # Vision family with three projector precisions + a hybrid recurrent list.
    write_gguf(m / "vision" / "Qwen3.6-27B-Q4_K_M.gguf",
               arch_kv("qwen35", 8, 262144, [
                   ("qwen35.attention.recurrent_layers", ARR, (BOOL, [True, True, True, False] * 2)),
                   ("tokenizer.chat_template", STR, think_tpl + tool_tpl),
                   ("general.sampling.top_p", F32, 0.95),
                   ("general.sampling.min_p", F64, 0.0)]),
               blk_tensors(8))
    for prec in ("F16", "BF16", "f32"):
        write_gguf(m / "vision" / f"mmproj-Qwen3.6-27B-{prec}.gguf",
                   [("general.architecture", STR, "clip")])
    write_gguf(m / "vision" / "mmproj-Other-Model-F16.gguf", [("general.architecture", STR, "clip")])
    # MXFP4 pair (projector base longer than model base).
    write_gguf(m / "mxfp4" / "qwen3.6-35b-a3b-mxfp4_moe.gguf", arch_kv("qwen35moe", 4), blk_tensors(4))
    write_gguf(m / "mxfp4" / "qwen3.6-35b-a3b-mxfp4-moe-mmproj-f16.gguf", [("general.architecture", STR, "clip")])
    # 5.7.1: unrenamed Unsloth projectors pair through general.name; size labels must agree.
    write_gguf(m / "qwen4" / "Qwen4-35B-A3B-UD-Q6_K_XL.gguf",
               arch_kv("qwen4exp", 4, 1048576, [("general.name", STR, "Qwen4-35B-A3B")]), blk_tensors(4))
    write_gguf(m / "qwen4" / "Qwen4-9B-Q4_K_M.gguf", arch_kv("qwen4exp", 4), blk_tensors(4))
    write_gguf(m / "qwen4" / "mmproj-F32.gguf", [("general.architecture", STR, "clip"),
                                                ("general.name", STR, "Qwen4-35B-A3B")])
    write_gguf(m / "qwen4" / "mmproj-BF16.gguf", [("general.architecture", STR, "clip"),
                                                 ("general.name", STR, "Qwen4")])
    write_gguf(m / "qwen4" / "mmproj-F16.gguf", [("general.architecture", STR, "clip"),
                                                ("general.name", STR, "Qwen4-35B")])
    write_gguf(m / "qwen4" / "mmproj-Q8_0.gguf", [("general.architecture", STR, "clip")])
    write_gguf(m / "qwen4" / "mmproj-Qwen4-9B-F16.gguf", [("general.architecture", STR, "clip")])
    write_gguf(m / "renamed" / "my-model-Q4_K_M.gguf",
               arch_kv("qwen4exp", 4, 0, [("general.name", STR, "Qwen4-35B-A3B-Instruct")]), blk_tensors(4))
    write_gguf(m / "renamed" / "mmproj-f32.gguf", [("general.architecture", STR, "clip"),
                                                  ("general.name", STR, "Qwen4-35B-A3B")])
    # .mmproj extension projector.
    write_gguf(m / "audio" / "LFM2.5-Audio-1.5B-Q8_0.gguf", arch_kv("lfm2", 6), blk_tensors(6))
    write_gguf(m / "audio" / "LFM2.5-Audio-1.5B-f32.mmproj", [("general.architecture", STR, "clip")])
    # Gemma 4 QAT targets + standalone MTP drafter + arch-only drafter.
    gemma_kv = [("gemma4.attention.sliding_window", U32, 512),
                ("gemma4.attention.sliding_window_pattern", ARR, (BOOL, [True, True, True, True, True, False])),
                ("tokenizer.chat_template", STR, "<start_of_turn>")]
    write_gguf(m / "gemma" / "gemma-4-12B-it-qat-UD-Q4_K_XL.gguf", arch_kv("gemma4", 6, 131072, gemma_kv),
               blk_tensors(6))
    write_gguf(m / "gemma" / "gemma-4-12b-it-qat-q4_0.gguf", arch_kv("gemma4", 6, 131072, gemma_kv),
               blk_tensors(6))
    write_gguf(m / "gemma" / "mtp-gemma-4-12B-it-qat-UD.gguf",
               arch_kv("gemma4-assistant", 4, extra=[("gemma4-assistant.nextn_predict_layers", U32, 1)]),
               blk_tensors(4))
    write_gguf(m / "gemma" / "gemma-4-12B-helper-head.gguf", arch_kv("eagle3", 1), blk_tensors(1))
    # Embedded MTP (nextn tensors) and stripped MTP (key kept, tensors gone).
    write_gguf(m / "mtp" / "Qwen3.6-27B-MTP-Q4_K_M.gguf",
               arch_kv("qwen35", 4, extra=[("qwen35.nextn_predict_layers", U32, 1)]),
               blk_tensors(4, [("blk.4.nextn.eh_proj.weight", 1, 32)]))
    write_gguf(m / "mtp" / "Qwen3.6-27B-UD-Q3_K_XL.gguf",
               arch_kv("qwen35", 4, extra=[("qwen35.nextn_predict_layers", U32, 1)]),
               blk_tensors(4))
    # MTP-only head with the target's architecture (blk.4 only).
    write_gguf(m / "mtp" / "Escha-Qwen3.8-27B-headQ4.gguf",
               arch_kv("qwen35", 5, extra=[("qwen35.nextn_predict_layers", U32, 1)]),
               [("blk.4.nextn.eh_proj.weight", 1, 32), ("output_norm.weight", 1, 16)])
    # Split GGUF: nextn declared on shard 1, nextn block lives in shard 2.
    split_kv = arch_kv("qwen35moe", 4, extra=[("qwen35moe.nextn_predict_layers", U32, 1),
                                              ("split.count", U16, 2)])
    write_gguf(m / "split" / "Big-Model-Q4_K_M-00001-of-00002.gguf", split_kv,
               [("token_embd.weight", 1, 64), ("blk.0.attn_q.weight", 1, 32), ("blk.1.attn_q.weight", 1, 32)])
    write_gguf(m / "split" / "Big-Model-Q4_K_M-00002-of-00002.gguf", split_kv,
               [("blk.2.attn_q.weight", 1, 32), ("blk.3.attn_q.weight", 1, 32),
                ("blk.4.nextn.eh_proj.weight", 1, 32)])
    # MoE expert span accounting.
    moe = [("token_embd.weight", 1, 128)]
    for i in range(3):
        moe += [(f"blk.{i}.attn_q.weight", 1, 32), (f"blk.{i}.ffn_gate_exps.weight", 1, 96),
                (f"blk.{i}.ffn_down_exps.weight", 1, 64)]
    write_gguf(m / "moe" / "Mixtral-Tiny-Q4_K_M.gguf", arch_kv("llama", 3), moe)
    # Diffusion, DFlash/LiLiCorr, DSpark markers, Laguna default SWA period.
    write_gguf(m / "diffusion" / "LLaDA-8B-Q4_K_M.gguf", arch_kv("llada", 4), blk_tensors(4))
    write_gguf(m / "dflash" / "Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf", arch_kv("nemotron_h", 8), blk_tensors(8))
    write_gguf(m / "dflash" / "lilicorr-Nemotron-3-Nano-30B-A3B.gguf",
               arch_kv("dflash", 5, extra=[("lilicorr.candidate_topk", U32, 4)]), blk_tensors(8))
    write_gguf(m / "dflash" / "dflash-Nemotron-3.5-Bolt-74B-A9B.gguf", arch_kv("dflash", 2),
               blk_tensors(2, [("markov_w1.weight", 1, 16)]))
    write_gguf(m / "laguna" / "Laguna-XS-Q8_0.gguf",
               arch_kv("laguna", 8, extra=[("laguna.attention.sliding_window", U32, 512)]), blk_tensors(8))
    # Big arrays (>256 elements are skipped -> None) and nested arrays.
    write_gguf(m / "arrays" / "Vocab-Model-F16.gguf",
               arch_kv("llama", 2, extra=[
                   ("tokenizer.ggml.tokens", ARR, (STR, [f"tok{i}" for i in range(300)])),
                   ("tokenizer.ggml.scores", ARR, (F32, [0.5] * 300)),
                   ("custom.small", ARR, (I32, [1, -2, 3])),
                   ("custom.nested", ARR, (ARR, [(U8, [1, 2]), (U8, [3])])),
                   ("custom.u64", U64, 2**63 + 5),
                   ("custom.i8", I8, -7),
                   ("custom.utf8", STR, "Grüße ✓")]),
               blk_tensors(2))
    # Broken inputs.
    (m / "broken").mkdir(parents=True, exist_ok=True)
    (m / "broken" / "not-a-gguf.gguf").write_bytes(b"NOTGGUF" + b"\0" * 64)
    write_gguf(m / "broken" / "Truncated-Q4_K_M.gguf", arch_kv("llama", 4), blk_tensors(4), truncate_at=60)
    write_gguf(m / "broken" / "Tensors-Cut-Q4_K_M.gguf", arch_kv("llama", 4), blk_tensors(4))
    raw = (m / "broken" / "Tensors-Cut-Q4_K_M.gguf").read_bytes()
    (m / "broken" / "Tensors-Cut-Q4_K_M.gguf").write_bytes(raw[: len(raw) - 400])
    write_gguf(m / "broken" / "Version1-Q4_K_M.gguf", arch_kv("llama", 4), version=1)
    # Assistant sibling drafter with a size label.
    write_gguf(m / "assist" / "Qwen3-32B-Q4_K_M.gguf", arch_kv("qwen3", 4), blk_tensors(4))
    write_gguf(m / "assist" / "Qwen3-32B-Assistant-Q4_K_M.gguf", arch_kv("qwen3", 2), blk_tensors(2))
    write_gguf(m / "assist" / "Qwen3-0.6B-draft-Q8_0.gguf", arch_kv("qwen3", 2), blk_tensors(2))


def build_extra_fixtures():
    """5.7.6 / 5.7.7 fixtures in their own root (gguf-extra), so the model menus
    of the launcher and support transcripts stay unchanged."""
    if EXTRA.exists():
        shutil.rmtree(EXTRA)
    x = EXTRA
    # 5.7.6: external PLE / n-gram table shards (--ple). A split qwen4exp model
    # whose shard 2 is absent pairs the same-folder Q8_0 table before the BF16
    # one in ngram/; a gemma4 single file pairs "-ple-bf16"; a llama model in
    # the same folder pairs nothing; a table with a conflicting size label is
    # skipped.
    ple_table = [("per_layer_token_embd.weight", 8, 4096)]
    write_gguf(x / "ple" / "Qwen4-35B-A3B-IQ3_S-00001-of-00002.gguf",
               arch_kv("qwen4exp", 4, 262144, [("split.count", U16, 2), ("split.no", U16, 0),
                                               ("split.tensors.count", I32, 12),
                                               ("tokenizer.ggml.pre", STR, "qwen4")]),
               blk_tensors(4))
    write_gguf(x / "ple" / "Qwen4-35B-A3B-ngram-Q8_0.gguf", [("split.tensors.count", I32, 12)], ple_table)
    write_gguf(x / "ple" / "ngram" / "Qwen4-35B-A3B-ngram-BF16.gguf", [], [("per_layer_token_embd.weight", 30, 8192)])
    write_gguf(x / "ple" / "Qwen4-9B-ngram-Q8_0.gguf", [], ple_table)
    write_gguf(x / "ple" / "Llama-3-8B-Q4_K_M.gguf", arch_kv("llama", 2), blk_tensors(2))
    write_gguf(x / "ple2" / "Gemma-4-E4B-it-Q4_K_M.gguf",
               arch_kv("gemma4", 2, extra=[("gemma4.embedding_length_per_layer_input", U32, 256)]), blk_tensors(2))
    write_gguf(x / "ple2" / "gemma-4-e4b-it-ple-bf16.gguf", [], ple_table)
    # 5.7.7: Nanbeige 4.3 load-time loops (22 -> 44 KV layers) and a projector
    # with whitespace after the mmproj- prefix.
    write_gguf(x / "nanbeige" / "Nanbeige4.3-3B-BF16.gguf",
               arch_kv("nanbeige", 6, 524288, [("nanbeige.num_loops", U32, 2)]), blk_tensors(6))
    write_gguf(x / "scout" / "Llama-4-Scout-17B-16E-Instruct-Q4_K_M.gguf", arch_kv("llama4", 2), blk_tensors(2))
    write_gguf(x / "scout" / "mmproj- Llama-4-Scout-17B-16E-Instruct-BF16.gguf",
               [("general.architecture", STR, "clip"), ("clip.projector_type", STR, "llama4")])


def build_sidecar_fixtures():
    """5.7.8 shared engram tables and 5.7.9 LoRA adapters (gguf-sidecar)."""
    if SIDECAR.exists():
        shutil.rmtree(SIDECAR)
    x = SIDECAR
    rows = 64

    def table(width, n=rows, ggml_type=8):
        return [("per_layer_token_embd.weight", ggml_type, width * 4, [width, n])]

    def qwen4(extra=(), width=32):
        return arch_kv("qwen4exp", 4, 262144, [
            ("general.name", STR, "Qwen4-35B-A3B"), ("qwen4exp.embedding_length", U32, 128),
            ("qwen4exp.embedding_length_per_layer_input", U32, width),
            ("qwen4exp.vocab_size", U32, rows),
            ("qwen4exp.ple.head_vocab_sizes", ARR, (I32, [40, 20])),
            ("qwen4exp.ple.head_offsets", ARR, (I32, [0, 40])), *extra])

    split = [("split.count", U16, 2), ("split.no", U16, 0), ("split.tensors.count", I32, 12)]
    # Family folder with one shared table for two quant folders.
    fam = x / "family"
    write_gguf(fam / "Qwen4-35B-A3B-engram-Q8_0.gguf", [], table(32))
    write_gguf(fam / "Q3" / "Qwen4-35B-A3B-IQ3_S-00001-of-00002.gguf", qwen4(split), blk_tensors(4))
    write_gguf(fam / "Q4" / "Qwen4-35B-A3B-Q4_K_M.gguf", qwen4(), blk_tensors(4, table(32, ggml_type=20)))
    # engram/ folder with several precisions and a table of another width.
    sub = x / "sub"
    write_gguf(sub / "Qwen4-35B-A3B-IQ2_M-00001-of-00002.gguf", qwen4(split), blk_tensors(4))
    write_gguf(sub / "engram" / "Qwen4-35B-A3B-engram-BF16.gguf", [], table(32, ggml_type=30))
    write_gguf(sub / "engram" / "Qwen4-35B-A3B-engram-IQ4_NL.gguf", [], table(32, ggml_type=20))
    write_gguf(sub / "engram" / "Qwen4-35B-A3B-engram-Q6_K.gguf", [], table(16, ggml_type=14))
    # Orphan shard 2 that holds only the table.
    write_gguf(x / "orphan" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", qwen4(split), blk_tensors(4))
    write_gguf(x / "orphan" / "Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf",
               [("split.count", U16, 2), ("split.no", U16, 1)], table(32))
    # Single file named like a shard although the table is embedded.
    write_gguf(x / "misnamed" / "Qwen4-35B-A3B-Cyber-IQ4_XS-00001-of-00002.gguf", qwen4(),
               blk_tensors(4, table(32, ggml_type=20)))
    write_gguf(x / "misnamed" / "Qwen4-35B-A3B-Cyber-IQ4_XS-00002-of-00002.gguf",
               [("split.count", U16, 2), ("split.no", U16, 1)], table(32))

    # LoRA adapters: rank from a 2-D and a 3-D lora_a tensor, loras/ folder,
    # other architecture, other width, control vector.
    def lora(arch, rank, alpha, width=128, name=None, three=False):
        kv = [("general.type", STR, "adapter"), ("general.architecture", STR, arch),
              ("adapter.type", STR, "lora"), ("adapter.lora.alpha", F32, alpha)]
        if name:
            kv.append(("general.base_model.0.name", STR, name))
        a = [width, rank, 1] if three else [width, rank]
        b = [rank, width, 1] if three else [rank, width]
        return kv, [("blk.0.attn_q.weight.lora_a", 1, 64, a), ("blk.0.attn_q.weight.lora_b", 1, 64, b)]

    lo = x / "lora"
    llama = arch_kv("llama", 4, 8192, [("general.name", STR, "Llama 3 8B Instruct"), ("llama.embedding_length", U32, 128)])
    write_gguf(lo / "Llama-3-8B-Instruct-Q4_K_M.gguf", llama, blk_tensors(4))
    write_gguf(lo / "Llama-3-8B-Instruct-story-lora-F16.gguf", *lora("llama", 16, 32.0, name="Llama 3 8B Instruct"))
    write_gguf(lo / "loras" / "cyber.gguf", *lora("llama", 8, 8.0, three=True))
    write_gguf(lo / "loras" / "wide.gguf", *lora("llama", 8, 8.0, width=256))
    write_gguf(lo / "loras" / "qwen-style.gguf", *lora("qwen3", 4, 4.0))
    write_gguf(lo / "loras" / "mood.gguf", [("general.architecture", STR, "controlvector"),
                                            ("controlvector.model_hint", STR, "llama")],
               [("direction.1", 0, 64, [16])])


# ---------------------------------------------------------------------------
# Golden outputs

def rel(p) -> str:
    p = Path(p)
    root = next(r for r in (EXTRA, SIDECAR, MODELS) if p.is_relative_to(r))
    return p.relative_to(root).as_posix()


def entry_json(e: "scanner.ModelEntry") -> dict:
    return {
        "path": rel(e.path),
        "name": e.name,
        "group": e.group,
        "size_bytes": e.size_bytes,
        "mmproj": rel(e.mmproj) if e.mmproj else None,
        "mmproj_candidates": [rel(p) for p in e.mmproj_candidates],
        "draft": rel(e.draft) if e.draft else None,
        "folder_mmprojs": [rel(p) for p in e.folder_mmprojs],
        "folder_drafts": [rel(p) for p in e.folder_drafts],
        "part_paths": [rel(p) for p in e.part_paths],
        "architecture": e.architecture,
        "n_layers": e.n_layers,
        "native_context": e.native_context,
        "n_attention_layers": e.n_attention_layers,
        "is_hybrid": e.is_hybrid,
        "is_diffusion": e.is_diffusion,
        "supports_rope_scale": e.supports_rope_scale,
        "supports_thinking": e.supports_thinking,
        "supports_tool_use": e.supports_tool_use,
        "has_embedded_mtp": e.has_embedded_mtp,
        "is_standalone_drafter": e.is_standalone_drafter,
        "drafter_spec_type": e.drafter_spec_type,
        "read_lazy_size_bytes": e.read_lazy_size_bytes,
        "ple_shard": rel(e.ple_shard) if e.ple_shard else None,
        "recommended_sampling": dict(sorted(e.recommended_sampling.items())),
        "metadata": e.metadata,
        "mmproj_compatible": {rel(c): scanner.is_mmproj_compatible(e.path, c, model_md=e.metadata)
                              for c in e.folder_mmprojs},
    }


def golden_scan(root=MODELS):
    entries = scanner.scan_models(root)
    out = []
    for e in entries:
        j = entry_json(e)
        for key in ("ple_candidates", "folder_ple_shards", "lora_candidates", "folder_loras"):
            if getattr(e, key):
                j[key] = [rel(p) for p in getattr(e, key)]
        out.append(j)
    return out


def golden_metadata():
    out = {}
    for path in sorted(MODELS.rglob("*")):
        if path.is_file():
            out[rel(path)] = scanner._read_gguf_metadata_uncached(path)
    return out


def golden_sidecar():
    """Scan of gguf-sidecar plus the selections a user can make there."""
    entries = scanner.scan_models(SIDECAR)
    out = {"scan": golden_scan(SIDECAR), "select": [], "lora": {}, "metadata": {}}
    for e in entries:
        for shard in [None, *e.folder_ple_shards]:
            scanner.apply_ple_shard_selection(e, shard)
            out["select"].append({
                "model": rel(e.path), "shard": rel(shard) if shard else None, "size_bytes": e.size_bytes,
                "read_lazy": e.read_lazy_size_bytes, "engram": list(scanner.engram_quant_info(e))})
    for path in sorted(SIDECAR.rglob("*.gguf")):
        md = scanner._read_gguf_metadata_uncached(path)
        out["metadata"][rel(path)] = md
        if "__lora_tensors__" in md:
            s = scanner.lora_metadata_summary(path, md)
            s["path"] = rel(path)
            out["lora"][rel(path)] = s
    return out


def golden_naming():
    names = sorted({p.name for p in MODELS.rglob("*") if p.is_file()} | {
        "Model-UD-i1-IQ2_XXS.gguf", "Thing-Q6_K_XL-4.5bpw.gguf", "x-NVFP4.gguf", "y.F8_E4M3.gguf",
        "Model-BF16-f16.gguf", "mmproj_model.gguf", "a-mmproj.gguf", "MMPROJ-UPPER-F32.GGUF",
        "Qwen3.5-122B-A10B-UD-Q3_K_XL-00002-of-00003.gguf", "qwen3.5-30b-a3b-assistant-q4_k_m.gguf",
        "30b_a3b-thing.gguf", "model-0.8b-v2.gguf", "mmproj-F32.gguf", "MMPROJ.BF16.gguf", "mmproj_f16.gguf",
        "mmproj.gguf", "mmproj- Llama-4-Scout-17B-16E-Instruct-BF16.gguf", "Model mmproj F16.gguf",
        "Qwen4-35B-A3B-ngram-Q8_0.gguf", "x-ple.gguf", "PLE-bf16.gguf",
        "Qwen4-35B-A3B-engram-Q8_0.gguf", "engram.gguf", "Qwen4-engrams-BF16.gguf", "programs-Q4_K_M.gguf",
        "Llama-3-8B-story-lora-F16.gguf", "lora.gguf", "Flora-7B-Q4_K_M.gguf", "x_LoRA_adapter.gguf",
        # 5.8.9 (upstream 5.8.7)
        "dflash2-Qwen4-35B-A3B-Q8_0.gguf", "Nanbeige4.3-3B-Dflash2-Q8_0.gguf", "MiniCPM5-2.6B-DSpark.gguf"})
    out = {}
    for n in names:
        split = scanner._split_gguf_key(n)
        out[n] = {
            "strip_quant": scanner._strip_quant(n),
            "canonical_sep": scanner._canonical_sep(n),
            "normalize_model": scanner._normalize_model(n),
            "is_mmproj": scanner._is_mmproj_filename(n),
            "normalize_mmproj": scanner._normalize_mmproj(n),
            "precision": scanner._mmproj_precision_score(n),
            "strip_keep_variant": scanner._strip_quant_keep_variant(n),
            "draft_match_base": scanner._draft_match_base(n),
            "size_labels": sorted(scanner._size_labels(n)),
            "is_draft_small": scanner._is_draft_filename(n, 1000),
            "is_draft_large": scanner._is_draft_filename(n, 4 * 1024**3),
            "is_draft_nosize": scanner._is_draft_filename(n, None),
            "split": list(split) if split else None,
            "is_ple_shard": scanner._is_ple_shard_filename(n),
            "ple_base_stem": scanner._ple_shard_base_stem(n),
            "is_lora": scanner._is_lora_filename(n),
        }
    return out


def golden_profiles():
    profiles = settings_loader.load_profiles(REPO / "settings")
    from dataclasses import asdict
    plist = [asdict(p) for p in profiles]
    cases = []
    for p in profiles:
        for pat in p.patterns[:3]:
            cases.append({"name": f"Some-{pat}-Model-Q4_K_M.gguf", "arch": None})
            for a in ("qwen35", "deepseek41", "llama"):
                cases.append({"name": f"Some-{pat}-Model-Q4_K_M.gguf", "arch": a})
        for a in p.arch_fallback:
            cases.append({"name": "totally-unknown-model.gguf", "arch": a})
    cases.append({"name": "nothing-matches.gguf", "arch": None})
    for c in cases:
        c["match"] = settings_loader.match_profile(c["name"], profiles, c["arch"]).source_file
    return {"profiles": plist, "matches": cases}


def golden_languages():
    from localization import LanguageManager

    manager = LanguageManager(REPO / "assets" / "languages", FIXTURES / "empty-user-languages")
    english = manager.packs["builtin:en-GB"]
    keys = list(english.strings)[:120]
    samples = list(keys)
    samples += [f"  {k}  " for k in keys[:20]]
    samples += [f"• balanced: {k}" for k in keys[:20]]
    samples += [f"{k} {k}" for k in keys[:10]]
    samples += ["\n".join(keys[i:i + 3]) for i in range(0, 30, 3)]
    samples += [f"{keys[0]} something dynamic", "Active build: b1234", "unrelated text"]
    out = {"available": [p.qualified_id for p in manager.available()],
           "errors": manager.errors, "translations": {}}
    for pack in manager.available():
        manager.select(pack.qualified_id)
        out["translations"][pack.qualified_id] = [manager.translate_text(s) for s in samples]
    out["samples"] = samples
    return out


def golden_themes():
    from PyQt6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    import theme_manager

    mgr = theme_manager.ThemeManager(REPO / "assets" / "themes", FIXTURES / "empty-user-themes")
    return {
        "available": [t.qualified_id for t in mgr.available()],
        "valid_builtin_set": mgr.is_valid_builtin_set(),
        "errors": mgr.errors,
        "stylesheets": {t.qualified_id: mgr.stylesheet(t) for t in mgr.available()},
    }


def main():
    build_fixtures()
    build_extra_fixtures()
    build_sidecar_fixtures()
    (FIXTURES / "empty-user-languages").mkdir(parents=True, exist_ok=True)
    (FIXTURES / "empty-user-themes").mkdir(parents=True, exist_ok=True)
    for d in ("empty-user-languages", "empty-user-themes"):
        (FIXTURES / d / ".keep").write_text("", encoding="utf-8")
    GOLDEN.mkdir(parents=True, exist_ok=True)
    outputs = {
        "scan.json": golden_scan(),
        "scan_extra.json": golden_scan(EXTRA),
        "sidecar.json": golden_sidecar(),
        "metadata.json": golden_metadata(),
        "naming.json": golden_naming(),
        "profiles.json": golden_profiles(),
        "languages.json": golden_languages(),
        "themes.json": golden_themes(),
    }
    for name, payload in outputs.items():
        (GOLDEN / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
        print(f"wrote {GOLDEN / name}")


if __name__ == "__main__":
    main()
