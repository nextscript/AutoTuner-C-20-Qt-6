"""Golden outputs of auto_tuner.py's binary / fork discovery on a synthetic tree.

Usage (repository root): python tests/parity/generate_resolver_golden.py

A temporary directory tree with fake llama.cpp builds is created; the script
folder (auto_tuner.__file__), the cwd, LLAMA_CPP_DIR and shutil.which are
pinned per context. Paths in the output are relative to the tree root
("<ROOT>"), so the C++ test can rebuild the same tree anywhere. The tree is
deep enough that the 5-6 parent folders the resolver inspects stay inside it.
Windows semantics (".exe" binaries); the C++ test skips on other systems.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = python_repo()
OUT = HERE.parent / "fixtures" / "golden" / "resolver.json"
sys.path.insert(0, str(REPO))

import auto_tuner  # noqa: E402
import scanner  # noqa: E402
import tuner  # noqa: E402

DEEP = "d1/d2/d3/d4/d5/d6/d7"
FILES = [
    "ws/llama.cpp/build/bin/Release/llama-server.exe",
    "ws/b10678_vulkan_llama.cpp/build/bin/Release/llama-server.exe",
    "ws/b10678_hip_llama.cpp/build/bin/llama-server.exe",
    "ws/b11249_vulkan_llama.cpp/build/bin/Release/llama-server.exe",
    "ws/b11249_hip_llama.cpp/build/bin/Release/llama-server.exe",
    "ws/0.5.0_hip_llama.cpp/build/bin/Release/llama-server.exe",
    "ws/2b_b8840_vulkan_llama.cpp/build/bin/Release/llama-server.exe",
    "ws/2b_b10743_hip_llama.cpp/build/llama-server.exe",
    "ws/2b_b10743_vulkan_llama.cpp/build/bin/Release/llama-server.exe",
    "ws/1b_llama.cpp/llama-server.exe",
    "ws/tq_0.3.0_vulkan_llama.cpp/build/bin/Release/llama-server.exe",
    "ws/ik_llama.cpp/build/bin/Release/llama-server.exe",
    "ws/ik_llama.cpp/build/bin/Release/llama-server",
    "ws/d_b9600_llama.cpp/build/bin/Release/llama-server.exe",
    "ws/d_b9600_llama.cpp/build/bin/Release/llama-diffusion-gemma-cli.exe",
    "ws/d_b9600_llama.cpp/build/bin/Release/llama-diffusion-gemma-server.exe",
    "ws/m_llama.cpp/build/bin/Debug/llama-diffusion-cli.exe",
    "ws/m_llama.cpp/build/bin/Debug/llama-server.exe",
    "ws/llama-b9150-bin-win-vulkan-x64/llama-server.exe",
    "ws/llama-3-8b-model/model.gguf",
    "ws/notes.txt",
    "ws/elf_llama.cpp/build/bin/llama-server",
    "ws/bat_llama.cpp/llama-server.bat",
    f"{DEEP}/app/AutoTuner/auto_tuner.py",
    f"{DEEP}/app/AutoTuner/tools/custom-server.exe",
    f"{DEEP}/llama.cpp/build/bin/llama-server.exe",
    f"{DEEP}/work/run/tools/llama-server.exe",
    "path/llama-server.exe",
    "path/llama-diffusion-cli.exe",
]
DIRS = ["ws/src_llama.cpp/src", "ws/BitNet", f"{DEEP}/work/run/sub", "ws/2b_b8840_vulkan_llama.cpp/docs"]
SCRIPT = f"{DEEP}/app/AutoTuner"
CWD = f"{DEEP}/work/run"
WHICH = {"llama-server": "path/llama-server.exe", "llama-diffusion-cli": "path/llama-diffusion-cli.exe"}
CONTEXTS = {
    "none": None,
    "fork": "ws/b11249_vulkan_llama.cpp",
    "hip": "ws/b10678_hip_llama.cpp",
    "container": "ws",
    "ternary": "ws/2b_b8840_vulkan_llama.cpp",
    "missing": "ws/does_not_exist_llama.cpp",
    "relative": "../../../../../../../../ws/ik_llama.cpp",
    # 5.7.4: build folders / fork saved in the application settings
    "saved": None,
    "saved-fork": None,
    "saved-env": f"{DEEP}/llama.cpp",
}
# _saved_llama_build_roots() per context (relative to the tree); other contexts have none.
SAVED = {
    "saved": ["ws"],
    "saved-fork": ["ws/b11249_vulkan_llama.cpp", "ws"],
    "saved-env": ["ws"],
}
# _find_compatible_model_server: model metadata x profile x preferred binary
MODEL_CASES = {
    "plain": {"general.architecture": "llama"},
    "floor": {"general.architecture": "glm5-next"},
}
PROFILE_CASES = {
    "none": None,
    "gated": {"display_name": "Gated", "min_llama_build": 11000},
    "too-new": {"display_name": "TooNew", "min_llama_build": 99999},
    "blocked": {"display_name": "Blocked", "runtime_block_reason": "not validated yet"},
}
QUERIES = [
    "llama-server", "llama-server.exe", "2b_llama/llama-server", "2b_hip_llama/llama-server",
    "2b_vulkan_llama/llama-server", "1b_llama/llama-server", "ik_llama.cpp/llama-server", "tq_llama/llama-server",
    "llama/llama-server", "d_llama/llama-diffusion-gemma-server", "tools/llama-server.exe", "tools\\llama-server.exe",
    "custom-server", "custom-server.exe", "nonexistent_llama/llama-server", "<ROOT>/ws/1b_llama.cpp/llama-server.exe",
    "<ROOT>/ws/nothing.exe", "bat_llama/llama-server.bat", "elf_llama/llama-server", "",
]
DIFFUSION = [("llama-diffusion-cli", "diffusion-gemma"), ("llama-diffusion-cli", "llada"),
             ("llama-diffusion-gemma-server", "diffusion-gemma"), ("d_llama/llama-diffusion-gemma-cli", None),
             ("", "dream"), ("m_llama/llama-diffusion-cli", None)]
NAMES = ["llama.cpp", "b10678_vulkan_llama.cpp", "b10678_hip_llama.cpp", "2b_b8840_vulkan_llama.cpp",
         "2B_B10743_HIP_llama.cpp", "tq_0.3.0_vulkan_llama.cpp", "b10548_dev_a298422da_llama.cpp", "1b_llama.cpp",
         "0.5.0_hip_llama.cpp", "v1.2.3_llama", "ik_llama.cpp", "llama", "b123_cuda_llama.cpp", "x_vulkan_llama.cpp",
         "llama-b9150-bin-win-vulkan-x64", "_vulkan_llama.cpp", "b9_dev_llama.cpp", ""]


DRAFT_CASES = {
    "none": None,
    "sibling": {"general.architecture": "llama"},
    "dflash2": {"general.architecture": "dflash", "dflash.conv_kernel_size": 3, "dflash.conv_group_size": 4,
                "dflash.selector_rank": 8, "dflash.selector_top_k": 4},
}
PREFERRED = ["ws/b10678_vulkan_llama.cpp/build/bin/Release/llama-server.exe",
             "ws/2b_b8840_vulkan_llama.cpp/build/bin/Release/llama-server.exe",
             "ws/1b_llama.cpp/llama-server.exe", "missing/llama-server.exe"]


def fake_build(binary):
    import re
    m = re.search(r"[\\/_]b(\d+)_", str(binary))
    return int(m.group(1)) if m else None


def make_tree(root: Path):
    for rel in DIRS:
        (root / rel).mkdir(parents=True, exist_ok=True)
    for rel in FILES:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")


def rel(value, root: Path):
    if value is None:
        return None
    s = str(value)
    prefix = str(root)
    if s.lower().startswith(prefix.lower()):
        return "<ROOT>" + s[len(prefix):]
    return s


def configure(root: Path, env_rel, saved=()):
    saved_roots = [(root / r).resolve() for r in saved]
    auto_tuner._saved_llama_build_roots = lambda: list(saved_roots)
    auto_tuner.__file__ = str(root / SCRIPT / "auto_tuner.py")
    os.chdir(root / CWD)
    if env_rel is None:
        os.environ.pop("LLAMA_CPP_DIR", None)
    else:
        os.environ["LLAMA_CPP_DIR"] = env_rel if env_rel.startswith("..") else str(root / env_rel)
    table = {k: str(root / v) for k, v in WHICH.items()}
    auto_tuner.shutil = types.SimpleNamespace(which=lambda name: table.get(name))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve() / "tree"
        make_tree(root)
        out = {"draft_cases": DRAFT_CASES, "model_cases": MODEL_CASES, "profile_cases": PROFILE_CASES, "files": FILES,
               "dirs": DIRS, "script": SCRIPT, "cwd": CWD, "which": WHICH, "contexts": CONTEXTS, "saved": SAVED,
               "results": {}}
        for key, env_rel in CONTEXTS.items():
            configure(root, env_rel, SAVED.get(key, ()))
            res = {
                "roots": [rel(r, root) for r in auto_tuner._candidate_search_roots()],
                "forks": [[n, rel(p, root)] for n, p in auto_tuner._discover_llama_forks()],
                "resolve": {q: rel(auto_tuner._resolve_server_binary(q.replace("<ROOT>", str(root))), root)
                            for q in QUERIES},
                "diffusion": [[q, a, rel(auto_tuner._resolve_diffusion_binary(q, arch=a), root)] for q, a in DIFFUSION],
            }
            forks = auto_tuner._discover_llama_forks()
            prefs = [None, str(root / "ws/b10678_hip_llama.cpp"), str(root / "ws/b10000_hip_llama.cpp"),
                     str(root / "ws/2b_b1_vulkan_llama.cpp"), str(root / "ws/zz_llama.cpp")]
            res["default_index"] = [[rel(p, root), auto_tuner._default_fork_index(forks, Path(p) if p else None)]
                                    for p in prefs]
            res["in_fork"] = [[rel(p, root), rel(auto_tuner._server_binary_in_fork(p), root)] for _n, p in forks]
            if key == "container":
                tuner.probe_binary_build_number = fake_build
                tuner._probe_binary_build_number = fake_build
                tuner._runtime_has_required_markers = lambda *_a, **_k: False
                tuner.runtime_has_escha_loader = lambda *_a, **_k: False
                drafts = []
                for dk, md in DRAFT_CASES.items():
                    draft = None if md is None else scanner.ModelEntry(
                        path=Path("Draft-DFlash2.gguf"), name="Draft-DFlash2", group=".", size_bytes=1, metadata=md)
                    for pref in PREFERRED:
                        got = auto_tuner._find_compatible_draft_server(draft, str(root / pref))
                        drafts.append([dk, pref, rel(got, root)])
                res["compatible_draft"] = drafts
                import settings_loader
                tuner._probe_binary_version_output = lambda *_a, **_k: ""
                compat = []
                for mk, md in MODEL_CASES.items():
                    model = scanner.ModelEntry(path=Path("Model.gguf"), name="Model", group=".", size_bytes=1,
                                               metadata=dict(md))
                    for pk, pspec in PROFILE_CASES.items():
                        prof = None if pspec is None else settings_loader.ModelProfile(**pspec)
                        for pref in PREFERRED:
                            got = auto_tuner._find_compatible_model_server(model, prof, str(root / pref))
                            compat.append([mk, pk, pref, rel(got, root)])
                res["compatible_model"] = compat
            out["results"][key] = res
        os.chdir(REPO)
    out["names"] = [{"name": n, "backend": auto_tuner._fork_backend(n), "family": auto_tuner._fork_family(n),
                     "sort": list(auto_tuner._fork_name_sort_key(n)),
                     "sort_hip": list(auto_tuner._fork_name_sort_key(n, preferred_backend="hip")),
                     "newest": [list(x) if isinstance(x, tuple) else x for x in auto_tuner._fork_newest_first_key(n)],
                     "newest_vk": [list(x) if isinstance(x, tuple) else x
                                   for x in auto_tuner._fork_newest_first_key(n, preferred_backend="vulkan")]}
                    for n in NAMES]
    out["subpaths"] = {n: auto_tuner._binary_subpaths(n) for n in ("llama-server", "llama-server.exe", "X.EXE", "a")}
    out["arch"] = {a: auto_tuner._diffusion_binary_for_arch(a) for a in ("diffusion-gemma", "GEMMA", "llada", "")}
    req = []
    for sb in (None, "", "1b_llama/llama-server", "ik_llama.cpp/llama-server", "custom/llama-server",
               "LLAMA_x/srv", "C:\\forks\\llama-server", "llama-server"):
        prof = types.SimpleNamespace(server_binary=sb)
        req.append({"server_binary": sb, "out": auto_tuner._required_fork_name(prof)})
    out["required"] = req
    out["explicit"] = [{"argv": a, "out": auto_tuner._server_was_explicit(a)} for a in
                       (["--server", "x"], ["--server=x"], ["--model", "a", "--", "--server", "x"], ["--serverx"], [],
                        ["--", "--server=y"])]
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
