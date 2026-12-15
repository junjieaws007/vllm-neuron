# SPDX-License-Identifier: Apache-2.0
"""Apply the Qwen3.5 MoE scene-1 changes to vllm-neuron 0.32.0.1.3.0 at run time, without edits to the installed plugin.

The changes are unified diffs in ``core_patches/`` (one per plugin module, against vllm-neuron 0.32.0.1.3.0). For each
module, ``install()`` applies the diff to the installed source and writes the result to a cache directory:

- A module that is not imported yet is loaded from the patched file (a meta path finder).
- A module that is already imported runs the patched source in its own namespace. The finder then keeps the module's
  existing classes: it copies the new class attributes onto them, so instances and subclasses that exist already get
  the new methods. A function that another module imported by name is replaced there too.

A diff that does not apply exactly (another vllm-neuron version) stops the process with the module name. The new
plugin modules (row-group KV pools, row-group rows, worker GC) and the model package are in ``overlay/``; ``install()``
adds those directories to the plugin package paths, so they import under their plugin names.
"""

from __future__ import annotations

import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import re
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
_PATCH_DIR = os.path.join(_HERE, "core_patches")
_OVERLAY = os.path.join(_HERE, "overlay")

# Patched plugin modules, in the order of application (a module comes after the modules it imports from).
MODULES = [
    "vllm_neuron.envs",
    "vllm_neuron.utils.neuron_utils",
    "vllm_neuron.utils.bucket_utils",
    "vllm_neuron.utils.checkpoints",
    "vllm_neuron.model.neuron_config",
    "vllm_neuron.functional.topk",
    "vllm_neuron.functional.attention.attention_cte",
    "vllm_neuron.functional.attention.attention_decode",
    "vllm_neuron.functional.attention.attention_segmented_cte",
    "vllm_neuron.functional.attention.o_proj",
    "vllm_neuron.functional.attention.qkv",
    "vllm_neuron.functional.moe.moe_block_tkg",
    "vllm_neuron.functional.moe.moe_block_tkg_wrapper",
    "vllm_neuron.functional.moe.moe_blockwise",
    "vllm_neuron.model.qwen3_vl.utils.vision_block_packing",
    "vllm_neuron.model.qwen3_vl.utils.vision_preprocessing",
    "vllm_neuron.model.qwen3_vl.vision_encoder_bf16",
    "vllm_neuron.model.qwen3_vl.model_common",
    "vllm_neuron.model.registry",
    "vllm_neuron.vllm.model_runner_v2_policy",
    "vllm_neuron.vllm.core.scheduler",
    "vllm_neuron.vllm.worker.neuron_profiler",
    "vllm_neuron.vllm.worker.neuron_model_runner",
    "vllm_neuron.vllm.worker.neuron_worker",
    "vllm_neuron.vllm.platform",
]

# Plugin packages that also import modules from overlay/<sub-path>.
OVERLAY_PACKAGES = {
    "vllm_neuron.model": "model",
    "vllm_neuron.vllm.core": "vllm/core",
    "vllm_neuron.vllm.worker": "vllm/worker",
}

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class PatchError(RuntimeError):
    pass


def apply_patch(source: str, patch: str, name: str) -> str:
    """Apply a unified diff to `source`. Each hunk must match the source lines exactly."""
    src = source.splitlines(keepends=True)
    out: list[str] = []
    pos = 0
    lines = patch.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        m = _HUNK.match(lines[i])
        if not m:
            i += 1
            continue
        start = int(m.group(1)) - (0 if m.group(2) == "0" else 1)
        i += 1
        old: list[str] = []
        new: list[str] = []
        while i < len(lines) and not lines[i].startswith("@@") and not lines[i].startswith("diff --git"):
            ln = lines[i]
            if ln.startswith("\\"):  # "\ No newline at end of file"
                target = new if (new and (not old or new[-1] is not old[-1])) else old
                if target:
                    target[-1] = target[-1].rstrip("\n")
            elif ln.startswith(" "):
                old.append(ln[1:])
                new.append(ln[1:])
            elif ln.startswith("-"):
                old.append(ln[1:])
            elif ln.startswith("+"):
                new.append(ln[1:])
            elif ln.strip() == "":
                old.append("\n")
                new.append("\n")
            i += 1
        if src[start:start + len(old)] != old:
            raise PatchError(f"{name}: hunk at line {start + 1} does not match the installed source "
                             "(this contrib model needs vllm-neuron 0.32.0.1.3.0)")
        if start < pos:
            raise PatchError(f"{name}: overlapping hunks at line {start + 1}")
        out += src[pos:start]
        out += new
        pos = start + len(old)
    out += src[pos:]
    return "".join(out)


def _cache_dir() -> str:
    root = os.environ.get("QWEN35_CONTRIB_PATCH_CACHE") or os.path.join(
        os.path.expanduser("~"), ".cache", "qwen3_5_122b_a10b_fp8_neuron")
    return root


def _patched_file(name: str, origin: str) -> str:
    """Patch the installed source of module `name` (at `origin`) and return the path of the patched file."""
    with open(origin, encoding="utf-8") as f:
        source = f.read()
    with open(os.path.join(_PATCH_DIR, name.removeprefix("vllm_neuron.") + ".py.patch"), encoding="utf-8") as f:
        patch = f.read()
    patched = apply_patch(source, patch, name)
    digest = hashlib.sha256(patched.encode()).hexdigest()[:16]
    path = os.path.join(_cache_dir(), digest, *name.split(".")) + ".py"
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(patched)
        os.replace(tmp, path)
    return path


class _PatchedLoader(importlib.machinery.SourceFileLoader):
    """Load a plugin module from its patched file, with the package context of the original module."""

    def __init__(self, fullname, path, origin):
        super().__init__(fullname, path)
        self._origin = origin


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in _PENDING:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or not spec.origin:
            return None
        patched = _patched_file(fullname, spec.origin)
        _PENDING.discard(fullname)
        loader = _PatchedLoader(fullname, patched, spec.origin)
        return importlib.util.spec_from_file_location(fullname, patched, loader=loader)


_PENDING: set[str] = set()
_INSTALLED = False


def _functions_of(value):
    if isinstance(value, (staticmethod, classmethod)):
        value = value.__func__
    if isinstance(value, property):
        return [f for f in (value.fget, value.fset, value.fdel) if f is not None]
    return [value] if isinstance(value, types.FunctionType) else []


def _rebind_class_cell(value, cls) -> None:
    """Point zero-argument super() in a method of the re-run class body at the existing class."""
    for f in _functions_of(value):
        if "__class__" in f.__code__.co_freevars and f.__closure__:
            f.__closure__[f.__code__.co_freevars.index("__class__")].cell_contents = cls


def _replace_references(old, new) -> None:
    for mod in list(sys.modules.values()):
        d = getattr(mod, "__dict__", None)
        if not d:
            continue
        for k, v in list(d.items()):
            if v is old:
                d[k] = new


def _patch_imported(name: str) -> None:
    mod = sys.modules[name]
    patched = _patched_file(name, mod.__file__)
    with open(patched, encoding="utf-8") as f:
        code = compile(f.read(), patched, "exec")
    ns = mod.__dict__
    before = dict(ns)
    exec(code, ns)  # noqa: S102 - the patched plugin source
    for key, val in list(ns.items()):
        old = before.get(key)
        if old is None or old is val:
            continue
        if isinstance(old, type) and isinstance(val, type):
            for attr, attr_val in list(vars(val).items()):
                if attr in ("__dict__", "__weakref__"):
                    continue
                _rebind_class_cell(attr_val, old)
                try:
                    setattr(old, attr, attr_val)
                except (AttributeError, TypeError):
                    pass
            ns[key] = old
        elif isinstance(old, types.FunctionType) and isinstance(val, types.FunctionType):
            _replace_references(old, val)


def _rewrap_model_config_verify() -> None:
    """The platform wraps ModelConfig.verify_with_parallel_config once, at its import (``_apply_dcp_patch``). When the
    platform was imported before the patch, put the patched wrapper in place of the original one."""
    mc_mod = sys.modules.get("vllm.config.model")
    plat = sys.modules.get("vllm_neuron.vllm.platform")
    if mc_mod is None or plat is None or not hasattr(mc_mod, "ModelConfig"):
        return
    mc = mc_mod.ModelConfig
    f = mc.__dict__.get("verify_with_parallel_config")
    if not getattr(f, "_neuron_dcp_patched", False) or getattr(f, "_qwen35_contrib", False):
        return
    if "_orig_verify" not in f.__code__.co_freevars:
        return
    mc.verify_with_parallel_config = f.__closure__[f.__code__.co_freevars.index("_orig_verify")].cell_contents
    plat._apply_dcp_patch(mc)
    mc.__dict__["verify_with_parallel_config"]._qwen35_contrib = True


def install() -> None:
    """Patch the plugin modules and add the overlay packages. Safe to call more than once."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    for pkg, sub in OVERLAY_PACKAGES.items():
        mod = importlib.import_module(pkg)
        d = os.path.join(_OVERLAY, *sub.split("/"))
        if d not in mod.__path__:
            mod.__path__.append(d)
    imported = [m for m in MODULES if m in sys.modules]
    _PENDING.update(m for m in MODULES if m not in sys.modules)
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    for name in MODULES:  # dependency order
        if name in imported:
            _patch_imported(name)
    if "vllm_neuron.vllm.platform" in imported:
        _rewrap_model_config_verify()
