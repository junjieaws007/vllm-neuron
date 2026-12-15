# SPDX-License-Identifier: Apache-2.0
"""CPU test: every diff in src/core_patches applies to the installed vllm-neuron and the patched source compiles."""

import importlib.util
import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[2] / "src"
_spec = importlib.util.spec_from_file_location("qwen35_core_patch", _SRC / "core_patch.py")
cp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cp
_spec.loader.exec_module(cp)


@pytest.mark.parametrize("name", cp.MODULES)
def test_patch_applies(name):
    spec = importlib.util.find_spec(name)
    assert spec is not None and spec.origin
    source = Path(spec.origin).read_text(encoding="utf-8")
    patch = (Path(cp._PATCH_DIR) / (name.removeprefix("vllm_neuron.") + ".py.patch")).read_text(encoding="utf-8")
    patched = cp.apply_patch(source, patch, name)
    assert patched != source
    compile(patched, spec.origin, "exec")


def test_patch_mismatch_raises():
    with pytest.raises(cp.PatchError):
        cp.apply_patch("a\nb\n", "@@ -1,2 +1,2 @@\n a\n-c\n+d\n", "x")
