# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the optional moe_block_tkg keyword arguments in the wrapper.

An nki_library build older than 920f2139 does not have n_static_blocks, so the
wrapper must not pass it when the caller does not set it.

Run:
    pytest test/vllm_neuron/functional/moe/test_moe_block_tkg_wrapper_kwargs.py -v
"""
import inspect

import pytest

wrapper_mod = pytest.importorskip("vllm_neuron.functional.moe.moe_block_tkg_wrapper")


def test_n_static_blocks_is_omitted_when_none():
    assert wrapper_mod._optional_moe_block_tkg_kwargs(None) == {}


@pytest.mark.parametrize("n", [0, 1, 4, 16])
def test_n_static_blocks_is_passed_when_set(n):
    assert wrapper_mod._optional_moe_block_tkg_kwargs(n) == {"n_static_blocks": n}


def test_wrapper_default_does_not_set_n_static_blocks():
    fn = getattr(wrapper_mod.moe_block_tkg_wrapper, "func", wrapper_mod.moe_block_tkg_wrapper)
    params = inspect.signature(fn).parameters
    assert params["n_static_blocks"].default is None


def test_wrapper_call_site_uses_the_helper():
    src = inspect.getsource(wrapper_mod)
    assert "n_static_blocks=n_static_blocks" not in src
    assert "**extra_kwargs" in src
