from pathlib import Path

import jax
import pytest

if jax.config.jax_compilation_cache_dir is None:
    # Every compiled program persists across runs: most compile in well under a second.
    jax.config.update("jax_compilation_cache_dir", str(Path(__file__).resolve().parents[1] / ".jax_cache"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)


def pytest_addoption(parser):
    parser.addoption(
        "--heavy",
        action="store_true",
        default=False,
        help="Run tests marked as @pytest.mark.heavy (expensive, skipped by default).",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--heavy"):
        return
    skip = pytest.mark.skip(reason="needs --heavy option to run")
    for item in items:
        if "heavy" in item.keywords:
            item.add_marker(skip)

