"""Reproducible local games: seed the cg engine's randomness (macOS, local runs only).

The engine draws every shuffle, prize layout and coin flip from std::random_device, which has
no seed, so the same match seed used to give different games. native/seedrng.c interposes
random_device::operator() when loaded with DYLD_INSERT_LIBRARIES and keeps two streams:

  GAME    battle_start / battle_select / battle_finish
  SEARCH  everything else (agents' search_begin / search_step worlds)

Seeding GAME identically for two agents gives them the same deals and flips for as long as
their games stay identical, whatever their searches consume.

The library only works if loaded at process start, so run_matches launches spawn workers with
DYLD_INSERT_LIBRARIES set (worker_env()). In a process without it, seeded() is a no-op and games
stay random, as before. Submissions never include any of this.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import subprocess
import sys

from .engine import REPO_ROOT

SRC = os.path.join(REPO_ROOT, "native", "seedrng.c")
LIB = os.path.join(REPO_ROOT, "build", "libseedrng.dylib")
GAME, SEARCH = 0, 1

_handle = None


def build() -> str | None:
    """Compile build/libseedrng.dylib if missing or older than its source. None if unsupported."""
    if sys.platform != "darwin" or not os.path.exists(SRC):
        return None
    if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(SRC):
        os.makedirs(os.path.dirname(LIB), exist_ok=True)
        subprocess.run(["clang", "-O2", "-dynamiclib", "-o", LIB, SRC, "-lc++"], check=True)
    return LIB


def worker_env() -> dict | None:
    """Environment for a child process with the seeding library loaded, or None if unavailable."""
    try:
        lib = build()
    except (OSError, subprocess.CalledProcessError):
        return None
    if lib is None:
        return None
    return {"DYLD_INSERT_LIBRARIES": lib}


def lib():
    """ctypes handle to the interposer if it is loaded in this process, else None."""
    global _handle
    if _handle is None:
        h = ctypes.CDLL(None)
        try:
            h.seedrng_active
        except AttributeError:
            _handle = False
        else:
            h.seedrng_seed.argtypes = [ctypes.c_int, ctypes.c_uint64]
            h.seedrng_calls.restype = ctypes.c_uint64
            _handle = h
    return _handle or None


def active() -> bool:
    return lib() is not None


def seed_game(seed: int):
    """Seed both streams for one game. No-op without the library."""
    h = lib()
    if h:
        h.seedrng_seed(GAME, seed & 0xFFFFFFFFFFFFFFFF)
        h.seedrng_seed(SEARCH, (seed * 0x9E3779B97F4A7C15 + 1) & 0xFFFFFFFFFFFFFFFF)


@contextlib.contextmanager
def game_stream():
    """Route engine draws made inside the block to the GAME stream."""
    h = lib()
    if not h:
        yield
        return
    old = h.seedrng_use(GAME)
    try:
        yield
    finally:
        h.seedrng_use(old)
