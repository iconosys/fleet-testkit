"""Regression tests for short, owner-tracked Unix socket directories."""

from __future__ import annotations

import json
import os
import socket
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import fleet_testkit
from fleet_testkit import identity, temproot

POSTGRES_SOCKET_NAME = ".s.PGSQL.54321"
POSTGRES_LOCK_NAME = ".s.PGSQL.54321.lock"


def _config(root: Path, *, basetemp: Path | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        rootpath=root,
        option=SimpleNamespace(basetemp=basetemp),
    )


def _assert_af_unix_bindable(sock_dir: Path, name: str = POSTGRES_SOCKET_NAME) -> None:
    sock_path = sock_dir / name
    assert len(os.fsencode(str(sock_path))) <= temproot.UNIX_SOCKET_PATH_MAX
    if not hasattr(socket, "AF_UNIX"):
        return
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
        srv.bind(str(sock_path))
    sock_path.unlink(missing_ok=True)


def test_given_managed_wrapper_when_published_then_token_is_short_and_matches_collector_glob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path / "repo")
    config.rootpath.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

    wrapper, child = temproot._publish_wrapper(config)
    try:
        assert wrapper.name.startswith("run-")
        token = wrapper.name.removeprefix("run-")
        assert len(token) == 12
        assert child == wrapper / "pytest"
    finally:
        temproot._remove_wrapper(config, wrapper)


def test_given_short_managed_wrapper_when_socket_dir_allocated_then_it_lives_inside_wrapper_and_binds_postgres_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    short_base = Path(
        tempfile.mkdtemp(
            prefix="ftk-t-", dir=str(temproot._socket_fallback_root().parent)
        )
    )
    try:
        config = _config(tmp_path / "repo")
        config.rootpath.mkdir()
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(short_base))
        temproot.pytest_configure(config)
        wrapper = getattr(config, temproot._WRAPPER_ATTR)

        with fleet_testkit.short_socket_dir(config) as sock_dir:
            assert sock_dir.is_dir()
            assert sock_dir.is_relative_to(wrapper)
            _assert_af_unix_bindable(sock_dir, POSTGRES_SOCKET_NAME)
            _assert_af_unix_bindable(sock_dir, POSTGRES_LOCK_NAME)

        assert not sock_dir.exists()
    finally:
        if "wrapper" in locals():
            temproot._remove_wrapper(config, wrapper)
        if short_base.exists():
            for p in sorted(short_base.rglob("*"), reverse=True):
                if p.is_dir() and not p.is_symlink():
                    p.rmdir()
                else:
                    p.unlink(missing_ok=True)
            short_base.rmdir()


def test_given_deep_scratch_root_when_socket_dir_allocated_then_owner_tracked_fallback_stays_within_sun_path_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deep_base = tmp_path / ("very-long-relocated-scratch-segment-" * 3)
    deep_base.mkdir(parents=True)
    short_base = "/tmp" if os.path.isdir("/tmp") else None
    fallback_root = Path(tempfile.mkdtemp(prefix="ftk-fb-", dir=short_base))
    try:
        config = _config(tmp_path / "repo")
        config.rootpath.mkdir()
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(deep_base))
        temproot.pytest_configure(config)
        wrapper = getattr(config, temproot._WRAPPER_ATTR)

        with temproot.short_socket_dir(config, fallback_root=fallback_root) as sock_dir:
            assert sock_dir.is_dir()
            assert sock_dir.parent == fallback_root
            assert not sock_dir.is_relative_to(wrapper)
            owner = json.loads((sock_dir / "owner.json").read_text(encoding="utf-8"))
            assert owner["schema"] == 2
            assert owner["pid"] == os.getpid()
            assert owner["state"] == "running"
            _assert_af_unix_bindable(sock_dir, POSTGRES_SOCKET_NAME)

        assert not sock_dir.exists()
    finally:
        if "wrapper" in locals():
            temproot._remove_wrapper(config, wrapper)
        if fallback_root.exists():
            for p in sorted(fallback_root.rglob("*"), reverse=True):
                if p.is_dir() and not p.is_symlink():
                    p.rmdir()
                else:
                    p.unlink(missing_ok=True)
            fallback_root.rmdir()


def test_given_abandoned_dead_fallback_socket_dir_when_sweep_runs_then_dead_is_reaped_and_live_survives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fallback_root = tmp_path / "ftk-s"
    fallback_root.mkdir()
    dead_dir = fallback_root / "dead0001"
    dead_dir.mkdir()
    dead_record = temproot._owner_record("repo")
    dead_record["pid"] = 2**30
    temproot._write_owner(dead_dir / "owner.json", dead_record)

    live_dir = fallback_root / "live0001"
    live_dir.mkdir()
    temproot._write_owner(live_dir / "owner.json", temproot._owner_record("repo"))

    unowned_dir = fallback_root / "foreign1"
    unowned_dir.mkdir()

    monkeypatch.setattr(temproot, "_socket_fallback_root", lambda: fallback_root)
    temproot._sweep_abandoned_socket_dirs()

    assert not dead_dir.exists()
    assert live_dir.exists()
    assert unowned_dir.exists()


def test_given_xdist_worker_basetemp_when_fixture_runs_then_fleet_socket_dir_is_short_and_bindable(
    fleet_socket_dir: Path,
) -> None:
    assert fleet_socket_dir.is_dir()
    _assert_af_unix_bindable(fleet_socket_dir, POSTGRES_SOCKET_NAME)
    _assert_af_unix_bindable(fleet_socket_dir, POSTGRES_LOCK_NAME)
    assert identity.start_token(os.getpid()) is not None
