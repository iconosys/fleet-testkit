"""The supervisor socket directory must be private to this user.

A connected peer can ask the supervisor to spawn any command, so a socket directory
another local user created first, or one they can write into, hands them this user's
processes. ``socket_path_for`` is the one place the directory is chosen; it must refuse
a directory that is not a real 0700 directory owned by this uid.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest
from fleet_testkit import client

pytestmark = pytest.mark.skipif(
    not hasattr(os, "getuid"), reason="POSIX ownership and mode bits only"
)

RUN_ID = "a" * 32


@pytest.fixture
def short_root():
    # pytest's own tmp root is longer than AF_UNIX allows, so the length guard
    # would fire before the privacy check this file is about.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="fpgt-") as root:
        yield Path(root)


def _use_socket_dir(monkeypatch, path):
    monkeypatch.setenv("FLEET_TESTKIT_SOCKET_DIR", str(path))


def test_given_a_private_socket_dir_when_resolving_the_socket_then_it_is_accepted(
    short_root, monkeypatch
):
    base = short_root / "fpg"
    _use_socket_dir(monkeypatch, base)

    path = client.socket_path_for(RUN_ID)

    assert path.parent == base
    assert (base.stat().st_mode & 0o777) == 0o700


def test_given_a_group_readable_socket_dir_when_resolving_the_socket_then_it_is_refused(
    short_root, monkeypatch
):
    base = short_root / "fpg"
    base.mkdir()
    base.chmod(0o755)
    _use_socket_dir(monkeypatch, base)

    with pytest.raises(client.SupervisorStartError, match="mode 0755"):
        client.socket_path_for(RUN_ID)


def test_given_a_foreign_owned_socket_dir_when_resolving_the_socket_then_it_is_refused(
    short_root, monkeypatch
):
    base = short_root / "fpg"
    base.mkdir(mode=0o700)
    real_uid = os.getuid()
    # The directory stays ours while this process plays another user: the same
    # owner mismatch a directory planted by a different uid produces.
    monkeypatch.setattr(client.os, "getuid", lambda: real_uid + 1)
    _use_socket_dir(monkeypatch, base)

    with pytest.raises(client.SupervisorStartError, match=f"owned by uid {real_uid}"):
        client.socket_path_for(RUN_ID)


def test_given_a_symlinked_socket_dir_when_resolving_the_socket_then_it_is_refused(
    short_root, monkeypatch
):
    target = short_root / "real"
    target.mkdir(mode=0o700)
    link = short_root / "fpg"
    link.symlink_to(target)
    _use_socket_dir(monkeypatch, link)

    with pytest.raises(client.SupervisorStartError, match="symlink"):
        client.socket_path_for(RUN_ID)
