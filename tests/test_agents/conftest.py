"""Pytest conftest for tests/test_agents.

Enforces:
1. Strict offline socket guard blocking all AF_INET and AF_INET6 connections
   (including loopback 127.0.0.1, localhost, ::1, and remote addresses).
   Only allows AF_UNIX for local IPC / event loop internal signaling.
2. Strictly opt-in via `--screening-offline` CLI flag (default: False).
   When the flag is not passed, socket.socket.connect and socket.socket.connect_ex
   remain completely untouched.
3. Clean lifecycle management via pytest_configure and pytest_unconfigure,
   ensuring that sessions installing the guard cleanly restore the exact original
   CPython socket functions, with zero residual monkeypatches.
4. Pytest report header printing active event loop type and offline guard status.
"""

from __future__ import annotations

import asyncio
import socket
from typing import Any

# Capture original CPython socket functions at module import
_orig_socket_connect = socket.socket.connect
_orig_socket_connect_ex = socket.socket.connect_ex
_orig_getaddrinfo = socket.getaddrinfo
_orig_create_connection = socket.create_connection


class StrictOfflineGuard:
    """Manages strict offline socket interceptors blocking all AF_INET/AF_INET6 connections."""

    _installed: bool = False
    _saved_connect: Any = None
    _saved_connect_ex: Any = None
    _saved_getaddrinfo: Any = None
    _saved_create_connection: Any = None

    @classmethod
    def install(cls) -> None:
        if cls._installed:
            return

        cls._saved_connect = socket.socket.connect
        cls._saved_connect_ex = socket.socket.connect_ex
        cls._saved_getaddrinfo = socket.getaddrinfo
        cls._saved_create_connection = socket.create_connection

        def _strict_offline_connect(self: socket.socket, address: Any) -> None:
            # Allow strictly local IPC via UNIX domain sockets
            if getattr(self, "family", None) == socket.AF_UNIX:
                return cls._saved_connect(self, address)

            raise RuntimeError(
                f"NETWORK ACCESS BLOCKED: Forbidden connection attempt to {address}. "
                "Tests must run 100% offline (no IPv4/IPv6, no loopback)."
            )

        def _strict_offline_connect_ex(self: socket.socket, address: Any) -> int:
            # Allow strictly local IPC via UNIX domain sockets
            if getattr(self, "family", None) == socket.AF_UNIX:
                return cls._saved_connect_ex(self, address)

            raise RuntimeError(
                f"NETWORK ACCESS BLOCKED: Forbidden connection attempt via connect_ex to {address}. "
                "Tests must run 100% offline (no IPv4/IPv6, no loopback)."
            )

        def _strict_offline_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
            raise socket.gaierror(
                socket.EAI_NONAME,
                f"NETWORK ACCESS BLOCKED: Forbidden DNS/address resolution for {host}:{port}. "
                "Tests must run 100% offline (no IPv4/IPv6, no loopback).",
            )

        def _strict_offline_create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError(
                f"NETWORK ACCESS BLOCKED: Forbidden create_connection to {address}. "
                "Tests must run 100% offline (no IPv4/IPv6, no loopback)."
            )

        socket.socket.connect = _strict_offline_connect
        socket.socket.connect_ex = _strict_offline_connect_ex
        socket.getaddrinfo = _strict_offline_getaddrinfo
        socket.create_connection = _strict_offline_create_connection
        cls._installed = True

    @classmethod
    def uninstall(cls) -> None:
        if not cls._installed:
            return
        socket.socket.connect = cls._saved_connect
        socket.socket.connect_ex = cls._saved_connect_ex
        socket.getaddrinfo = cls._saved_getaddrinfo
        socket.create_connection = cls._saved_create_connection
        cls._saved_connect = None
        cls._saved_connect_ex = None
        cls._saved_getaddrinfo = None
        cls._saved_create_connection = None
        cls._installed = False

    @classmethod
    def is_installed(cls) -> bool:
        return cls._installed


def pytest_addoption(parser: Any) -> None:
    """Add opt-in --screening-offline command line option."""
    parser.addoption(
        "--screening-offline",
        action="store_true",
        default=False,
        help="Strict offline network guard blocking all AF_INET/AF_INET6 connections (opt-in for screening evaluation tests).",
    )


def pytest_configure(config: Any) -> None:
    """Install strict offline socket guard ONLY if --screening-offline flag is passed."""
    if config.getoption("--screening-offline", False):
        StrictOfflineGuard.install()
        config._screening_offline_installed = True
    else:
        config._screening_offline_installed = False


def pytest_unconfigure(config: Any) -> None:
    """Restore original socket functions if this session installed them."""
    if getattr(config, "_screening_offline_installed", False):
        StrictOfflineGuard.uninstall()
        config._screening_offline_installed = False


def pytest_report_header(config: Any) -> list[str]:
    """Report active event loop type and offline enforcement status in pytest header."""
    try:
        loop = asyncio.get_event_loop_policy().get_event_loop()
    except Exception:
        loop = asyncio.new_event_loop()
    loop_cls = f"{type(loop).__module__}.{type(loop).__qualname__}"
    is_offline = config.getoption("--screening-offline", False)
    status_str = (
        "ACTIVE (opt-in --screening-offline: ALL AF_INET/AF_INET6 connections blocked)"
        if is_offline
        else "INACTIVE (default: socket functions untouched, pass --screening-offline to activate)"
    )
    return [
        f"Axiom Strict Offline Enforcement: {status_str}",
        f"Active Event Loop Type: {loop_cls}",
    ]
