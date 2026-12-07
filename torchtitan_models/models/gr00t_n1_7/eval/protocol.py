"""Tiny request/response protocol between the policy server and simulator clients.

Must run unchanged in both the training venv (Python 3.14, numpy 2.x) and the simulator venv
(Python 3.12, numpy 1.26): only the standard library + numpy, and no pickling (numpy pickles are not
portable across major versions). A message is::

    [8-byte big-endian header length][JSON header][raw array bytes ...]

with header ``{"meta": {...}, "arrays": [[name, dtype, shape, nbytes], ...]}``.
"""

from __future__ import annotations

import json
import socket
import struct

import numpy as np


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 22))
        if not chunk:
            raise ConnectionError("peer closed the connection")
        buf.extend(chunk)
    return bytes(buf)


def send(sock: socket.socket, meta: dict | None = None, **arrays: np.ndarray) -> None:
    specs, blobs = [], []
    for name, arr in arrays.items():
        a = np.ascontiguousarray(arr)
        specs.append([name, a.dtype.str, list(a.shape), a.nbytes])
        blobs.append(a.tobytes())
    header = json.dumps({"meta": meta or {}, "arrays": specs}).encode()
    sock.sendall(struct.pack(">Q", len(header)) + header + b"".join(blobs))


def recv(sock: socket.socket) -> tuple[dict, dict[str, np.ndarray]]:
    (n,) = struct.unpack(">Q", _recv_exact(sock, 8))
    header = json.loads(_recv_exact(sock, n))
    arrays = {}
    for name, dtype, shape, nbytes in header["arrays"]:
        arrays[name] = np.frombuffer(_recv_exact(sock, nbytes), dtype=np.dtype(dtype)).reshape(shape)
    return header["meta"], arrays


def connect(address: str, timeout: float = 600.0) -> socket.socket:
    host, port = address.rsplit(":", 1)
    sock = socket.create_connection((host, int(port)), timeout=timeout)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock
