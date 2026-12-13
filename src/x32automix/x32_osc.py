"""Lightweight pure-Python Behringer X32/M32 OSC client (UDP port 10023).

Handles:
- LAN/Wi-Fi auto-discovery via ``/xinfo`` UDP broadcast
- Fetching 32 channel scribble-strip names (``/ch/01/config/name`` .. ``/ch/32/config/name``)
- Real-time channel mute/unmute tracking via ``/xremote`` subscription (``/ch/XX/mix/on``)
"""
from __future__ import annotations

import re
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable

X32_PORT = 10023
_CH_NAME_RE = re.compile(r"^/ch/(\d{2})/config/name$")
_CH_ON_RE = re.compile(r"^/ch/(\d{2})/mix/on$")


def _pad4(b: bytes) -> bytes:
    rem = len(b) % 4
    return b + (b"\x00" * (4 - rem)) if rem else b


def encode_osc(address: str, *args) -> bytes:
    """Encode an OSC message (supports str, int, float)."""
    addr_b = _pad4(address.encode("utf-8") + b"\x00")
    if not args:
        return addr_b
    tags = [","]
    payload = bytearray()
    for a in args:
        if isinstance(a, bool):
            tags.append("i")
            payload.extend(struct.pack(">i", 1 if a else 0))
        elif isinstance(a, int):
            tags.append("i")
            payload.extend(struct.pack(">i", a))
        elif isinstance(a, float):
            tags.append("f")
            payload.extend(struct.pack(">f", a))
        elif isinstance(a, str):
            tags.append("s")
            payload.extend(_pad4(a.encode("utf-8") + b"\x00"))
        else:
            raise TypeError(f"Unsupported OSC arg type: {type(a).__name__}")
    tag_b = _pad4("".join(tags).encode("ascii") + b"\x00")
    return addr_b + tag_b + bytes(payload)


def decode_osc(data: bytes) -> tuple[str, list]:
    """Decode a single OSC packet into ``(address, args)``."""
    nul = data.find(b"\x00")
    if nul < 0:
        raise ValueError("Invalid OSC packet (no address terminator)")
    address = data[:nul].decode("utf-8", errors="replace")
    pos = (nul + 4) & ~3
    if pos >= len(data):
        return address, []
    if data[pos : pos + 1] != b",":
        return address, []
    tag_end = data.find(b"\x00", pos)
    if tag_end < 0:
        return address, []
    tags = data[pos + 1 : tag_end].decode("ascii", errors="ignore")
    pos = (tag_end + 4) & ~3
    args: list = []
    for t in tags:
        if t == "i" and pos + 4 <= len(data):
            args.append(struct.unpack(">i", data[pos : pos + 4])[0])
            pos += 4
        elif t == "f" and pos + 4 <= len(data):
            args.append(struct.unpack(">f", data[pos : pos + 4])[0])
            pos += 4
        elif t == "s":
            s_end = data.find(b"\x00", pos)
            if s_end < 0:
                break
            args.append(data[pos:s_end].decode("utf-8", errors="replace"))
            pos = (s_end + 4) & ~3
        elif t == "b" and pos + 4 <= len(data):
            blen = struct.unpack(">i", data[pos : pos + 4])[0]
            pos += 4
            args.append(data[pos : pos + blen])
            pos = (pos + blen + 3) & ~3
    return address, args


@dataclass
class X32Device:
    ip: str
    name: str
    model: str
    firmware: str

    @property
    def label(self) -> str:
        return f"{self.model} ({self.name}) — {self.ip}"


def discover_x32(timeout: float = 1.2) -> list[X32Device]:
    """Broadcast ``/xinfo`` on UDP 10023 to find X32/M32 consoles on the LAN/Wi-Fi."""
    found: dict[str, X32Device] = {}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.settimeout(0.15)
        pkt = encode_osc("/xinfo")
        for target in ("255.255.255.255",):
            try:
                sock.sendto(pkt, (target, X32_PORT))
            except OSError:
                pass
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                data, addr = sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                osc_addr, args = decode_osc(data)
            except ValueError:
                continue
            if osc_addr == "/xinfo" and len(args) >= 4:
                ip = str(args[0]) or addr[0]
                found[ip] = X32Device(
                    ip=ip,
                    name=str(args[1]),
                    model=str(args[2]),
                    firmware=str(args[3]),
                )
    finally:
        sock.close()
    return list(found.values())


class X32OscClient:
    """Maintains a live OSC connection to an X32/M32 console."""

    def __init__(self, ip: str, port: int = X32_PORT, on_change: Callable[[], None] | None = None):
        self.ip = ip
        self.port = port
        self.on_change = on_change
        self._lock = threading.Lock()
        self.channel_names: list[str] = [f"Ch {i + 1:02d}" for i in range(32)]
        self.channel_on: list[bool] = [True] * 32  # True = unmuted, False = muted
        self.ever_unmuted: list[bool] = [True] * 32
        self.device_info: X32Device | None = None
        self.connected: bool = False
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(0.25)
        self._rx_thread: threading.Thread | None = None
        self._ka_thread: threading.Thread | None = None

    def connect(self, timeout: float = 2.0) -> X32Device:
        """Verify console responds to ``/xinfo``, fetch 32ch names & mute states, and start listening."""
        self._sock.sendto(encode_osc("/xinfo"), (self.ip, self.port))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                data, _ = self._sock.recvfrom(2048)
            except socket.timeout:
                continue
            try:
                addr, args = decode_osc(data)
            except ValueError:
                continue
            if addr == "/xinfo" and len(args) >= 4:
                self.device_info = X32Device(
                    ip=str(args[0]) or self.ip,
                    name=str(args[1]),
                    model=str(args[2]),
                    firmware=str(args[3]),
                )
                break
        if self.device_info is None:
            self.close()
            raise ConnectionError(f"X32 콘솔({self.ip}:{self.port})에서 응답이 없습니다. IP와 네트워크를 확인하세요.")

        self.connected = True
        self._stop.clear()
        self._rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        self._ka_thread = threading.Thread(target=self._keepalive_loop, daemon=True)
        self._rx_thread.start()
        self._ka_thread.start()
        self.refresh_channels()
        return self.device_info

    def refresh_channels(self) -> None:
        """Request all 32 channel names and mute states."""
        if not self.connected:
            return
        for ch in range(1, 33):
            try:
                self._sock.sendto(encode_osc(f"/ch/{ch:02d}/config/name"), (self.ip, self.port))
                self._sock.sendto(encode_osc(f"/ch/{ch:02d}/mix/on"), (self.ip, self.port))
            except OSError:
                break

    def reset_recording_tracking(self) -> None:
        """Snapshot current mute state at recording start so we know which channels were ever unmuted."""
        with self._lock:
            self.ever_unmuted = list(self.channel_on)

    def snapshot_state(self, n_channels: int = 32) -> tuple[list[str], list[bool], list[bool]]:
        """Return ``(names, current_on, ever_unmuted)`` for up to ``n_channels``."""
        with self._lock:
            names = [self.channel_names[i] if i < 32 else f"Ch {i + 1:02d}" for i in range(n_channels)]
            on = [self.channel_on[i] if i < 32 else True for i in range(n_channels)]
            ever = [self.ever_unmuted[i] if i < 32 else True for i in range(n_channels)]
        return names, on, ever

    def _keepalive_loop(self) -> None:
        pkt = encode_osc("/xremote")
        while not self._stop.is_set():
            try:
                self._sock.sendto(pkt, (self.ip, self.port))
            except OSError:
                pass
            self._stop.wait(7.5)

    def _rx_loop(self) -> None:
        while not self._stop.is_set():
            try:
                data, _ = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                addr, args = decode_osc(data)
            except ValueError:
                continue
            changed = self._handle_message(addr, args)
            if changed and self.on_change:
                try:
                    self.on_change()
                except Exception:  # noqa: BLE001
                    pass

    def _handle_message(self, addr: str, args: list) -> bool:
        m = _CH_NAME_RE.match(addr)
        if m and args:
            idx = int(m.group(1)) - 1
            if 0 <= idx < 32:
                raw = str(args[0]).strip()
                new_name = raw if raw else f"Ch {idx + 1:02d}"
                with self._lock:
                    if self.channel_names[idx] != new_name:
                        self.channel_names[idx] = new_name
                        return True
            return False

        m = _CH_ON_RE.match(addr)
        if m and args:
            idx = int(m.group(1)) - 1
            if 0 <= idx < 32:
                is_on = bool(args[0])
                with self._lock:
                    prev = self.channel_on[idx]
                    self.channel_on[idx] = is_on
                    if is_on:
                        self.ever_unmuted[idx] = True
                    return prev != is_on
        return False

    def close(self) -> None:
        self.connected = False
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
