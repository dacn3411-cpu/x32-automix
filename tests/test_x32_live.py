"""Tests for pure-Python X32 OSC client and multitrack recorder mute masking."""
from __future__ import annotations

import socket
import threading
import time

import numpy as np

from x32automix.recorder import apply_mute_mask_block
from x32automix.sources import find_removable_xlive_sessions
from x32automix.waveform import compute_waveform_peaks
from x32automix.x32_osc import X32OscClient, decode_osc, encode_osc


def test_osc_encode_decode_roundtrip():
    pkt = encode_osc("/xinfo", "192.168.1.50", "Church-X32", "X32", "4.09")
    addr, args = decode_osc(pkt)
    assert addr == "/xinfo"
    assert args == ["192.168.1.50", "Church-X32", "X32", "4.09"]

    pkt2 = encode_osc("/ch/05/mix/on", 1)
    addr2, args2 = decode_osc(pkt2)
    assert addr2 == "/ch/05/mix/on"
    assert args2 == [1]


def test_osc_client_mock_console():
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.settimeout(0.2)
    stop = threading.Event()
    client_addr = [None]

    def run_mock():
        while not stop.is_set():
            try:
                data, addr = srv.recvfrom(2048)
            except socket.timeout:
                continue
            client_addr[0] = addr
            osc_addr, _ = decode_osc(data)
            if osc_addr == "/xinfo":
                srv.sendto(encode_osc("/xinfo", "127.0.0.1", "MockX32", "X32", "4.09"), addr)
            elif osc_addr == "/ch/01/config/name":
                srv.sendto(encode_osc("/ch/01/config/name", "Lead Vox"), addr)
            elif osc_addr == "/ch/01/mix/on":
                srv.sendto(encode_osc("/ch/01/mix/on", 1), addr)
            elif osc_addr == "/ch/02/config/name":
                srv.sendto(encode_osc("/ch/02/config/name", "Spare Mic"), addr)
            elif osc_addr == "/ch/02/mix/on":
                srv.sendto(encode_osc("/ch/02/mix/on", 0), addr)

    t = threading.Thread(target=run_mock, daemon=True)
    t.start()
    cli = X32OscClient("127.0.0.1", port=port)
    try:
        info = cli.connect(timeout=1.5)
        assert info.name == "MockX32"
        time.sleep(0.15)
        cli.reset_recording_tracking()
        names, on, ever = cli.snapshot_state(4)
        assert names[0] == "Lead Vox"
        assert names[1] == "Spare Mic"
        assert on[0] is True
        assert on[1] is False
        assert ever[1] is False

        # Simulate engineer unmuting ch 2 mid-recording
        srv.sendto(encode_osc("/ch/02/mix/on", 1), client_addr[0])
        time.sleep(0.1)
        _, on2, ever2 = cli.snapshot_state(4)
        assert on2[1] is True
        assert ever2[1] is True
    finally:
        cli.close()
        stop.set()
        srv.close()


def test_apply_mute_mask_block_smooth_fade():
    blk = np.ones((512, 4), dtype=np.float32)
    prev = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    target = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    out, next_g = apply_mute_mask_block(blk, prev, target, fade_samples=128)
    assert np.allclose(next_g, target)
    assert np.allclose(out[:, 0], 1.0)
    assert np.allclose(out[:, 3], 0.0)
    # Ch 1 fades down smoothly from 1 to 0
    assert out[0, 1] > 0.9
    assert out[127, 1] == 0.0
    assert np.allclose(out[128:, 1], 0.0)
    # Ch 2 fades up smoothly from 0 to 1
    assert out[0, 2] == 0.0
    assert np.allclose(out[128:, 2], 1.0)


def test_find_removable_xlive_sessions_sorted_newest(tmp_path):
    import os

    xlive = tmp_path / "X_LIVE"
    old_sess = xlive / "4A000001"
    new_sess = xlive / "5D8D6F6B"
    old_sess.mkdir(parents=True)
    new_sess.mkdir(parents=True)
    (old_sess / "00000001.WAV").write_bytes(b"RIFF")
    (new_sess / "00000001.WAV").write_bytes(b"RIFF")
    os.utime(old_sess, (1000, 1000))
    os.utime(new_sess, (2000, 2000))

    found = find_removable_xlive_sessions(drives=[tmp_path])
    assert found == [new_sess, old_sess]


def test_compute_waveform_peaks(tmp_path):
    import soundfile as sf

    fs = 48000
    t = np.arange(fs * 2) / fs
    x = np.stack([0.6 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 440 * t)], axis=1)
    p = tmp_path / "mix.wav"
    sf.write(p, x, fs, subtype="PCM_16")
    wf = compute_waveform_peaks(p, num_bins=200)
    assert wf.duration_s == 2.0
    assert len(wf.mins) == 200
    assert wf.maxs.max() > 0.35
    assert wf.mins.min() < -0.35
