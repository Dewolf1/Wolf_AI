"""Exercise the native overlay with simulated audio hardware and Qt input."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def voice():
    pytest.importorskip("sounddevice")
    from overlay import voice

    return voice


@pytest.fixture
def panel(voice, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt5")
    from overlay.desktop import Panel, QApplication

    app = QApplication.instance() or QApplication([])
    widget = Panel()
    yield widget
    widget.close()
    app.processEvents()


def test_callback_keeps_recent_mic_samples_and_observes_playout(voice, monkeypatch):
    audio = voice.DesktopAudio()
    block = bytes([12]) * voice.BLOCK_BYTES
    out = bytearray(voice.BLOCK_BYTES)
    timing = SimpleNamespace(currentTime=1, inputBufferAdcTime=0.99, outputBufferDacTime=1.08)
    monkeypatch.setattr(voice, "monotonic", lambda: 10)
    for _ in range(100):
        audio.record(audio.silence, voice.BLOCK_SAMPLES, timing, None)
        audio.render(out, voice.BLOCK_SAMPLES, timing, None)
    assert out == audio.silence
    assert not audio.played
    audio.output.append(block)
    audio.render(out, voice.BLOCK_SAMPLES, timing, None)
    audio.record(block, voice.BLOCK_SAMPLES, timing, None)
    assert len(audio.input) == audio.input.maxlen
    assert audio.input[-1][0] == block
    assert out == block
    assert audio.played.popleft() == (pytest.approx(10.08), block)


def test_slow_device_preserves_speaker_time_and_bounds_echo_delay(voice, monkeypatch):
    audio = voice.DesktopAudio()
    monkeypatch.setattr(voice, "monotonic", lambda: 10)
    timing = SimpleNamespace(currentTime=1, inputBufferAdcTime=0.95, outputBufferDacTime=1.6)
    audio.output.append(bytes([1]) * voice.BLOCK_BYTES)
    audio.render(bytearray(voice.BLOCK_BYTES), voice.BLOCK_SAMPLES, timing, None)
    audio.record(audio.silence, voice.BLOCK_SAMPLES, timing, None)
    assert audio.played[0][0] == pytest.approx(10.6)
    echo_ms = audio.input[0][1]
    assert echo_ms == 500
    audio.apm.set_stream_delay_ms(echo_ms)


def test_voice_levels_follow_device_clock(voice, monkeypatch):
    audio = voice.DesktopAudio()
    panel = SimpleNamespace(samples={}, rendered=Mock())
    audio.played.append((7.5, bytes([12]) * voice.BLOCK_BYTES))
    now = 7.0
    monkeypatch.setattr(voice, "monotonic", lambda: now)

    async def run():
        nonlocal now
        task = asyncio.create_task(audio.capture(None, panel))
        await asyncio.sleep(0)
        panel.rendered.assert_not_called()
        now = 7.5
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        panel.rendered.assert_called_once()
        assert panel.rendered.call_args.args[0] > 0

    asyncio.run(run())


def test_stalled_device_restarts_once_and_releases_both_streams(voice, monkeypatch):
    audio = voice.DesktopAudio()
    streams = [Mock() for _ in range(4)]
    monkeypatch.setattr(voice.sd, "RawInputStream", Mock(side_effect=streams[::2]))
    monkeypatch.setattr(voice.sd, "RawOutputStream", Mock(side_effect=streams[1::2]))
    monkeypatch.setattr(voice, "sys", SimpleNamespace(platform="test"))
    monkeypatch.setattr(voice, "DEVICE_TIMEOUT", 0)
    with pytest.raises(RuntimeError, match="Audio device stopped"):
        asyncio.run(audio.run(None, None))
    for stream in streams:
        stream.start.assert_called_once()
        stream.close.assert_called_once()


@pytest.mark.parametrize("native", [True, False])
def test_drag_does_not_toggle_mic(panel, native, monkeypatch):
    from PyQt5.QtCore import QPoint, Qt

    toggle = Mock()
    handle = Mock()
    handle.startSystemMove.return_value = native
    monkeypatch.setattr(panel, "windowHandle", lambda: handle)
    monkeypatch.setattr(panel, "toggle", toggle)
    event = Mock()
    event.button.return_value = event.buttons.return_value = Qt.LeftButton
    start = panel.pos()
    event.globalPos.return_value = QPoint(100, 100)
    panel.mousePressEvent(event)
    event.globalPos.return_value = QPoint(140, 120)
    panel.mouseMoveEvent(event)
    panel.mouseReleaseEvent(event)
    handle.startSystemMove.assert_called_once()
    toggle.assert_not_called()
    if not native:
        assert panel.pos() == start + QPoint(40, 20)
    panel.mousePressEvent(event)
    panel.mouseReleaseEvent(event)
    toggle.assert_called_once()
