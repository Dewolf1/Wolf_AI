"""Exercise the native overlay with simulated audio hardware and Qt input."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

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
    panel = SimpleNamespace(samples={}, rendered=Mock(), advance_captions=Mock())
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
        asyncio.run(audio.run(None, SimpleNamespace()))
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


def test_subtitles_wait_for_playback_and_keep_late_words(panel):
    assert not panel.subtitles
    panel.toggle_subtitles()
    panel.queue_caption("first", "Your payment", 2)
    panel.rendered(0)
    panel.advance_captions(2)
    assert panel.caption == ""
    panel.rendered(0.3)
    panel.advance_captions(2)
    assert panel.caption == "Your payment"
    panel.queue_caption("first", "Your payment was reversed.", 3)
    panel.advance_captions(2.9)
    assert panel.caption == "Your payment"
    panel.advance_captions(3)
    assert panel.caption.endswith("was reversed.")
    panel.queue_caption("next", "Next answer", 4)
    panel.advance_captions(4)
    assert panel.caption != "Next answer"
    panel.rendered(0.1)
    panel.advance_captions(4)
    assert panel.caption == "Next answer"
    panel.reset_captions()
    assert not panel.caption and not panel.pending and not panel.heard_segment


@pytest.fixture
def room(voice, monkeypatch):
    room = Mock(connect=AsyncMock(), disconnect=AsyncMock())
    monkeypatch.setattr(voice.rtc, "Room", lambda: room)
    monkeypatch.setattr(voice, "room_credentials", lambda: {"url": "test", "token": "test"})
    return room


def test_missing_worker_never_opens_mic(voice, room, panel, monkeypatch):
    monkeypatch.setattr(voice, "WORKER_TIMEOUT", 0.01)
    mic = Mock()
    monkeypatch.setattr(voice.sd, "RawInputStream", mic)
    with pytest.raises(RuntimeError, match="Start the Wolf voice worker"):
        asyncio.run(voice.conversation(panel))
    mic.assert_not_called()
    room.local_participant.publish_track.assert_not_called()
    room.disconnect.assert_awaited_once()


def test_silent_worker_releases_audio_and_room(voice, room, panel, monkeypatch):
    handlers = {}
    room.on.side_effect = lambda name, callback=None: lambda fn: handlers.update({name: fn})
    room.local_participant.publish_track = AsyncMock()
    source = Mock(aclose=AsyncMock())
    monkeypatch.setattr(voice.rtc, "AudioSource", Mock(return_value=source))
    monkeypatch.setattr(voice.rtc, "LocalAudioTrack", Mock())
    monkeypatch.setattr(voice, "GREETING_TIMEOUT", 0.02)
    stopped = asyncio.Event()

    async def run_devices(source, panel):
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    def subscribe(url, token):
        track = SimpleNamespace(sid="audio", kind=voice.rtc.TrackKind.KIND_AUDIO)
        agent = SimpleNamespace(kind=voice.rtc.ParticipantKind.PARTICIPANT_KIND_AGENT)
        handlers["track_subscribed"](track, None, agent)

    room.connect.side_effect = subscribe
    audio = Mock(play=AsyncMock(), run=run_devices)
    monkeypatch.setattr(voice, "DesktopAudio", lambda: audio)
    with pytest.raises(RuntimeError, match="No reply audio"):
        asyncio.run(voice.conversation(panel))
    assert stopped.is_set()
    source.aclose.assert_awaited_once()
    room.disconnect.assert_awaited_once()


def test_fast_stop_waits_for_native_connect_before_disconnect(voice, room, panel):
    async def run():
        started = asyncio.Event()
        release = asyncio.Event()

        async def connect(url, token):
            started.set()
            await release.wait()

        room.connect.side_effect = connect
        panel.toggle()
        await asyncio.wait_for(started.wait(), 1)
        task = panel.call
        panel.toggle()
        panel.toggle()
        await asyncio.sleep(0)
        room.disconnect.assert_not_called()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        room.disconnect.assert_awaited_once()
        assert panel.call is None

    asyncio.run(run())
