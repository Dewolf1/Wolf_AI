"""LiveKit session and bounded full-duplex audio for Wolf's desktop client."""

import asyncio
import os
import sys
from collections import deque
from contextlib import AsyncExitStack, ExitStack
from datetime import timedelta
from time import monotonic
from uuid import uuid4

import numpy as np
import sounddevice as sd
from livekit import api, rtc

SAMPLE_RATE = 48000
BLOCK_SAMPLES = SAMPLE_RATE // 100  # 10 ms for LiveKit echo cancellation
BLOCK_BYTES = BLOCK_SAMPLES * 2  # mono signed 16-bit PCM
MAX_ECHO_DELAY_MS = 500  # LiveKit's audio processor rejects larger delays.
DEVICE_TIMEOUT = 1.5
WORKER_TIMEOUT = 15
GREETING_TIMEOUT = 25


async def finish_before_cancel(operation):
    """Let native operations finish registering their resources before teardown."""
    task = asyncio.create_task(operation)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise


def room_credentials() -> dict[str, str]:
    url, key, secret = (
        os.getenv(name) for name in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
    )
    if not all((url, key, secret)):
        raise ValueError("Set LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET in .env.")
    room = f"wolf-overlay-{uuid4().hex}"
    token = (
        api.AccessToken(key, secret)
        .with_identity("desktop")
        .with_ttl(timedelta(minutes=5))
        .with_grants(api.VideoGrants(room=room, room_join=True, can_publish_sources=["microphone"]))
        .to_jwt()
    )
    return {"url": url, "token": token}


class DesktopAudio:
    """Exchange 10 ms mono blocks without scheduling work from the audio thread."""

    def __init__(self):
        self.input = deque(maxlen=20)
        self.output = deque(maxlen=60)
        self.silence = bytes(BLOCK_BYTES)
        self.apm = rtc.AudioProcessingModule(
            echo_cancellation=True,
            noise_suppression=True,
            high_pass_filter=True,
            auto_gain_control=True,
        )
        self.played = deque(maxlen=200)
        self.reverse = deque(maxlen=20)
        self.output_delay = 0
        self.last_output = 0

    def record(self, indata, frames, timing, status):
        round_trip = self.output_delay + max(0, timing.currentTime - timing.inputBufferAdcTime)
        echo_ms = round(min(MAX_ECHO_DELAY_MS, round_trip * 1000))
        self.input.append((bytes(indata), echo_ms))

    def render(self, outdata, frames, timing, status):
        # A track may be removed while PortAudio is pulling its next block.
        try:
            block = self.output.popleft()
        except IndexError:
            block = self.silence
        outdata[:] = block
        self.output_delay = max(0, timing.outputBufferDacTime - timing.currentTime)
        self.last_output = monotonic()
        self.reverse.append(block)
        if block is not self.silence:
            self.played.append((self.last_output + self.output_delay, block))

    @staticmethod
    async def start_device(stack, factory, callback):
        def start():
            stream = factory(
                samplerate=SAMPLE_RATE,
                blocksize=BLOCK_SAMPLES,
                channels=1,
                dtype="int16",
                callback=callback,
            )
            stack.callback(stream.close)
            stream.start()

        await finish_before_cancel(asyncio.to_thread(start))

    async def play(self, track):
        stream = rtc.AudioStream(
            track, sample_rate=SAMPLE_RATE, num_channels=1, frame_size_ms=10, capacity=60
        )
        try:
            async for packet in stream:
                block = packet.frame.data.tobytes()
                if len(block) == BLOCK_BYTES:
                    self.output.append(block)
        finally:
            self.output.clear()
            await stream.aclose()

    async def run(self, source, panel):
        # Opening a Bluetooth mic can replace the active output device.
        # Restart once on the new profile if the old callback stops arriving.
        for _ in range(2):
            stack = ExitStack()
            try:
                await self.start_device(stack, sd.RawInputStream, self.record)
                if sys.platform.startswith("linux"):
                    # PipeWire reconfigures Bluetooth headsets when capture begins.
                    await asyncio.sleep(1)
                await self.start_device(stack, sd.RawOutputStream, self.render)
                self.input.clear()
                await self.capture(source, panel)
            finally:
                await asyncio.to_thread(stack.close)
                self.input.clear()
                self.reverse.clear()
                self.played.clear()
        raise RuntimeError(
            "Audio device stopped. Check your mic and speakers, then click to retry."
        )

    async def capture(self, source, panel):
        last_input = monotonic()
        self.last_output = last_input
        panel.status = "Listening"
        while monotonic() - min(last_input, self.last_output) < DEVICE_TIMEOUT:
            now = monotonic()
            while self.played and self.played[0][0] <= now:
                _, block = self.played.popleft()
                panel.rendered(audio_level(block))
            panel.advance_captions(now)
            if not self.input:
                await asyncio.sleep(0.005)
                continue
            mic, echo_ms = self.input.popleft()
            speaker = self.reverse.popleft() if self.reverse else self.silence
            last_input = now
            self.apm.set_stream_delay_ms(echo_ms)
            self.apm.process_reverse_stream(rtc.AudioFrame(speaker, SAMPLE_RATE, 1, BLOCK_SAMPLES))
            frame = rtc.AudioFrame(mic, SAMPLE_RATE, 1, BLOCK_SAMPLES)
            self.apm.process_stream(frame)
            panel.samples["You"] = (audio_level(frame.data), now)
            async with asyncio.timeout(DEVICE_TIMEOUT):
                await source.capture_frame(frame)


def audio_level(data):
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    return min(1, float(np.sqrt(np.mean(samples * samples))) * 9 / 32768)


async def conversation(panel):
    credentials = room_credentials()
    room = rtc.Room()
    audio = DesktopAudio()
    players = {}
    done = asyncio.Event()
    ready = asyncio.Event()
    tasks = set()
    failures = []
    latest_reader = None

    def disconnected(*_):
        done.set()
        ready.set()

    def spawn(coro):
        task = asyncio.create_task(coro)
        tasks.add(task)

        def complete(t):
            tasks.discard(t)
            if not t.cancelled() and (exc := t.exception()):
                failures.append(exc)
                done.set()

        task.add_done_callback(complete)
        return task

    async with AsyncExitStack() as stack:

        @room.on("track_subscribed")
        def subscribed(track, publication, participant):
            if (
                participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT
                and track.kind == rtc.TrackKind.KIND_AUDIO
            ):
                ready.set()
                players[track.sid] = spawn(audio.play(track))

        @room.on("track_unsubscribed")
        def unsubscribed(track, publication, participant):
            if task := players.pop(track.sid, None):
                task.cancel()

        @room.on("participant_attributes_changed")
        def attributes(changed, participant):
            if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT and panel.status in (
                "Listening",
                "Thinking",
            ):
                panel.status = (
                    "Thinking"
                    if participant.attributes.get("lk.agent.state") == "thinking"
                    else "Listening"
                )

        @room.on("participant_disconnected")
        def left(participant):
            if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
                disconnected()

        room.on("disconnected", disconnected)

        async def read_caption(reader, who):
            nonlocal latest_reader
            sender = room.remote_participants.get(who)
            if not sender or sender.kind != rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
                reader.close()
                return
            segment = (reader.info.attributes or {}).get("lk.segment_id", reader.info.stream_id)
            latest_reader = reader
            text = ""
            try:
                async for chunk in reader:
                    text += chunk
                    if latest_reader is reader:
                        # LiveKit paces the transcript at the worker. Add only
                        # what is still queued for local speaker playback.
                        queued = len(audio.output) * BLOCK_SAMPLES / SAMPLE_RATE
                        panel.queue_caption(
                            segment, text, monotonic() + queued + audio.output_delay
                        )
            finally:
                reader.close()

        room.register_text_stream_handler(
            "lk.transcription", lambda reader, who: spawn(read_caption(reader, who))
        )
        try:
            stack.push_async_callback(room.disconnect)
            # Cancelling connect before the room-ready acknowledgement can
            # strand the native LiveKit event queue during a fast second click.
            await finish_before_cancel(room.connect(credentials["url"], credentials["token"]))
            panel.status = "Waiting for Wolf"
            try:
                await asyncio.wait_for(ready.wait(), WORKER_TIMEOUT)
            except TimeoutError as exc:
                raise RuntimeError(
                    "Start the Wolf voice worker, then click the logo to retry."
                ) from exc
            if done.is_set():
                raise RuntimeError("Wolf disconnected. Click the logo to reconnect.")
            panel.status = "Starting audio"
            source = rtc.AudioSource(SAMPLE_RATE, 1, queue_size_ms=100)
            stack.push_async_callback(source.aclose)
            mic = rtc.LocalAudioTrack.create_audio_track("microphone", source)
            await finish_before_cancel(
                room.local_participant.publish_track(
                    mic, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
                )
            )
            spawn(audio.run(source, panel))
            try:
                await asyncio.wait_for(done.wait(), GREETING_TIMEOUT)
            except TimeoutError:
                if not panel.last_voice:
                    raise RuntimeError(
                        "No reply audio from Wolf. Check the worker and retry."
                    ) from None
                await done.wait()
            if failures:
                raise failures[0]
            raise RuntimeError("Wolf disconnected. Click the logo to reconnect.")
        finally:
            room.off("track_unsubscribed", unsubscribed)
            room.off("track_subscribed", subscribed)
            room.unregister_text_stream_handler("lk.transcription")
            pending = tuple(tasks)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
