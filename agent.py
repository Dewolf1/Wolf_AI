"""LiveKit voice entrypoint supporting Realtime S2S and Modular Silero-VAD Pipeline modes."""

from __future__ import annotations

import logging
import time
from typing import Any

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentSession, RoomInputOptions
from livekit.plugins import google, noise_cancellation, silero
from tools import (
    get_weather,
    open_default_browser,
    open_file_explorer,
    open_website,
    play_music,
    play_youtube_music,
    search_fintech_knowledge,
    search_web,
)
from wolf_ai.config import Settings, get_settings
from wolf_ai.prompts import SESSION_INSTRUCTION, get_system_instruction

load_dotenv()
logger = logging.getLogger(__name__)


def default_tools() -> list[Any]:
    """Return the full LiveKit function toolset for Wolf AI."""
    return [
        search_fintech_knowledge,
        open_default_browser,
        get_weather,
        open_website,
        play_music,
        play_youtube_music,
        search_web,
        open_file_explorer,
    ]


class Assistant(Agent):
    """Wolf AI LiveKit Agent parameterized by persona and LLM/Realtime backend."""

    def __init__(
        self,
        *,
        tools: list[Any] | None = None,
        persona_mode: str = "fintech",
        llm: Any | None = None,
    ) -> None:
        super().__init__(
            instructions=get_system_instruction(persona_mode),
            llm=llm or google.beta.realtime.RealtimeModel(voice="charon"),
            tools=tools if tools is not None else default_tools(),
        )


def build_agent_and_session(
    settings: Settings | None = None,
) -> tuple[Assistant, AgentSession]:
    """Build Assistant and AgentSession for either 'realtime' or modular 'pipeline' mode."""
    cfg = settings or get_settings()
    voice_mode = cfg.voice_mode.strip().lower()
    tools = default_tools()

    if voice_mode == "pipeline":
        vad = silero.VAD.load(
            min_speech_duration=0.05,
            min_silence_duration=0.45,
            activation_threshold=0.5,
        )
        llm = google.LLM(model=cfg.llm_model, temperature=0.1)
        stt = google.STT(languages="en-IN", interim_results=True)
        tts = google.TTS(language="en-IN")
        assistant = Assistant(tools=tools, persona_mode=cfg.persona_mode, llm=llm)
        session = AgentSession(
            vad=vad,
            stt=stt,
            llm=llm,
            tts=tts,
            turn_handling={"endpointing": {"min_delay": 0.4, "max_delay": 2.0}},
        )
        return assistant, session

    # Default: Google Realtime Speech-to-Speech mode
    realtime_llm = google.beta.realtime.RealtimeModel(voice="charon")
    assistant = Assistant(tools=tools, persona_mode=cfg.persona_mode, llm=realtime_llm)
    session = AgentSession()
    return assistant, session


async def entrypoint(ctx: agents.JobContext) -> None:
    """LiveKit worker entrypoint with dual voice mode and latency instrumentation."""
    cfg = get_settings()
    t_boot = time.perf_counter()
    assistant, session = build_agent_and_session(cfg)
    logger.info(
        "Initialized Wolf AI voice agent (voice_mode=%s, persona=%s) in %.1fms",
        cfg.voice_mode,
        cfg.persona_mode,
        (time.perf_counter() - t_boot) * 1000.0,
    )

    await session.start(
        room=ctx.room,
        agent=assistant,
        room_input_options=RoomInputOptions(
            video_enabled=True,
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    await ctx.connect()
    await session.generate_reply(instructions=SESSION_INSTRUCTION)


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
