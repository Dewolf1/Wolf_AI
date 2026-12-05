"""Compatibility shim for legacy imports; use wolf_ai.prompts directly."""

from wolf_ai.prompts import AGENT_INSTRUCTION, SESSION_INSTRUCTION

__all__ = ["AGENT_INSTRUCTION", "SESSION_INSTRUCTION"]
