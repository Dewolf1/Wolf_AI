"""Analyze turn logs and benchmark outputs to surface worst failure cases."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wolf_ai.config import get_settings  # noqa: E402
from wolf_ai.logging_utils import TurnLogger  # noqa: E402


def summarize_logs(log_path: Path) -> dict:
    logger = TurnLogger(log_path)
    turns = logger.read_all()
    if not turns:
        return {"total_turns": 0, "failures": [], "summary": {}}

    route_counts = Counter(t.get("route_intent", "unknown") for t in turns)
    error_turns = [t for t in turns if t.get("error")]
    ungrounded_turns = [t for t in turns if t.get("grounded") is False]
    abstained_turns = [t for t in turns if t.get("abstained") is True]
    cache_hits = sum(1 for t in turns if t.get("cache_hit") is True)
    pii_scrubbed = sum(1 for t in turns if t.get("pii_detected"))

    slowest = sorted(turns, key=lambda t: float(t.get("total_ms", 0.0)), reverse=True)[:5]

    return {
        "total_turns": len(turns),
        "error_count": len(error_turns),
        "ungrounded_count": len(ungrounded_turns),
        "abstained_count": len(abstained_turns),
        "cache_hits": cache_hits,
        "pii_scrubbed_turns": pii_scrubbed,
        "route_distribution": dict(route_counts),
        "worst_failures": [
            {
                "turn_id": t.get("turn_id"),
                "query": t.get("redacted_query"),
                "route": t.get("route_intent"),
                "error": t.get("error"),
                "grounded": t.get("grounded"),
            }
            for t in (error_turns + ungrounded_turns)[:10]
        ],
        "slowest_turns": [
            {
                "turn_id": t.get("turn_id"),
                "query": t.get("redacted_query"),
                "total_ms": t.get("total_ms"),
                "route": t.get("route_intent"),
            }
            for t in slowest
        ],
    }


def main() -> None:
    settings = get_settings()
    summary = summarize_logs(settings.turn_log_path)
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "failure_analysis.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

