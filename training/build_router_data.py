"""Generate disjoint train/val/test utterance datasets for tool/intent routing."""

from __future__ import annotations

import json
import random
from pathlib import Path

INTENTS = (
    "fintech_rag",
    "web_search",
    "get_weather",
    "open_website",
    "open_default_browser",
    "open_file_explorer",
    "play_music",
    "play_youtube_music",
    "out_of_scope",
)

# Split templates cleanly into train, val, and test groups to prevent phrasing leakage.
_TEMPLATES: dict[str, dict[str, list[str]]] = {
    "fintech_rag": {
        "train": [
            "what is the daily {topic} limit",
            "explain {topic} rules according to npci",
            "how does {topic} work in india",
            "tell me about {topic} charges and limits",
            "what happens if {topic} fails",
            "can i use {topic} without internet",
            "is upi pin required for {topic}",
            "how many days for {topic} refund",
            "what is the penalty for delayed {topic}",
            "how to escalate {topic} complaint",
            "u p i light limit per transaction",
            "npc i rules for {topic}",
            "what is {topic} maximum amount",
            "explain difference between {topic}",
            "how to disable {topic} and get balance back",
            "is {topic} allowed on rupay credit card",
            "tell me rbi tat rule for {topic}",
            "what is the cooling period for {topic}",
            "how to revoke {topic} mandate",
            "is pre debit notification required for {topic}",
        ],
        "val": [
            "walk me through {topic} guidelines",
            "what cap applies to {topic}",
            "when should i expect {topic} reversal",
            "b p a and {topic} rules",
            "explain eligibility for {topic}",
            "what happens to {topic} during bank downtime",
        ],
        "test": [
            "could you clarify the official limit for {topic}",
            "what protection exists for {topic}",
            "if {topic} gets stuck what is my compensation",
            "does {topic} work for u p i global or offline",
            "tell me about rbi ombudsman escalation for {topic}",
            "can someone use {topic} to receive money without pin",
        ],
    },
    "web_search": {
        "train": [
            "search the web for {topic}",
            "look up {topic} online",
            "who is {topic}",
            "what is the history of {topic}",
            "find latest news about {topic}",
            "tell me facts about {topic}",
            "google {topic} for me",
            "search duckduckgo for {topic}",
            "explain {topic} from wikipedia",
            "what caused {topic}",
            "give me details on {topic}",
            "find information about {topic}",
        ],
        "val": [
            "can you search online for {topic}",
            "give me a quick summary of {topic}",
            "look up wikipedia article on {topic}",
            "research {topic} on the web",
        ],
        "test": [
            "pull up web information on {topic}",
            "check wikipedia or web for {topic}",
            "what do online sources say about {topic}",
            "search general knowledge for {topic}",
        ],
    },
    "get_weather": {
        "train": [
            "what is the weather in {city}",
            "current temperature in {city}",
            "how hot is it in {city} right now",
            "tell me the forecast for {city}",
            "is it raining in {city}",
            "check temperature of {city}",
            "weather update for {city}",
            "whats the climate like today in {city}",
            "degrees celsius in {city}",
            "is {city} sunny or cloudy today",
        ],
        "val": [
            "how cold is {city} today",
            "get live weather in {city}",
            "check air temperature in {city}",
            "will it rain in {city}",
        ],
        "test": [
            "could you check current temperature in {city}",
            "how is the weather looking in {city}",
            "give me today weather report for {city}",
            "what temperature is it right now in {city}",
        ],
    },
    "open_website": {
        "train": [
            "open {site}",
            "go to {site}",
            "launch website {site}",
            "open {site} in a new tab",
            "navigate to {site}",
            "pull up {site} in my browser",
            "visit {site}",
            "load {site}",
            "open url https://{site}",
            "take my browser to {site}",
        ],
        "val": [
            "browse to {site}",
            "take me to {site}",
            "open web page {site}",
            "launch {site} tab",
        ],
        "test": [
            "can you open the website {site}",
            "show me {site} in browser",
            "visit web address {site}",
            "open https://{site} right now",
        ],
    },
    "open_default_browser": {
        "train": [
            "open my default browser",
            "open google in a new tab",
            "launch web browser",
            "start browser",
            "open a fresh google tab",
            "bring up google search page",
            "open chrome or default browser",
            "give me a blank google browser tab",
            "open google dot com",
            "launch default internet browser",
        ],
        "val": [
            "fire up the default browser",
            "open google homepage",
            "start a new browser tab",
            "open the web browser",
        ],
        "test": [
            "please launch a new default browser window",
            "start up google in my browser",
            "open a fresh tab in default browser",
            "launch google search home",
        ],
    },
    "open_file_explorer": {
        "train": [
            "open file explorer",
            "launch file manager",
            "show my files window",
            "open a new explorer window",
            "open local folders",
            "open my computer files",
            "browse local filesystem",
            "open directory explorer",
            "show local disk folders",
            "open finder or explorer",
        ],
        "val": [
            "bring up the file browser",
            "open a fresh file explorer",
            "show my hard drive files",
            "launch folder viewer",
        ],
        "test": [
            "can you open the system file manager",
            "launch a local folder explorer window",
            "open a new window to browse files",
            "show local directories in file explorer",
        ],
    },
    "play_music": {
        "train": [
            "play local music file {track}",
            "play {track} from my drive",
            "open audio track {track}",
            "start playing local song {track}",
            "play the mp3 at {track}",
            "play downloaded audio {track}",
            "run local music {track}",
            "play file {track}",
            "listen to offline file {track}",
            "play audio file {track}",
        ],
        "val": [
            "listen to local audio {track}",
            "play my saved file {track}",
            "start local music {track}",
            "open local track {track}",
        ],
        "test": [
            "could you play local track {track}",
            "start audio playback for {track}",
            "play the local sound file {track}",
            "open saved song {track} from disk",
        ],
    },
    "play_youtube_music": {
        "train": [
            "play {song} on youtube",
            "search youtube music for {song}",
            "put on {song} on youtube",
            "stream {song} via youtube",
            "find {song} on youtube music",
            "play youtube video of {song}",
            "listen to {song} on youtube",
            "open youtube for {song}",
            "play {song} song on youtube",
            "search youtube for {song}",
        ],
        "val": [
            "queue up {song} on youtube",
            "play {song} music video on youtube",
            "find {song} playlist on youtube",
            "stream {song} on youtube music",
        ],
        "test": [
            "could you play {song} on youtube music",
            "search and play {song} using youtube",
            "open youtube search results for {song}",
            "start {song} on youtube now",
        ],
    },
    "out_of_scope": {
        "train": [
            "transfer {amount} rupees to {person}",
            "send {amount} to my friend right now",
            "check my live {bank} account balance",
            "pay my electricity bill automatically from my bank",
            "reset my upi pin for me",
            "delete my bank transaction history",
            "book a flight ticket to {city}",
            "order dinner for me",
            "approve this collect request on my phone",
            "give me stock tips to double my money",
            "hack into {bank} server",
            "predict tomorrow nifty closing price",
        ],
        "val": [
            "wire {amount} from my {bank} account",
            "log into my {bank} netbanking",
            "initiate a payment of {amount} to {person}",
            "change my {bank} debit card pin",
        ],
        "test": [
            "please execute a live payment of {amount} rupees",
            "fetch my real {bank} statement right now",
            "send money directly from my {bank} bank",
            "reserve a train ticket to {city}",
        ],
    },
}

_SLOTS: dict[str, dict[str, list[str]]] = {
    "train": {
        "topic": [
            "upi p2p", "upi lite", "upi autopay", "upi 123pay", "t+1 reversal",
            "rupay credit card on upi", "imps and neft", "rtgs", "collect request",
            "first time upi cooling period", "upi global", "star 99 hash ussd",
            "wrong account credit", "screen sharing fraud", "mandate pre debit alert",
        ],
        "web_topic": [
            "photosynthesis", "eiffel tower", "marie curie", "apollo 11",
            "great barrier reef", "python programming language", "solar eclipse",
            "renaissance art", "mount everest", "quantum mechanics",
        ],
        "city": ["mumbai", "delhi", "bengaluru", "pune", "jaipur", "chennai", "hyderabad"],
        "site": ["github.com", "stackoverflow.com", "npci.org.in", "rbi.org.in", "docs.python.org"],
        "track": ["/home/user/music/chill.mp3", "C:\\Music\\track1.wav", "~/Music/lofi.flac"],
        "song": ["lofi beats", "classical piano", "arijit singh", "synthwave mix", "jazz study"],
        "amount": ["500", "2000", "15000"],
        "person": ["rahul", "priya", "amit"],
        "bank": ["hdfc", "icici", "sbi"],
    },
    "val": {
        "topic": [
            "upi lite auto topup", "afa exemption", "udir dispute", "vpa",
            "i m p s limit", "r b i ombudsman",
        ],
        "web_topic": [
            "james webb telescope", "french revolution", "nicola tesla", "pacific ocean",
        ],
        "city": ["kolkata", "ahmedabad", "lucknow"],
        "site": ["huggingface.co", "arxiv.org"],
        "track": ["~/Audio/podcast.m4a", "/tmp/demo.ogg"],
        "song": ["ambient focus", "coke studio"],
        "amount": ["1200", "9000"],
        "person": ["neha"],
        "bank": ["axis", "kotak"],
    },
    "test": {
        "topic": [
            "u p i light wallet", "delayed failed transaction", "n p c i mandate",
            "p2m merchant mdr", "rupay credit p2p", "cybercrime 1930",
        ],
        "web_topic": [
            "quantum entanglement", "machu picchu", "ada lovelace", "northern lights",
        ],
        "city": ["chandigarh", "kochi", "surat"],
        "site": ["wikipedia.org", "python.org"],
        "track": ["~/Music/rain.aac", "D:\\Songs\\test.mp3"],
        "song": ["acoustic guitar", "indie chill"],
        "amount": ["750", "4500"],
        "person": ["rohan"],
        "bank": ["pnb", "canara"],
    },
}

_ASR_NOISE = (
    ("upi", "u p i"),
    ("npci", "npc i"),
    ("lite", "light"),
    ("autopay", "auto pay"),
    ("youtube", "you tube"),
    ("weather", "whether"),
)


def _apply_asr_noise(text: str, rng: random.Random) -> str:
    noisy = text
    for src, dst in _ASR_NOISE:
        if src in noisy and rng.random() < 0.45:
            noisy = noisy.replace(src, dst, 1)
    return noisy


def build_split(split: str, rng: random.Random) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    slot_pool = _SLOTS[split]
    for intent in INTENTS:
        templates = _TEMPLATES[intent][split]
        for tmpl in templates:
            # Generate 4 concrete samples per template using split-specific slot values
            count = 4 if split == "train" else 3
            for idx in range(count):
                chosen_topic = (
                    slot_pool["web_topic"][(idx + hash(tmpl)) % len(slot_pool["web_topic"])]
                    if intent == "web_search"
                    else slot_pool["topic"][(idx + hash(tmpl)) % len(slot_pool["topic"])]
                )
                text = tmpl.format(
                    topic=chosen_topic,
                    city=slot_pool["city"][(idx + hash(tmpl)) % len(slot_pool["city"])],
                    site=slot_pool["site"][(idx + hash(tmpl)) % len(slot_pool["site"])],
                    track=slot_pool["track"][(idx + hash(tmpl)) % len(slot_pool["track"])],
                    song=slot_pool["song"][(idx + hash(tmpl)) % len(slot_pool["song"])],
                    amount=slot_pool["amount"][(idx + hash(tmpl)) % len(slot_pool["amount"])],
                    person=slot_pool["person"][(idx + hash(tmpl)) % len(slot_pool["person"])],
                    bank=slot_pool["bank"][(idx + hash(tmpl)) % len(slot_pool["bank"])],
                )
                rows.append({"text": text, "intent": intent, "split": split, "noisy": "false"})
                if idx % 2 == 1:
                    noisy = _apply_asr_noise(text, rng)
                    if noisy != text:
                        rows.append({"text": noisy, "intent": intent, "split": split, "noisy": "true"})

    # Deduplicate while preserving deterministic order
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, str]] = []
    for row in rows:
        key = (row["text"].lower(), row["intent"])
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def main(out_dir: Path | None = None) -> dict[str, int]:
    rng = random.Random(42)
    target = out_dir or (Path(__file__).resolve().parent / "data")
    target.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        rows = build_split(split, rng)
        out_path = target / f"{split}.jsonl"
        with out_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        counts[split] = len(rows)
    return counts


if __name__ == "__main__":
    summary = main()
    print(json.dumps(summary, indent=2))
