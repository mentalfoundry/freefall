"""Local Live: Live mode with nothing sent to a realtime cloud model.

The realtime backends (Gemini Live, OpenAI Realtime) hear audio, think and
speak in one model. This backend builds the same thing from three parts on
the user's own machines:

    mic PCM -> energy VAD -> speech-to-text on this computer (Parakeet, Whisper)
            -> the planner's model (`provider`, e.g. openwebui:<model>), with the
               conversation so far and the newest frame
            -> spoken words (macOS `say`, played by the client) and actions

It speaks the `LiveBackend` protocol, so the LiveAgent around it is the same as
for Gemini: its tools, the AX resolver, the safety gate and the modes. Local
models are unreliable at native tool calls, so the model answers in plain
lines instead: sentences are said out loud, Freefall command lines become
`act` calls and `check "question?"` lines `check` calls. After its actions run
the model gets their results and a new frame and may go on, up to `max_steps`.

Everything the microphone hears is turned into text on this computer, but only
a sentence that starts with the wake word ("Freefall, open my downloads")
opens a conversation. Then every sentence counts until `conversation_s` of
quiet after Freefall last answered. A stop word ("stop") ends the turn and the
conversation. While Freefall speaks the microphone is not listened to: the
client has no echo cancellation, so it would hear its own voice.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import sys
import tempfile
import time
import uuid
import wave
from typing import Any, AsyncIterator, Awaitable, Callable, Sequence

from ..audio.utterance import clean_transcript, is_stop
from ..audio.vad import EnergyVAD
from ..commands import VERB_ALIASES, VERBS
from ..config import split_spec
from ..redact import redact_provider_text
from ..types import Frame, Message, ToolSpec
from .base import LiveEvent, resample_pcm16

RATE = 24_000
SAY = "/usr/bin/say"

# "Freefall, ...", "Hey Freefall ...", "OK free fall: ..." (speech-to-text writes it many ways).
WAKE = re.compile(r"^\s*(?:(?:hey|hi|ok|okay)[\s,]+)?free[\s-]?fall\b[\s,.!?:;-]*", re.IGNORECASE)

MOD = "ctrl" if sys.platform == "win32" else "cmd"
LOCAL_LIVE_PROMPT = f"""You are Freefall, a voice assistant that sees and uses the user's {"Windows PC" if sys.platform == "win32" else "Mac"}. The user talks to you out loud. Each message is what they just said, with a screenshot of their screen now.

Answer with one item per line:
- Words to say out loud: plain sentences. Keep them short, a few words, like someone helping at the desk. Never read out coordinates.
- Actions: Freefall command lines, run in order:
    click @"target"    double @"target"    scroll @"target" 0 5    type "text"
    press enter        press {MOD}+a         open "Safari"           wait 500
  @"target" is a short description of something visible ("search field", "Send button", "second result"); Freefall finds it. Never write pixel coordinates.
  To fill a field: click @"the field", then type "text", then press enter if it should submit.
- check "question?": a yes/no question about the screen, to confirm something worked.

After your actions run you get their results and a new screenshot: then say what happened, or act again. When nothing is left to do, answer with words only. If the request is unclear, ask a short question. If the user is just talking to you, answer in words."""

COMMAND_VERBS = frozenset(VERBS) | frozenset(VERB_ALIASES)
# Only the command forms: prose such as "Done, it is open." or "Check your mail
# first." is said as it is.
_CHECK = re.compile(r'^check\s*:?\s*"(.+)"\s*$', re.IGNORECASE)
_SAY = re.compile(r'^say\s*:?\s*"(.*)"\s*$', re.IGNORECASE)
_DONE = re.compile(r'^done(?:\s*:?\s*"(.*)")?\s*$', re.IGNORECASE)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def strip_wake(text: str) -> tuple[bool, str]:
    """(said the wake word, the rest of the sentence)."""
    m = WAKE.match(text or "")
    return (True, text[m.end() :].strip()) if m else (False, (text or "").strip())


def classify(line: str) -> tuple[str, str]:
    """One line of the model's answer -> ("say" | "act" | "check" | "done" | "", text)."""
    s = _BULLET.sub("", line.strip()).strip("`").strip()
    if not s:
        return "", ""
    if m := _CHECK.match(s):
        return "check", m.group(1).strip()
    if m := _DONE.match(s):
        return "done", (m.group(1) or "").strip()
    if m := _SAY.match(s):
        return "say", m.group(1).strip()
    first = s.split(maxsplit=1)[0].lower().rstrip(":")
    if first in COMMAND_VERBS:
        return "act", s
    return "say", s


async def say_pcm(text: str, rate: int = RATE) -> bytes:
    """PCM16 mono speech for `text` from macOS `say` (the system voice, on this
    Mac). b"" where there is no `say` or it fails: the reply is then written only.
    The text goes in on stdin, so it can never be read as an option."""
    if sys.platform != "darwin" or not os.path.exists(SAY) or not text.strip():
        return b""
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "reply.wav")
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                SAY,
                "--file-format=WAVE",
                f"--data-format=LEI16@{rate}",
                "-o",
                out,
                "-f",
                "-",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            async with asyncio.timeout(20):  # never wait_for (tests/test_no_wait_for.py)
                await proc.communicate(text.encode("utf-8"))
        except (OSError, TimeoutError):
            if proc is not None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
            return b""
        if proc.returncode != 0:
            return b""
        try:
            with wave.open(out, "rb") as w:
                if w.getsampwidth() != 2 or w.getnchannels() != 1:
                    return b""
                pcm = w.readframes(w.getnframes())
                return resample_pcm16(pcm, w.getframerate(), rate)
        except (OSError, wave.Error, EOFError):
            return b""


class LocalLiveBackend:
    max_fps = 1.0
    audio_rate = RATE
    prefers_crops = False

    def __init__(
        self,
        provider_spec: str,
        *,
        stt,
        provider,
        speak: bool = False,
        synth: Callable[[str], Awaitable[bytes]] = say_pcm,
        silence_ms: int = 500,
        conversation_s: float = 20.0,
        max_steps: int = 6,
        history: int = 20,
        settle_s: float = 0.8,
        echo_margin_s: float = 0.4,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.provider_spec = provider_spec
        self.model = provider_spec
        self.name = f"local:{provider_spec}"
        self.stt = stt
        self.provider = provider
        self.speak = speak
        self.synth = synth
        # Below 500 ms the VAD cuts off words said after a short pause (audio/vad.py).
        self.silence_ms = max(500, silence_ms)
        self.conversation_s = conversation_s
        self.max_steps = max_steps
        self.history_len = history
        self.settle_s = settle_s
        self.echo_margin_s = echo_margin_s
        self.clock = clock
        self.q: asyncio.Queue[LiveEvent | None] = asyncio.Queue()
        self.vad = EnergyVAD(rate=RATE, hangover_ms=self.silence_ms)
        self.history: list[Message] = []
        self.frame: Frame | None = None
        self.open_until = -1e9  # conversation open while clock() < this
        self.mute_until = -1e9  # mic ignored while Freefall speaks
        self.turn: asyncio.Task | None = None
        self.pending: dict[str, asyncio.Future] = {}
        self.jobs: set[asyncio.Task] = set()
        self.heard: list[str] = []  # every accepted sentence (tests, traces)
        self.closed = False

    # ------------------------------------------------------------ LiveBackend
    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        # The realtime prompt describes JSON tools; a local model gets plain lines.
        self.history = []

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        if rate != RATE:
            pcm = resample_pcm16(pcm, rate, RATE)
        if self.clock() < self.mute_until:
            pcm = bytes(len(pcm))  # its own voice: let the VAD close on quiet instead
        for ev in self.vad.feed(pcm, emit_speech=False):
            if ev.kind == "start":
                await self.q.put(LiveEvent("activity", active=True))
            elif ev.kind == "end":
                await self.q.put(LiveEvent("activity", active=False))
                self._spawn(self._utterance(ev.pcm))

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        self.frame = frame
        return True

    async def send_text(self, text: str) -> None:
        # A note from Freefall (a delegated task ended), not the user: context only.
        self.history.append(Message("user", text))

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        fut = self.pending.pop(call_id, None)
        if fut is not None and not fut.done():
            fut.set_result(result)

    async def events(self) -> AsyncIterator[LiveEvent]:
        while True:
            ev = await self.q.get()
            if ev is None:
                return
            yield ev

    async def close(self) -> None:
        self.closed = True
        for t in [self.turn, *self.jobs]:
            if t is not None and not t.done():
                t.cancel()
        await self.q.put(None)

    # ------------------------------------------------------------- listening
    def _spawn(self, coro) -> None:
        t = asyncio.create_task(coro)
        self.jobs.add(t)
        t.add_done_callback(self.jobs.discard)

    @property
    def conversation_open(self) -> bool:
        return (self.turn is not None and not self.turn.done()) or self.clock() < self.open_until

    async def _utterance(self, pcm: bytes) -> None:
        try:
            text = clean_transcript(await self.stt.transcribe(pcm, RATE))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.q.put(LiveEvent("error", text=f"speech-to-text: {type(exc).__name__}"))
            return
        if text:
            await self.hear(text)

    async def hear(self, text: str) -> None:
        """One sentence the user said."""
        woke, rest = strip_wake(text)
        if not (woke or self.conversation_open):
            return  # not for Freefall: background talk, a call, the TV
        if is_stop(rest or text):
            await self.q.put(LiveEvent("transcript_in", text=text, final=True))
            self._cancel_turn()
            self.open_until = -1e9
            return
        self.heard.append(rest)
        await self.q.put(LiveEvent("transcript_in", text=rest or text, final=True))
        self._cancel_turn()
        self.open_until = self.clock() + self.conversation_s
        if not rest:
            await self._say("Yes?")
            await self.q.put(LiveEvent("turn_complete"))
            self.open_until = self.clock() + self.conversation_s
            return
        self.turn = asyncio.create_task(self._run_turn(rest))

    def _cancel_turn(self) -> None:
        if self.turn is not None and not self.turn.done():
            self.turn.cancel()
        if self.pending:
            ids = list(self.pending)
            for fut in self.pending.values():
                if not fut.done():
                    fut.cancel()
            self.pending.clear()
            self.q.put_nowait(LiveEvent("tool_cancel", args={"ids": ids}))
        self.turn = None

    # ---------------------------------------------------------------- a turn
    async def _run_turn(self, said: str) -> None:
        note = said
        try:
            for _ in range(self.max_steps):
                reply = await self._ask(note)
                if reply is None:
                    return
                results, acted = await self._carry_out(reply)
                if not acted:
                    break
                await asyncio.sleep(self.settle_s)  # let the screen show what the actions did
                note = "Results:\n" + "\n".join(results) + "\nThe screenshot shows the screen now."
            await self.q.put(LiveEvent("turn_complete"))
        except asyncio.CancelledError:
            raise  # stopped or replaced: whoever cancelled it decides about the conversation
        except Exception as exc:
            await self.q.put(LiveEvent("error", text=f"{type(exc).__name__}: {exc}"[:200]))
        self.open_until = self.clock() + self.conversation_s

    async def _ask(self, note: str) -> str | None:
        self.history.append(Message("user", note))
        msgs = [Message("system", LOCAL_LIVE_PROMPT), *self.history[-self.history_len :]]
        images = [self.frame] if self.frame is not None else []
        text = ""
        try:
            async for chunk in self.provider.stream(msgs, images=images, max_tokens=400):
                text += chunk
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            reason = redact_provider_text(f"{type(exc).__name__}: {exc}")[:200]
            await self.q.put(LiveEvent("error", text=reason))
            await self._say("The model did not answer.")
            await self.q.put(LiveEvent("turn_complete"))
            return None
        self.history.append(Message("assistant", text.strip()))
        return text

    async def _carry_out(self, reply: str) -> tuple[list[str], bool]:
        """Say the sentences and run the actions in order. Returns (results, acted)."""
        results: list[str] = []
        acted = False
        batch: list[str] = []

        async def flush() -> bool:
            nonlocal acted
            if not batch:
                return True
            lines = list(batch)
            batch.clear()
            acted = True
            r = await self._call("act", {"lines": lines})
            ok = bool(r.get("ok"))
            results.append(f"- {'; '.join(lines)}: " + ("ok" if ok else f"failed: {r.get('error', 'no result')}"))
            return ok

        for line in reply.splitlines():
            kind, text = classify(line)
            if kind == "act":
                batch.append(text)
                continue
            if not await flush():
                break
            if kind == "say" or (kind == "done" and text):
                await self._say(text)
            elif kind == "check":
                acted = True
                r = await self._call("check", {"question": text})
                results.append(f'- check "{text}": {r.get("answer") or r.get("error", "no answer")}')
            elif kind == "done":
                break
        else:
            await flush()
        return results, acted

    async def _call(self, name: str, args: dict[str, Any]) -> dict:
        call_id = uuid.uuid4().hex
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self.pending[call_id] = fut
        await self.q.put(LiveEvent("tool_call", call_id=call_id, name=name, args=args))
        return await fut

    async def _say(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        await self.q.put(LiveEvent("transcript_out", text=text + " "))
        if not self.speak:
            return
        pcm = await self.synth(text)
        if not pcm:
            return
        seconds = len(pcm) / 2 / RATE
        # Not listened to until it has finished speaking (plus the room's echo).
        start = max(self.clock(), self.mute_until)
        self.mute_until = start + seconds + self.echo_margin_s
        step = RATE * 2 // 5  # 200 ms chunks
        for i in range(0, len(pcm), step):
            await self.q.put(LiveEvent("audio_out", audio=pcm[i : i + step]))


def create(model: str, config, **kw) -> LocalLiveBackend:
    """`local` uses the planner's model (config.provider); `local:<spec>` another one.
    Speech-to-text must stay on this computer: the point of Local Live is that
    the voice is never streamed to a cloud model."""
    from ..audio.stt import make_stt, voice_stays_local
    from ..providers import get_provider

    if not voice_stays_local(config):
        raise ValueError(
            "Local Live needs speech-to-text on this computer: download a speech model "
            "(Settings > Voice) or use whisper-local"
        )
    spec = model or config.provider
    if split_spec(spec)[0] in ("fake", "local"):
        raise ValueError(f"Local Live needs a real model, not {spec!r}")
    return LocalLiveBackend(
        spec,
        stt=make_stt(config.stt, config),
        provider=get_provider(spec, config),
        speak=bool(kw.get("speak", False)),
        silence_ms=int(kw.get("silence_ms") or 500),
    )
