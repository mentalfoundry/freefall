"""Local Live (live/local.py): speech-to-text on this computer, the planner's
model and macOS speech as a Live backend. Offline: scripted model and STT."""

import asyncio

import pytest
from test_live import local_session, silence, tone

from freefall.config import Config
from freefall.live import local
from freefall.live.local import LocalLiveBackend, classify, strip_wake


class ScriptedModel:
    """Answers each call with the next reply; records what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.calls.append((list(messages), list(images)))
        reply = self.replies.pop(0) if self.replies else "OK."
        for part in reply.split("\n"):
            yield part + "\n"


class ListSTT:
    name = "fake"

    def __init__(self, *texts):
        self.texts = list(texts)

    async def transcribe(self, pcm, rate):
        return self.texts.pop(0) if self.texts else ""


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


async def no_voice(text):
    return b""


def backend(*replies, speak=False, synth=no_voice, clock=None, stt=None):
    return LocalLiveBackend(
        "openwebui:llava",
        stt=stt or ListSTT(),
        provider=ScriptedModel(*replies),
        speak=speak,
        synth=synth,
        settle_s=0,
        clock=clock or Clock(),
    )


async def drain(b, *, answer=lambda ev: {"ok": True, "done": ev.args.get("lines", [])}, until="turn_complete"):
    """Events until `until`, answering every tool call like the LiveAgent would."""
    seen = []
    while True:
        ev = await asyncio.wait_for(b.q.get(), timeout=2)
        seen.append(ev)
        if ev.kind == "tool_call":
            await b.send_tool_result(ev.call_id, ev.name, answer(ev))
        if ev.kind == until:
            return seen


# ---------------------------------------------------------------- wake word


@pytest.mark.parametrize(
    "said, rest",
    [
        ("Freefall, open my downloads", "open my downloads"),
        ("Free fall open Safari.", "open Safari."),
        ("hey Freefall: what's on screen?", "what's on screen?"),
        ("OK free-fall", ""),
    ],
)
def test_the_wake_word_starts_a_sentence(said, rest):
    assert strip_wake(said) == (True, rest)


@pytest.mark.parametrize("said", ["open my downloads", "I love freefall rides", "freefalling is fun"])
def test_without_the_wake_word_first_nothing_wakes(said):
    assert strip_wake(said)[0] is False


def test_background_talk_is_never_sent_to_the_model():
    async def run():
        b = backend()
        await b.hear("close that window please")
        await asyncio.sleep(0)
        return b

    b = asyncio.run(run())
    assert b.q.empty() and b.provider.calls == [] and b.heard == []


# ---------------------------------------------------------------- replies


@pytest.mark.parametrize(
    "line, want",
    [
        ('click @"search field"', ("act", 'click @"search field"')),
        ("- press enter", ("act", "press enter")),
        ('type "Jev"', ("act", 'type "Jev"')),
        ('check "Is the file open?"', ("check", "Is the file open?")),
        ('say "On it."', ("say", "On it.")),
        ("Sure, opening it.", ("say", "Sure, opening it.")),
        ('done "Opened it."', ("done", "Opened it.")),
        ("```", ("", "")),
        ("", ("", "")),
    ],
)
def test_each_line_is_speech_an_action_or_a_check(line, want):
    assert classify(line) == want


def test_a_turn_says_acts_then_reports_with_the_results_and_a_new_screen():
    async def run():
        b = backend('Searching.\nclick @"search field"\ntype "Jev"\npress enter', "Done, here are the results.")
        b.frame = object()
        await b.hear("Freefall, search for Jev")
        return b, await drain(b)

    b, events = asyncio.run(run())
    said = [e.text.strip() for e in events if e.kind == "transcript_out"]
    calls = [e for e in events if e.kind == "tool_call"]
    assert [e.text for e in events if e.kind == "transcript_in"] == ["search for Jev"]
    assert said == ["Searching.", "Done, here are the results."]
    assert len(calls) == 1 and calls[0].name == "act"
    assert calls[0].args["lines"] == ['click @"search field"', 'type "Jev"', "press enter"]
    first, second = b.provider.calls
    assert first[0][-1].content == "search for Jev" and first[1]  # the sentence, with the screen
    assert second[0][-1].content.startswith("Results:") and "ok" in second[0][-1].content
    assert first[0][0].role == "system" and '@"target"' in first[0][0].content


def test_a_failed_action_stops_the_batch_and_the_model_hears_why():
    async def run():
        b = backend('click @"Send"\npress enter', "It did not work.")
        await b.hear("Freefall, send it")
        return b, await drain(b, answer=lambda ev: {"ok": False, "error": "denied: not confirmed"})

    b, events = asyncio.run(run())
    assert "failed: denied: not confirmed" in b.provider.calls[1][0][-1].content
    assert [e.text.strip() for e in events if e.kind == "transcript_out"] == ["It did not work."]


def test_a_check_line_asks_the_check_tool():
    async def run():
        b = backend('check "Is Downloads open?"', "Yes, it is open.")
        await b.hear("Freefall, is Downloads open?")
        return b, await drain(b, answer=lambda ev: {"ok": True, "answer": "yes"})

    b, events = asyncio.run(run())
    calls = [e for e in events if e.kind == "tool_call"]
    assert calls[0].name == "check" and calls[0].args == {"question": "Is Downloads open?"}
    assert '- check "Is Downloads open?": yes' in b.provider.calls[1][0][-1].content


def test_a_turn_stops_after_max_steps():
    async def run():
        b = backend(*["press down"] * 10)
        b.max_steps = 3
        await b.hear("Freefall, go down forever")
        return b, await drain(b)

    b, _ = asyncio.run(run())
    assert len(b.provider.calls) == 3


def test_a_model_error_is_said_and_ends_the_turn():
    class Broken:
        async def stream(self, *a, **k):
            raise RuntimeError("HTTP 401 from laptop.lan: bad key")
            yield ""

    async def run():
        b = backend()
        b.provider = Broken()
        await b.hear("Freefall, hello")
        return await drain(b)

    events = asyncio.run(run())
    assert any(e.kind == "error" and "401" in e.text for e in events)
    assert "The model did not answer." in [e.text.strip() for e in events if e.kind == "transcript_out"]


# ---------------------------------------------------------------- conversation


def test_after_the_wake_word_the_conversation_stays_open_then_closes():
    async def run():
        clock = Clock()
        b = backend("Which file?", "Opening it.", clock=clock)
        await b.hear("Freefall, open a file")
        await drain(b)
        clock.t += 5
        await b.hear("the PDF")  # no wake word: the conversation is open
        await drain(b)
        clock.t += b.conversation_s + 1
        await b.hear("the PDF again")  # too late: background again
        await asyncio.sleep(0)
        return b

    b = asyncio.run(run())
    assert b.heard == ["open a file", "the PDF"]
    assert b.q.empty()
    # The conversation is one history: the model saw its question and the answer.
    contents = [m.content for m in b.provider.calls[1][0]]
    assert "open a file" in contents and "Which file?" in contents and contents[-1] == "the PDF"


def test_the_wake_word_alone_answers_and_listens():
    async def run():
        b = backend()
        await b.hear("Freefall.")
        events = await drain(b)
        return b, events

    b, events = asyncio.run(run())
    assert [e.text.strip() for e in events if e.kind == "transcript_out"] == ["Yes?"]
    assert b.conversation_open and b.provider.calls == []


def test_stop_cancels_the_running_turn_and_its_tool_call():
    async def run():
        b = backend('click @"Delete"')
        await b.hear("Freefall, delete it")
        while True:
            ev = await asyncio.wait_for(b.q.get(), timeout=2)
            if ev.kind == "tool_call":
                break  # never answered: the action is still running
        await b.hear("stop")
        events = []
        while not b.q.empty():
            events.append(b.q.get_nowait())
        await asyncio.sleep(0)
        return b, ev, events

    b, call, events = asyncio.run(run())
    assert any(e.kind == "tool_cancel" and call.call_id in e.args["ids"] for e in events)
    assert b.turn is None and not b.conversation_open


def test_a_new_sentence_replaces_a_turn_still_thinking():
    class Slow(ScriptedModel):
        async def stream(self, messages, **kw):
            self.calls.append((list(messages), []))
            if len(self.calls) == 1:
                await asyncio.sleep(10)
            yield "Opening Mail."

    async def run():
        b = backend()
        b.provider = Slow()
        await b.hear("Freefall, open Safari")
        await asyncio.sleep(0.01)
        await b.hear("no, open Mail")
        return b, await drain(b)

    b, events = asyncio.run(run())
    assert [e.text.strip() for e in events if e.kind == "transcript_out"] == ["Opening Mail."]
    assert b.provider.calls[-1][0][-1].content == "no, open Mail"


# ---------------------------------------------------------------- voice and echo


def test_spoken_replies_go_out_as_audio_and_the_mic_waits_until_they_end():
    one_second = b"\x01\x00" * 24000

    async def voice(text):
        return one_second

    async def run():
        clock = Clock()
        b = backend("Hello there.", speak=True, synth=voice, clock=clock)
        await b.hear("Freefall, hi")
        events = await drain(b)
        muted_until = b.mute_until
        # Its own voice comes back through the mic: not heard as speech.
        for chunk in (tone(0.6), silence(0.6)):
            await b.send_audio(chunk, 24000)
        heard_while_speaking = [e for e in list(b.q._queue) if e.kind == "activity"]
        clock.t = muted_until + 0.01
        for chunk in (tone(0.6), silence(0.6)):
            await b.send_audio(chunk, 24000)
        heard_after = [e for e in list(b.q._queue) if e.kind == "activity"]
        return clock, muted_until, events, heard_while_speaking, heard_after

    clock, muted_until, events, during, after = asyncio.run(run())
    audio = b"".join(e.audio for e in events if e.kind == "audio_out")
    assert audio == b"\x01\x00" * 24000
    assert muted_until == pytest.approx(100.0 + 1.0 + 0.4)
    assert during == [] and [e.active for e in after] == [True, False]


def test_without_spoken_replies_nothing_is_synthesized_or_muted():
    async def boom(text):
        raise AssertionError("synthesized while speak is off")

    async def run():
        b = backend("Hello.", synth=boom)
        await b.hear("Freefall, hi")
        await drain(b)
        return b

    assert asyncio.run(run()).mute_until < 0


def test_the_mic_is_cut_into_sentences_and_transcribed():
    async def run():
        b = backend("Hi.", stt=ListSTT("Freefall, hello"))
        for chunk in (tone(0.6), silence(0.7)):
            for i in range(0, len(chunk), 1920):
                await b.send_audio(chunk[i : i + 1920], 24000)
        return await drain(b)

    events = asyncio.run(run())
    assert [e.active for e in events if e.kind == "activity"] == [True, False]
    assert [e.text for e in events if e.kind == "transcript_in"] == ["hello"]


# ---------------------------------------------------------------- setup


def test_local_live_needs_speech_to_text_on_this_computer():
    with pytest.raises(ValueError, match="speech-to-text on this computer"):
        local.create("", Config(provider="openwebui:llava", stt="openai:gpt-4o-mini-transcribe"))


def test_local_live_uses_the_planners_model_by_default():
    b = local.create("", Config(provider="openwebui:llava", stt="whisper-local"), speak=True, silence_ms=300)
    assert b.name == "local:openwebui:llava" and b.speak and b.silence_ms == 500
    assert local.create("lemonade:Gemma-3", Config(stt="whisper-local")).name == "local:lemonade:Gemma-3"


def test_session_starts_local_live_while_the_voice_stays_on_this_mac(monkeypatch):
    """Live is refused with the voice kept local, except Local Live, which
    needs it; its grounder and checker are the user's own model."""
    made = {}

    def fake_create(model, config, **kw):
        made.update(kw)
        return LocalLiveBackend(
            "fake:scripted",
            stt=ListSTT(),
            provider=ScriptedModel('Searching.\nclick @"search field"\ntype "Jev"', "Done."),
            speak=kw.get("speak", False),
            synth=no_voice,
            settle_s=0,
        )

    monkeypatch.setattr(local, "create", fake_create)

    async def run():
        s, seen = local_session()
        s.cfg.stt = "whisper-local"
        await s.live_start(provider="local", speak=True)
        b = s.live.backend
        await b.hear("Freefall, search for Jev")
        for _ in range(100):
            if any(t.get("tool") == "act" for t in s.live.trace) and b.turn is not None and b.turn.done():
                break
            await asyncio.sleep(0.05)
        grounder = s.live.resolver.grounder
        trace = s.live.trace
        await s.live_stop()
        return made, grounder, trace, seen

    made, grounder, trace, seen = asyncio.run(run())
    assert made["speak"] is True
    assert grounder is not None and grounder.spec == "fake:scripted"  # never the cloud grounder
    acts = [t for t in trace if t.get("tool") == "act"]
    assert acts and acts[0]["result"]["ok"], trace
    assert acts[0]["result"]["done"][0].startswith("click 1036 568")  # the search field, found by AX
    assert seen


def test_other_live_models_stay_refused_while_the_voice_stays_on_this_mac():
    async def run():
        s, _ = local_session()
        s.owner = True  # the app that started the brain: its Live choice passes the allowlist
        s.cfg.stt = "whisper-local"
        with pytest.raises(ValueError, match="voice stays on this Mac"):
            await s.live_start(provider="gemini-live:gemini-4-live")

    asyncio.run(run())
