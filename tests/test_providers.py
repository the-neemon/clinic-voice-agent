"""Real provider clients against fake servers that speak each vendor's wire format.

No keys, no network. These pin down request shape (URL, auth header, body) and
response parsing (SSE, chunked PCM, WebSocket JSON), which is where integration
bugs usually hide.
"""
import asyncio
import json

import httpx
import pytest

from voice_agent.dialogue import Action
from voice_agent.events import Endpoint, SpeechStarted, Words
from voice_agent.providers.base import http_client
from voice_agent.providers.deepgram import AudioClock, DeepgramSTT, DeepgramTTS, parse_message
from voice_agent.providers.elevenlabs import ElevenLabsTTS
from voice_agent.providers.openai_compat import OpenAICompatLLM, parse_sse_line

ACTION = Action("ask_day")
MSGS = [{"role": "assistant", "content": "Hello"}, {"role": "user", "content": "I need a dentist"}]


async def collect(agen):
    return [x async for x in agen]


# ----------------------------------------------------------------- OpenAI-compatible (Groq, Gemini, ...)
def test_openai_compat_streams_tokens():
    seen = {}

    def handler(req: httpx.Request):
        seen["url"], seen["auth"], seen["body"] = str(req.url), req.headers["authorization"], json.loads(req.content)
        sse = "".join(f"data: {json.dumps({'choices': [{'delta': {'content': t}}]})}\n\n"
                      for t in ["Sure", ", which", " day?"])
        sse = 'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n' + sse + "data: [DONE]\n\n"
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    llm = OpenAICompatLLM("groq", api_key="gsk_test", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    out = asyncio.run(collect(llm.stream(MSGS, "\nNext step: ask day", ACTION)))
    assert out == ["Sure", ", which", " day?"]
    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen["auth"] == "Bearer gsk_test"
    body = seen["body"]
    assert body["stream"] is True and body["model"] == "qwen/qwen3.8-27b"
    assert body["messages"][0]["role"] == "system" and "Next step: ask day" in body["messages"][0]["content"]
    assert body["messages"][1:] == MSGS


def test_openai_preset_uses_max_completion_tokens():
    llm = OpenAICompatLLM("openai", api_key="sk-test", client=httpx.AsyncClient())
    assert "max_completion_tokens" in llm.body(MSGS, "") and "max_tokens" not in llm.body(MSGS, "")


def test_openai_compat_http_error_is_reported():
    llm = OpenAICompatLLM("gemini", api_key="k", client=httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(401, text='{"error":"bad key"}'))))
    with pytest.raises(Exception, match="401"):
        asyncio.run(collect(llm.stream(MSGS, "", ACTION)))


def test_parse_sse_line():
    assert parse_sse_line(": keep-alive") == ""
    assert parse_sse_line("data: [DONE]") is None
    assert parse_sse_line('data: {"choices":[]}') == ""


# ----------------------------------------------------------------- Anthropic (official SDK, fake transport)
def test_anthropic_streams_text_through_sdk():
    httpx2 = pytest.importorskip("httpx2")
    import anthropic

    from voice_agent.providers.anthropic_llm import AnthropicLLM

    seen = {}

    def handler(req):
        seen["path"], seen["beta"] = req.url.path, req.headers.get("anthropic-beta")
        seen["body"] = json.loads(req.content)
        events = [
            ("message_start", {"type": "message_start", "message": {
                "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": [],
                "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 0}}}),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "text_delta", "text": "Sure, "}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "text_delta", "text": "which day?"}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                               "usage": {"output_tokens": 5}}),
            ("message_stop", {"type": "message_stop"}),
        ]
        body = "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events)
        return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})

    client = anthropic.AsyncAnthropic(api_key="test", http_client=anthropic.DefaultAsyncHttpxClient(
        transport=httpx2.MockTransport(handler)))
    llm = AnthropicLLM(client=client)
    out = asyncio.run(collect(llm.stream(MSGS, "\nNext step: ask day", ACTION)))
    assert "".join(out) == "Sure, which day?"
    body = seen["body"]
    assert seen["path"] == "/v1/messages"
    assert "server-side-fallback-2026-07-01" in seen["beta"]
    assert body["model"] == "claude-opus-5-5" and body["stream"] is True
    assert body["fallbacks"] == "default" and body["output_config"] == {"effort": "low"}
    assert body["messages"][0]["role"] == "user"          # greeting dropped: first turn must be the user's
    assert "Next step: ask day" in body["system"]


# ----------------------------------------------------------------- TTS
def test_elevenlabs_streams_even_pcm():
    seen = {}

    def handler(req: httpx.Request):
        seen["url"], seen["key"] = str(req.url), req.headers["xi-api-key"]
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, content=b"\x01\x02\x03" + b"\x04\x05" + b"\x06")  # odd-sized pieces

    tts = ElevenLabsTTS(api_key="el_test", voice_id="v1",
                        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    chunks = asyncio.run(collect(tts.stream("नमस्ते", "hi")))
    assert all(len(c) % 2 == 0 for c in chunks) and b"".join(chunks) == b"\x01\x02\x03\x04\x05\x06"
    assert seen["url"] == "https://api.elevenlabs.io/v1/text-to-speech/v1/stream?output_format=pcm_16000"
    assert seen["key"] == "el_test" and seen["body"] == {"text": "नमस्ते", "model_id": "eleven_flash_v2_5"}


def test_deepgram_tts_request_shape():
    seen = {}

    def handler(req: httpx.Request):
        seen["params"], seen["auth"] = dict(req.url.params), req.headers["authorization"]
        return httpx.Response(200, content=b"\x00" * 3200)

    tts = DeepgramTTS(api_key="dg_test", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert b"".join(asyncio.run(collect(tts.stream("Hello", "en")))) == b"\x00" * 3200
    assert seen["auth"] == "Token dg_test"
    assert seen["params"] == {"model": "aura-2-thalia-en", "encoding": "linear16", "sample_rate": "16000",
                              "container": "none"}


# ----------------------------------------------------------------- Deepgram streaming STT
def test_parse_deepgram_messages():
    def t0(position):
        return 100.0 + position

    interim = {"type": "Results", "is_final": False, "speech_final": False,
               "channel": {"alternatives": [{"transcript": "kal shaam", "words": [
                   {"word": "kal", "start": 0.5, "end": 0.8}, {"word": "shaam", "start": 0.9, "end": 1.2}]}]}}
    final = {**interim, "is_final": True, "speech_final": True}
    [w] = parse_message(interim, t0)
    assert isinstance(w, Words) and not w.final and w.words[1] == ("shaam", 100.9, 101.2)
    w2, ep = parse_message(final, t0)
    assert w2.final and isinstance(ep, Endpoint)
    assert isinstance(parse_message({"type": "SpeechStarted", "timestamp": 2.0}, t0)[0], SpeechStarted)
    assert parse_message({"type": "UtteranceEnd", "last_word_end": 3.1}, t0)[0].source == "utterance_end"
    assert parse_message({"type": "Metadata"}, t0) == []
    empty = {"type": "Results", "speech_final": True, "channel": {"alternatives": [{"transcript": ""}]}}
    assert [type(e) for e in parse_message(empty, t0)] == [Endpoint]
    finalized = {"type": "Results", "from_finalize": True, "channel": {"alternatives": [{"transcript": ""}]}}
    assert [e.source for e in parse_message(finalized, t0)] == ["vad"]


def test_audio_clock_allows_for_a_microphone_that_stalls():
    audio, now = AudioClock(), 50.0
    for i in range(100):                 # 20 ms frames, and a 2 s gap after the 50th
        now += 0.02 + (2.0 if i == 50 else 0.0)
        audio.sent(0.02, now)
    assert audio.time_of(0.5) == pytest.approx(50.5)
    assert audio.time_of(1.5) == pytest.approx(53.5)


def test_deepgram_stt_against_fake_websocket_server():
    from websockets.asyncio.server import serve

    seen = {"audio": 0}

    async def fake_deepgram(ws):
        seen["path"] = ws.request.path
        seen["auth"] = ws.request.headers["Authorization"]
        await ws.send(json.dumps({"type": "SpeechStarted", "timestamp": 0.1}))
        async for msg in ws:
            if isinstance(msg, bytes):
                seen["audio"] += len(msg)
                continue
            if json.loads(msg).get("type") == "CloseStream":
                await ws.send(json.dumps({"type": "Results", "is_final": True, "speech_final": True,
                                          "channel": {"alternatives": [{"transcript": "tomorrow at 4 pm", "words": [
                                              {"word": "tomorrow", "start": 0.1, "end": 0.5}]}]}}))
                await ws.close()

    async def main():
        async with serve(fake_deepgram, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            stt = DeepgramSTT(300, api_key="dg_test", url=f"ws://127.0.0.1:{port}/v1/listen")

            async def frames():
                for _ in range(5):
                    yield b"\x00" * 640

            q: asyncio.Queue = asyncio.Queue()
            await asyncio.wait_for(stt.run(frames(), q), 5)
            return [q.get_nowait() for _ in range(q.qsize())]

    events = asyncio.run(main())
    assert [type(e) for e in events] == [SpeechStarted, Words, Endpoint]
    assert events[1].text == "tomorrow at 4 pm" and events[1].final
    assert seen["auth"] == "Token dg_test" and seen["audio"] == 5 * 640
    for param in ["model=nova-3", "language=multi", "interim_results=true", "endpointing=300", "vad_events=true",
                  "encoding=linear16", "sample_rate=16000"]:
        assert param in seen["path"]


def test_deepgram_word_times_allow_for_audio_queued_while_connecting():
    from websockets.asyncio.server import serve

    from voice_agent import clock

    async def fake_deepgram(ws):
        async for msg in ws:
            if not isinstance(msg, bytes):
                await ws.send(json.dumps({"type": "Results", "is_final": True, "channel": {"alternatives": [
                    {"transcript": "yes", "words": [{"word": "yes", "start": 0.8, "end": 1.0}]}]}}))
                await ws.close()

    async def main():
        async with serve(fake_deepgram, "127.0.0.1", 0) as server:
            stt = DeepgramSTT(300, api_key="dg_test",
                              url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/listen")

            async def frames():          # one second of audio already waiting, sent in a burst
                for _ in range(50):
                    yield b"\x00" * 640

            q: asyncio.Queue = asyncio.Queue()
            await asyncio.wait_for(stt.run(frames(), q), 5)
            return clock.now() - q.get_nowait().words[-1][2]

    # the word ended with the last frame, so just now; it used to come out a second in the future
    assert 0 <= asyncio.run(main()) < 0.3


def test_a_dropped_idle_connection_is_retried_once():
    calls = []

    async def handle(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        calls.append(1)
        if len(calls) > 1:                       # the first connection closes without an answer
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nabcd")
            await writer.drain()
        writer.close()

    async def main():
        async with await asyncio.start_server(handle, "127.0.0.1", 0) as server:
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
            async with http_client() as client:
                return (await client.post(url)).content

    assert asyncio.run(main()) == b"abcd" and len(calls) == 2
