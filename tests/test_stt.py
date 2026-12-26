"""The plugin against a local server that speaks the realtime protocol."""

from __future__ import annotations

import asyncio
import itertools
import json
import time
import unittest
from unittest import mock

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit import rtc
from livekit.agents import APIConnectOptions, APIStatusError, stt as lkstt
from livekit.plugins import accelvoice
from livekit.plugins.accelvoice.stt import STTOptions, session_config

QUESTIONS = [
    {
        "id": "refund",
        "question": "Is the caller requesting a refund?",
        "options": [{"id": "yes", "text": "Yes"}, {"id": "no", "text": "No"}],
    }
]
NO_RETRY = APIConnectOptions(max_retry=0)


def make_app() -> web.Application:
    app = web.Application()
    state: dict = {"sessions": [], "updates": [], "audio_bytes": 0, "connections": 0}
    app["state"] = state

    async def realtime(request: web.Request) -> web.WebSocketResponse:
        auth = request.headers.get("Authorization")
        if auth == "Bearer av_live_spent":
            raise web.HTTPTooManyRequests(
                headers={
                    "X-Accelvoice-Error-Code": "quota_exceeded",
                    "X-Accelvoice-Error-Message": "Your audio credits are used up.",
                    "X-Request-ID": "req_spent",
                }
            )
        state["connections"] += 1
        first = state["connections"] == 1
        ws = web.WebSocketResponse(protocols=("realtime",))
        await ws.prepare(request)
        await ws.send_json({"type": "session.created", "session": {"id": "sess_1"}})
        spoke = False
        async for msg in ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                break
            ev = json.loads(msg.data)
            kind = ev["type"]
            if kind == "session.update":
                state["sessions"].append(ev["session"])
                state["updates"].append((state["connections"], time.monotonic(), ev["session"]))
                await ws.send_json({"type": "session.updated", "session": ev["session"]})
            elif kind == "input_audio_buffer.append":
                state["audio_bytes"] += len(ev["audio"]) * 3 // 4
                if auth == "Bearer av_live_idle" and first:
                    # A session the API ends on its own: the error, then the close.
                    await ws.send_json(
                        {
                            "type": "error",
                            "error": {
                                "code": "input_idle_timeout",
                                "status": 408,
                                "retryable": False,
                                "message": "No audio arrived.",
                            },
                        }
                    )
                    await ws.close(code=4408)
                    break
                if not spoke:
                    spoke = True
                    for out in (
                        {"type": "input_audio_buffer.speech_started", "item_id": "item_1"},
                        {
                            "type": "accelvoice.decision.updated",
                            "status": "ready",
                            "item_id": "item_1",
                            "results": [
                                {"id": "refund", "selected_option_id": "yes", "options": []}
                            ],
                        },
                        {
                            "type": "accelvoice.transcript.updated",
                            "status": "provisional",
                            "text": "I want",
                            "language": "en",
                        },
                        {
                            "type": "accelvoice.transcript.updated",
                            "status": "provisional",
                            "text": "I want my mon-",
                            "language": "en",
                        },
                        {
                            "type": "accelvoice.end_of_turn.updated",
                            "status": "eot",
                            "probability": 0.9,
                            "threshold": 0.6,
                        },
                        {
                            "type": "accelvoice.transcript.updated",
                            "status": "provisional",
                            "text": "I want my money back",
                            "language": "fr",
                        },
                        {
                            "type": "conversation.item.input_audio_transcription.delta",
                            "delta": "I want ",
                        },
                        {
                            "type": "conversation.item.input_audio_transcription.delta",
                            "delta": "my money back.",
                        },
                        {
                            "type": "conversation.item.input_audio_transcription.completed",
                            "transcript": "I want my money back.",
                            "language": "fr",
                        },
                    ):
                        await ws.send_json(out)
            elif kind == "accelvoice.session.finish":
                await ws.send_json({"type": "accelvoice.session.finished", "status": "completed"})
                await ws.close()
                break
        return ws

    app.router.add_get("/v1/realtime", realtime)
    return app


def frame(rate: int = 16000, ms: int = 20) -> rtc.AudioFrame:
    samples = rate * ms // 1000
    return rtc.AudioFrame(b"\x10\x00" * samples, rate, 1, samples)


class PluginTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.app = make_app()
        self.server = TestServer(self.app)
        await self.server.start_server()
        self.base_url = str(self.server.make_url("")).rstrip("/")

    async def asyncTearDown(self) -> None:
        await self.server.close()

    async def run_stream(self, stt: accelvoice.STT, *, rate: int = 16000, frames: int = 5):
        stream = stt.stream(conn_options=NO_RETRY)
        for _ in range(frames):
            stream.push_frame(frame(rate))
            await asyncio.sleep(0.01)
        stream.end_input()
        return [ev async for ev in stream]

    async def test_a_turn_is_the_events_every_stt_emits_in_order(self) -> None:
        stt = accelvoice.STT(questions=QUESTIONS, api_key="av_live_test", base_url=self.base_url)
        decisions, turns = [], []
        stt.on("decision_updated", decisions.append)
        stt.on("end_of_turn_updated", turns.append)

        events = await self.run_stream(stt)

        kinds = [ev.type for ev in events if ev.type != lkstt.SpeechEventType.RECOGNITION_USAGE]
        T = lkstt.SpeechEventType
        # The caller sounds finished while the interim transcript stops
        # mid-word, so it stays an interim; the next whole one is the preflight.
        self.assertEqual(
            kinds,
            [
                T.START_OF_SPEECH,
                T.INTERIM_TRANSCRIPT,
                T.INTERIM_TRANSCRIPT,
                T.PREFLIGHT_TRANSCRIPT,
                T.FINAL_TRANSCRIPT,
                T.END_OF_SPEECH,
            ],
        )
        texts = [ev.alternatives[0].text for ev in events if ev.alternatives]
        self.assertEqual(
            texts, ["I want", "I want my mon-", "I want my money back", "I want my money back."]
        )
        # Each transcript is in the language the API says it transcribed in,
        # which in auto mode can change as the caller goes on.
        languages = [ev.alternatives[0].language for ev in events if ev.alternatives]
        self.assertEqual(languages, ["en", "en", "fr", "fr"])

        # What no STT slot carries comes out of the STT itself.
        self.assertEqual([d.selected for d in decisions], [{"refund": "yes"}])
        self.assertEqual(
            [(t.status, t.probability, t.threshold) for t in turns], [("eot", 0.9, 0.6)]
        )

        # Every second of audio sent is reported as used, once.
        used = sum(ev.recognition_usage.audio_duration for ev in events if ev.recognition_usage)
        self.assertAlmostEqual(used, 0.1, places=3)

    async def test_the_room_rate_is_resampled_to_the_one_the_api_takes(self) -> None:
        stt = accelvoice.STT(api_key="av_live_test", base_url=self.base_url)
        await self.run_stream(stt, rate=48000, frames=10)
        sent = self.app["state"]["audio_bytes"]
        # 200 ms at 16 kHz mono PCM16 is 6400 bytes, give or take the resampler's edges.
        self.assertAlmostEqual(sent, 6400, delta=400)

    async def test_a_session_names_each_feature_it_asks_for(self) -> None:
        plain = session_config(STTOptions())
        self.assertEqual(plain["audio"]["input"]["format"], {"type": "audio/pcm", "rate": 16000})
        self.assertEqual(plain["audio"]["input"]["transcription"], {"interim_results": True})
        self.assertEqual(plain["audio"]["input"]["turn_detection"], {"type": "semantic_vad"})
        self.assertNotIn("decisions", plain)

        full = session_config(
            STTOptions(
                questions=QUESTIONS,
                language="fr",
                eagerness="high",
                window_ms=5000,
                updates_interval_ms=500,
                reset_each_turn=False,
            )
        )
        self.assertEqual(
            full["audio"]["input"]["transcription"], {"interim_results": True, "language": "fr"}
        )
        self.assertEqual(
            full["audio"]["input"]["turn_detection"], {"type": "semantic_vad", "eagerness": "high"}
        )
        self.assertEqual(
            full["decisions"],
            {
                "questions": QUESTIONS,
                "reset_each_turn": False,
                "window_ms": 5000,
                "interval_ms": 500,
            },
        )

        # And it is what reaches the API.
        stt = accelvoice.STT(questions=QUESTIONS, api_key="av_live_test", base_url=self.base_url)
        await self.run_stream(stt)
        self.assertEqual(
            self.app["state"]["sessions"], [session_config(STTOptions(questions=QUESTIONS))]
        )

    async def test_a_session_the_api_ends_is_followed_by_a_new_one(self) -> None:
        stt = accelvoice.STT(api_key="av_live_idle", base_url=self.base_url)
        errors = []
        stt.on("error", errors.append)
        stream = stt.stream(conn_options=NO_RETRY)

        async def feed() -> None:
            for _ in range(40):
                stream.push_frame(frame())
                await asyncio.sleep(0.01)
            stream.end_input()

        feeding = asyncio.create_task(feed())
        events = [ev async for ev in stream]
        await feeding
        self.assertEqual(self.app["state"]["connections"], 2)
        self.assertIn(lkstt.SpeechEventType.FINAL_TRANSCRIPT, [ev.type for ev in events])
        self.assertEqual(errors, [], "a session's natural end is not an error")

    async def test_a_refused_key_fails_once_with_what_the_api_said(self) -> None:
        stt = accelvoice.STT(api_key="av_live_spent", base_url=self.base_url)
        errors = []
        stt.on("error", errors.append)
        stream = stt.stream()
        stream.push_frame(frame())
        with self.assertRaises(APIStatusError) as ctx:
            async for _ in stream:
                pass
        refused = ctx.exception
        self.assertEqual(
            (refused.status_code, refused.retryable, refused.request_id), (429, False, "req_spent")
        )
        self.assertIn("quota_exceeded: Your audio credits are used up.", refused.message)
        self.assertEqual([e.recoverable for e in errors], [False])

    async def test_new_options_reach_an_open_stream_as_a_new_session(self) -> None:
        stt = accelvoice.STT(api_key="av_live_test", base_url=self.base_url)
        stream = stt.stream(conn_options=NO_RETRY)
        stream.push_frame(frame())
        await asyncio.sleep(0.2)
        stt.update_options(questions=QUESTIONS, language="en-US")
        for _ in range(10):
            stream.push_frame(frame())
            await asyncio.sleep(0.02)
        stream.end_input()
        async for _ in stream:
            pass
        sessions = self.app["state"]["sessions"]
        self.assertEqual(len(sessions), 2)
        self.assertNotIn("decisions", sessions[0])
        self.assertEqual(sessions[1]["decisions"]["questions"], QUESTIONS)
        self.assertEqual(
            sessions[1]["audio"]["input"]["transcription"],
            {"interim_results": True, "language": "en"},
        )

    async def test_questions_and_messages_change_in_place_once_a_second_at_most(self) -> None:
        stt = accelvoice.STT(questions=QUESTIONS, api_key="av_live_test", base_url=self.base_url)
        stream = stt.stream(conn_options=NO_RETRY)
        stream.push_frame(frame())
        await asyncio.sleep(0.2)
        moved = [dict(QUESTIONS[0], id="moved")]
        conversation = [
            {"role": "user" if n % 2 else "assistant", "content": f"turn {n}"} for n in range(8)
        ]
        with mock.patch("accelvoice.realtime.DECISIONS_UPDATE_INTERVAL_S", 0.3):
            stt.update_options(questions=moved)
            for n in range(1, 9):
                stt.update_options(messages=conversation[:n][-6:])
                stream.push_frame(frame())
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.4)
        stream.end_input()
        async for _ in stream:
            pass

        updates = self.app["state"]["updates"]
        self.assertEqual({conn for conn, _, _ in updates}, {1}, "no new session was opened")
        initial, *live = [session for _, _, session in updates]
        self.assertNotIn("messages", initial["decisions"])
        # Each update carries only what changed: after the first, the messages alone.
        self.assertIn("questions", live[0]["decisions"])
        self.assertTrue(all(u["decisions"].keys() == {"messages"} for u in live[1:]))
        # Only the decisions, and never two within the interval.
        self.assertTrue(all(session.keys() == {"decisions"} for session in live))
        times = [t for _, t, _ in updates[1:]]
        self.assertTrue(all(b - a >= 0.29 for a, b in itertools.pairwise(times)), times)
        self.assertLess(len(live), 8, "changes inside the interval are sent together")
        # The last update carries the conversation as it was last given.
        self.assertEqual(live[0]["decisions"]["questions"], moved)
        self.assertEqual(live[-1]["decisions"]["messages"], conversation[2:8])

        with self.assertRaises(ValueError):
            stt.update_options(messages=conversation)

    async def test_removing_every_question_opens_a_session_without_decisions(self) -> None:
        stt = accelvoice.STT(questions=QUESTIONS, api_key="av_live_test", base_url=self.base_url)
        stream = stt.stream(conn_options=NO_RETRY)
        stream.push_frame(frame())
        await asyncio.sleep(0.2)
        stt.update_options(questions=[])
        for _ in range(10):
            stream.push_frame(frame())
            await asyncio.sleep(0.02)
        stream.end_input()
        async for _ in stream:
            pass
        sessions = self.app["state"]["sessions"]
        self.assertEqual(len(sessions), 2)
        self.assertNotIn("decisions", sessions[1])


if __name__ == "__main__":
    unittest.main()
