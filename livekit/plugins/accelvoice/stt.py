"""Accel1 as the speech-to-text of a LiveKit agent.

One socket to ``/v1/realtime`` carries three things: the transcript, the end
of the caller's turn, and a reading of every authored question while they are
still speaking. The first two are what LiveKit expects of any STT, so this
drops in where the STT was. The third has no slot in the framework, so it is
emitted from the STT itself as ``decision_updated``.
"""

from __future__ import annotations

import asyncio
import contextlib
import weakref
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    LanguageCode,
    stt,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from accelvoice import PCM_BYTES_PER_SECOND, PCM_SAMPLE_RATE, AccelvoiceClient
from accelvoice import APIError as AccelvoiceAPIError
from accelvoice.realtime import RealtimeConnection
from accelvoice.types import ContextMessage, RealtimeSessionConfig
from livekit import rtc

from .log import logger

Eagerness = Literal["low", "medium", "high", "auto"]
EventTypes = Literal["decision_updated", "end_of_turn_updated"]

# How long a stream whose input has ended waits for the session's receipt.
RECEIPT_WAIT_S = 2.0
# The API is quiet while the caller is, so no gap between events is a fault.
# A socket that has really gone is caught by the SDK's own heartbeat.
EVENT_WAIT_S = 24 * 3600.0
# A session that ran its full length, or heard nothing for too long, has ended
# the way sessions end. The call has not, so the next one is opened at once
# and nobody is told an error happened.
SESSION_ENDED = frozenset({"input_idle_timeout", "session_duration_exceeded", "session_closed"})
# The API takes at most one change of the questions or messages a second.
DECISIONS_UPDATE_S = 1.0
# The API reads the last six messages of the conversation.
MAX_MESSAGES = 6
# What an open session takes in place. Anything else is fixed when it opens.
LIVE_OPTIONS = frozenset({"questions", "messages"})


@dataclass
class DecisionReading:
    """One reading of the authored questions, made while the caller is speaking.

    ``results`` is the API's own shape: one entry per question, each with its
    ``id``, the scored ``options`` and ``selected_option_id``. ``final`` is
    true on the one reading made as the turn closes, over the whole of it.
    """

    results: list[dict[str, Any]]
    final: bool = False
    item_id: str | None = None

    @property
    def selected(self) -> dict[str, str]:
        """The chosen option of every question, by question id."""
        return {
            r["id"]: r["selected_option_id"]
            for r in self.results
            if "id" in r and r.get("selected_option_id") is not None
        }


@dataclass
class EndOfTurnReading:
    """Whether the caller has finished or only paused, as the API judges it.

    ``status`` is ``"eot"`` once ``probability`` has reached ``threshold`` and
    ``"hold"`` while a pause is being held open.
    """

    status: str
    probability: float | None = None
    threshold: float | None = None


@dataclass
class STTOptions:
    questions: list[dict[str, Any]] = field(default_factory=list)
    messages: list[ContextMessage] = field(default_factory=list)
    language: str | None = None
    eagerness: Eagerness | None = None
    window_ms: int | None = None
    updates_interval_ms: int | None = None
    reset_each_turn: bool = True


def session_config(opts: STTOptions) -> RealtimeSessionConfig:
    """The session these options ask for.

    Every feature of the API is off until it is named, so each one is named
    here: transcription and semantic turn detection always, and decisions when
    there is a question to decide.
    """
    turn_detection: dict[str, Any] = {"type": "semantic_vad"}
    if opts.eagerness is not None:
        turn_detection["eagerness"] = opts.eagerness
    session: dict[str, Any] = {
        "audio": {
            "input": {
                "format": {"type": "audio/pcm", "rate": PCM_SAMPLE_RATE},
                # Previews are the transcript as it grows. Without them the
                # words arrive only once the turn has closed.
                "transcription": {
                    "previews": True,
                    **({"language": opts.language} if opts.language else {}),
                },
                "turn_detection": turn_detection,
            }
        }
    }
    if opts.questions:
        decisions: dict[str, Any] = {
            "questions": opts.questions,
            "reset_each_turn": opts.reset_each_turn,
        }
        if opts.messages:
            decisions["messages"] = opts.messages
        if opts.window_ms is not None:
            decisions["window_ms"] = opts.window_ms
        if opts.updates_interval_ms is not None:
            decisions["interval_ms"] = opts.updates_interval_ms
        session["decisions"] = decisions
    return cast(RealtimeSessionConfig, session)


class STT(stt.STT[EventTypes]):
    def __init__(
        self,
        *,
        questions: list[dict[str, Any]] | None = None,
        messages: list[ContextMessage] | None = None,
        language: str | None = None,
        eagerness: Eagerness | None = None,
        window_ms: int | None = None,
        updates_interval_ms: int | None = None,
        reset_each_turn: bool = True,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        """Create an Accelvoice STT.

        Args:
            questions: The authored questions, as the API takes them: ``id``,
                ``question`` and ``options`` each. Leave it out for
                transcription and turn detection alone.
            messages: The conversation so far, read with the questions so that
                a short answer is understood as an answer to something. Never
                sent unless given here or with :meth:`add_message`.
            language: The two-letter language to transcribe. Detected when None.
            eagerness: How sure the API must be that the caller has finished
                before a pause closes the turn. ``"high"`` closes soonest,
                ``"low"`` waits longest. None leaves it to the API.
            window_ms: How much recent audio each decision reading considers.
                None leaves it to the API.
            updates_interval_ms: How often a decision reading is reported.
                None leaves it to the API.
            reset_each_turn: Whether each turn's readings start with no memory
                of the audio before it. True suits an agent: a reading answers
                for the turn that is open.
            api_key: The server key. Read from ``ACCELVOICE_API_KEY`` when None.
            base_url: Another deployment of the API, or None for the default.

        Events:
            decision_updated: a :class:`DecisionReading`, each time the answers
                to the questions are read.
            end_of_turn_updated: an :class:`EndOfTurnReading`, each time the
                API judges whether the caller has finished.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                offline_recognize=False,
            )
        )
        self._api_key = api_key
        self._base_url = base_url
        self._opts = STTOptions(
            questions=list(questions or []),
            messages=list(messages or [])[-MAX_MESSAGES:],
            language=language,
            eagerness=eagerness,
            window_ms=window_ms,
            updates_interval_ms=updates_interval_ms,
            reset_each_turn=reset_each_turn,
        )
        self._streams: weakref.WeakSet[SpeechStream] = weakref.WeakSet()

    @property
    def model(self) -> str:
        return "accel1"

    @property
    def provider(self) -> str:
        return "Accelvoice"

    async def _recognize_impl(self, *args: Any, **kwargs: Any) -> stt.SpeechEvent:
        raise NotImplementedError("Accelvoice transcribes a stream; use stream()")

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        opts = replace(
            self._opts,
            questions=list(self._opts.questions),
            messages=list(self._opts.messages),
        )
        if is_given(language):
            opts.language = _two_letter(language)
        stream = SpeechStream(
            stt=self,
            opts=opts,
            conn_options=conn_options,
            api_key=self._api_key,
            base_url=self._base_url,
        )
        self._streams.add(stream)
        return stream

    def update_options(
        self,
        *,
        questions: NotGivenOr[list[dict[str, Any]]] = NOT_GIVEN,
        language: NotGivenOr[str | None] = NOT_GIVEN,
        eagerness: NotGivenOr[Eagerness | None] = NOT_GIVEN,
        window_ms: NotGivenOr[int | None] = NOT_GIVEN,
        updates_interval_ms: NotGivenOr[int | None] = NOT_GIVEN,
        reset_each_turn: NotGivenOr[bool] = NOT_GIVEN,
    ) -> None:
        """Change what the session is asked for, on this STT and its open streams.

        New questions reach an open session in place, at most one change a
        second, the latest winning. Every other option is fixed when a
        session opens, so changing one moves an open stream to a new session.
        """
        changes: dict[str, Any] = {}
        if is_given(questions):
            changes["questions"] = list(questions)
        if is_given(language):
            changes["language"] = _two_letter(language) if language else None
        if is_given(eagerness):
            changes["eagerness"] = eagerness
        if is_given(window_ms):
            changes["window_ms"] = window_ms
        if is_given(updates_interval_ms):
            changes["updates_interval_ms"] = updates_interval_ms
        if is_given(reset_each_turn):
            changes["reset_each_turn"] = reset_each_turn
        self._apply(changes)

    def add_message(self, role: Literal["user", "assistant"], content: str) -> None:
        """Add a turn of the conversation for the questions to be read against.

        The API reads the last six, so the oldest goes once there are six.
        Nothing of the conversation is sent unless it is added here.
        """
        messages = [*self._opts.messages, ContextMessage(role=role, content=content)]
        self._apply({"messages": messages[-MAX_MESSAGES:]})

    def _apply(self, changes: dict[str, Any]) -> None:
        self._opts = replace(self._opts, **changes)
        for stream in self._streams:
            stream._update_options(changes)


class SpeechStream(stt.SpeechStream):
    def __init__(
        self,
        *,
        stt: STT,
        opts: STTOptions,
        conn_options: APIConnectOptions,
        api_key: str | None,
        base_url: str | None,
    ) -> None:
        # The realtime interface takes 24 kHz only; the base class resamples
        # whatever the room delivers.
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=PCM_SAMPLE_RATE)
        self._opts = opts
        self._api_key = api_key
        self._base_url = base_url
        self._reconnect = asyncio.Event()
        self._decisions_changed = asyncio.Event()
        self._decisions_sent_at = -DECISIONS_UPDATE_S
        self._finishing = False
        self._speaking = False
        self._transcript = ""
        self._preview = ""
        self._finished = False
        self._unreported_s = 0.0

    def _update_options(self, changes: dict[str, Any]) -> None:
        self._opts = replace(self._opts, **changes)
        # A session with no questions is one with decisions off, which only a
        # new session can be.
        if changes.keys() <= LIVE_OPTIONS and self._opts.questions:
            self._decisions_changed.set()
        else:
            self._reconnect.set()

    async def _run(self) -> None:
        kwargs = {"base_url": self._base_url} if self._base_url else {}
        async with AccelvoiceClient(self._api_key, **kwargs) as client:
            while True:
                self._reconnect.clear()
                self._decisions_changed.clear()
                try:
                    if await self._run_session(client):
                        return
                except AccelvoiceAPIError as ended:
                    self._close_turn()
                    if ended.close_code is not None and ended.code in SESSION_ENDED:
                        logger.info("the session ended (%s); opening a new one", ended.code)
                        continue
                    raise APIStatusError(
                        str(ended),
                        status_code=ended.status or -1,
                        request_id=ended.request_id,
                        retryable=ended.retryable,
                    ) from None

    async def _run_session(self, client: AccelvoiceClient) -> bool:
        """Run one session. True when the stream is finished, False to open another."""
        conn = await client.connect_realtime(session=session_config(self._opts))
        logger.debug("connected to Accelvoice", extra={"session_id": conn.session_id})
        send = asyncio.create_task(self._send(conn), name="accelvoice.send")
        recv = asyncio.create_task(self._recv(conn), name="accelvoice.recv")
        reconnect = asyncio.create_task(self._reconnect.wait(), name="accelvoice.reconnect")
        update = asyncio.create_task(self._update_decisions(conn), name="accelvoice.update")
        try:
            await asyncio.wait(
                {send, recv, reconnect, update}, return_when=asyncio.FIRST_COMPLETED
            )
            if update.done():
                # Raises why the update could not be sent; it never ends otherwise.
                update.result()
            if recv.done():
                # Raises the reason, when the API gave one for ending the session.
                recv.result()
                if self._finishing:
                    return True
                raise APIConnectionError("the Accelvoice session closed unexpectedly")
            if send.done():
                if send.exception() is None:
                    # The input ended and the receipt was asked for: read it,
                    # but a receipt that does not come holds nothing open.
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(asyncio.shield(recv), RECEIPT_WAIT_S)
                    return True
                # The socket went away under the sender; the receiver is the
                # one that hears why.
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(asyncio.shield(recv), RECEIPT_WAIT_S)
                raise APIConnectionError("the Accelvoice session closed unexpectedly")
            # New options: this session is left for one that has them.
            self._close_turn()
            return False
        finally:
            for task in (send, recv, reconnect, update):
                task.cancel()
            await asyncio.gather(send, recv, reconnect, update, return_exceptions=True)
            await conn.close()

    async def _send(self, conn: RealtimeConnection) -> None:
        async for data in self._input_ch:
            # A flush marks a segment for an STT that needs telling. Here the
            # API closes the turn itself, so there is nothing to forward.
            if isinstance(data, rtc.AudioFrame):
                pcm = data.data.tobytes()
                self._unreported_s += len(pcm) / PCM_BYTES_PER_SECOND
                await conn.append_audio(pcm)
        self._finishing = True
        await conn.finish_session()

    async def _update_decisions(self, conn: RealtimeConnection) -> None:
        """Send the questions and messages each time they change, once a second at most.

        Changes made within the second are sent together, as they stand when
        it is over.
        """
        loop = asyncio.get_running_loop()
        while True:
            await self._decisions_changed.wait()
            wait = self._decisions_sent_at + DECISIONS_UPDATE_S - loop.time()
            if wait > 0:
                await asyncio.sleep(wait)
            self._decisions_changed.clear()
            # Each is sent whole. The API keeps what it already has of the
            # messages and reads only the new ones.
            decisions: dict[str, Any] = {"questions": self._opts.questions}
            if self._opts.messages:
                decisions["messages"] = self._opts.messages
            self._decisions_sent_at = loop.time()
            await conn.update_session({"decisions": decisions})  # type: ignore[typeddict-item]

    async def _recv(self, conn: RealtimeConnection) -> None:
        async for event in conn.events(timeout_s=EVENT_WAIT_S):
            self._on_event(event)

    def _on_event(self, event: Any) -> None:
        kind = event.get("type")

        if kind == "input_audio_buffer.speech_started":
            self._mark_provider_progress()
            self._transcript = ""
            self._preview = ""
            self._finished = False
            if not self._speaking:
                self._speaking = True
                self._event_ch.send_nowait(
                    stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH)
                )

        elif kind == "session.updated":
            # The API's echo of what it applied, the messages included.
            logger.debug("session updated: %s", (event.get("session") or {}).get("decisions"))

        elif kind == "accelvoice.transcript.updated":
            self._mark_provider_progress()
            text = event.get("text") or ""
            # Each preview is the whole turn so far and replaces the last one.
            if self._speaking and text.strip() and text != self._preview:
                self._preview = text
                self._send_preview()

        elif kind == "conversation.item.input_audio_transcription.delta":
            # The deltas of a turn arrive together as it closes, just ahead of
            # the completed transcript, so they are kept and not reported.
            self._mark_provider_progress()
            self._transcript += event.get("delta") or ""

        elif kind == "conversation.item.input_audio_transcription.completed":
            self._mark_provider_progress()
            text = event.get("transcript") or self._transcript
            self._transcript = ""
            self._preview = ""
            if text.strip():
                self._send_transcript(stt.SpeechEventType.FINAL_TRANSCRIPT, text)
            self._close_turn()
            self._report_usage()

        elif kind == "accelvoice.decision.updated":
            self._mark_provider_progress()
            if event.get("status") == "ready":
                self._stt.emit(
                    "decision_updated",
                    DecisionReading(
                        results=event.get("results") or [],
                        final=bool(event.get("final")),
                        item_id=event.get("item_id"),
                    ),
                )

        elif kind == "accelvoice.end_of_turn.updated":
            self._mark_provider_progress()
            # The API judges the caller finished a little before the turn's
            # transcript is complete. Saying so now lets the agent start on
            # its reply; the final transcript confirms or replaces it.
            finished = event.get("status") == "eot"
            if self._speaking and finished != self._finished:
                self._finished = finished
                if finished and self._is_whole(self._preview):
                    self._send_preview()
            self._stt.emit(
                "end_of_turn_updated",
                EndOfTurnReading(
                    status=event.get("status") or "",
                    probability=event.get("probability"),
                    threshold=event.get("threshold"),
                ),
            )

        elif kind == "conversation.item.input_audio_transcription.failed":
            error = event.get("error") or {}
            logger.warning(
                "transcription is not available: %s",
                error.get("message") or error.get("code") or "no reason given",
            )

        elif kind == "accelvoice.session.finished":
            self._report_usage()
            failed = [n for n, state in (event.get("features") or {}).items() if state == "failed"]
            if event.get("status") == "failed" or failed:
                logger.warning(
                    "the session finished as %s; failed features: %s",
                    event.get("status"),
                    ", ".join(failed) or "none named",
                )

        elif kind == "error":
            error = event.get("error") or {}
            # A session's natural end arrives again as the exception that ends
            # the receive loop, which is where it is acted on.
            if error.get("code") not in SESSION_ENDED:
                logger.warning("Accelvoice reported an error: %s", error.get("message") or error)

    def _send_transcript(self, kind: stt.SpeechEventType, text: str) -> None:
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=kind,
                alternatives=[
                    stt.SpeechData(language=LanguageCode(self._opts.language or ""), text=text)
                ],
            )
        )

    @staticmethod
    def _is_whole(preview: str) -> bool:
        """A preview that stops mid-word ends in a hyphen."""
        return bool(preview.strip()) and not preview.rstrip().endswith("-")

    def _send_preview(self) -> None:
        """Report the transcript so far: as a preflight once the caller sounds finished.

        A preview that stops mid-word is never a preflight, since a reply
        should not be started on half a word.
        """
        preflight = self._finished and self._is_whole(self._preview)
        self._send_transcript(
            stt.SpeechEventType.PREFLIGHT_TRANSCRIPT
            if preflight
            else stt.SpeechEventType.INTERIM_TRANSCRIPT,
            self._preview,
        )

    def _close_turn(self) -> None:
        self._finished = False
        if self._speaking:
            self._speaking = False
            self._event_ch.send_nowait(stt.SpeechEvent(type=stt.SpeechEventType.END_OF_SPEECH))

    def _report_usage(self) -> None:
        """Report the audio sent since the last report: it is what a session is billed on."""
        if self._unreported_s <= 0:
            return
        duration, self._unreported_s = self._unreported_s, 0.0
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.RECOGNITION_USAGE,
                recognition_usage=stt.RecognitionUsage(audio_duration=duration),
            )
        )


def _two_letter(language: str) -> str:
    """LiveKit hands over tags like ``en-US``; the API takes ``en``."""
    return str(language).split("-")[0].lower()
