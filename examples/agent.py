"""A voice agent whose turns and early decisions come from Accelvoice.

Accelvoice transcribes the caller, decides when their turn has ended, and
answers one question about what they want while they are still speaking. The
answer is given to the agent as an instruction for the reply it is about to
make, so the reply starts already knowing where the call is going.

Run it with a LiveKit project, an Accelvoice key, and the LLM and TTS of your
choice (this one uses LiveKit Inference for both):

    export ACCELVOICE_API_KEY=...
    export LIVEKIT_URL=... LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=...
    python examples/agent.py console
"""

import logging

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    TurnHandlingOptions,
    cli,
    inference,
)
from livekit.agents.llm import ChatContext, ChatMessage

from livekit.plugins import accelvoice

logger = logging.getLogger("accelvoice-example")

QUESTIONS = [
    {
        "id": "intent",
        "question": "What does the caller want?",
        "options": [
            {"id": "refund", "text": "A refund"},
            {"id": "delivery", "text": "To ask about a delivery"},
            {"id": "other", "text": "Something else, or not clear yet"},
        ],
    }
]

GUIDANCE = {
    "refund": "The caller wants a refund. Ask for the order number first.",
    "delivery": "The caller is asking about a delivery. Ask for the tracking number first.",
}


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="You are a friendly support agent. Keep replies short.")
        self.intent: str | None = None

    async def on_user_turn_completed(
        self, turn_ctx: ChatContext, new_message: ChatMessage
    ) -> None:
        # The reading was made while the caller was speaking, so it is here
        # before the reply is written and costs the reply no time.
        if guidance := GUIDANCE.get(self.intent or ""):
            turn_ctx.add_message(role="system", content=guidance)


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    assistant = Assistant()
    stt = accelvoice.STT(questions=QUESTIONS)

    @stt.on("decision_updated")
    def on_decision(reading: accelvoice.DecisionReading) -> None:
        intent = reading.selected.get("intent")
        if intent != assistant.intent:
            logger.info("intent: %s%s", intent, " (final)" if reading.final else "")
        assistant.intent = intent

    session = AgentSession(
        stt=stt,
        llm=inference.LLM("openai/gpt-4.1-mini"),
        tts=inference.TTS("cartesia/sonic-3"),
        # Accelvoice decides when the caller has finished speaking, and has
        # already waited out the pause by the time it says so.
        turn_handling=TurnHandlingOptions(turn_detection="stt", endpointing={"min_delay": 0}),
    )
    session.on(
        "user_input_transcribed",
        lambda ev: ev.is_final and logger.info("caller: %s", ev.transcript),
    )
    await session.start(agent=assistant, room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
