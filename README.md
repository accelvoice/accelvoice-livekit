# Accelvoice for LiveKit Agents

Speech-to-text from [Accelvoice](https://accelvoice.io) for
[LiveKit Agents](https://docs.livekit.io/agents/), with two things on the same
connection that a transcript alone cannot give:

- **The end of the turn.** The API closes a turn when the caller sounds
  finished, not when they have merely gone quiet.
- **Decisions.** Your own questions about what the caller wants, answered
  several times a second while they are still speaking.

## Installation

```bash
pip install livekit-plugins-accelvoice
```

Create an API key in the [console](https://console.accelvoice.io) and set it
as `ACCELVOICE_API_KEY`.

## Usage

```python
from livekit.agents import AgentSession, TurnHandlingOptions
from livekit.plugins import accelvoice

session = AgentSession(
    stt=accelvoice.STT(),
    turn_handling=TurnHandlingOptions(
        # let Accelvoice decide when the caller has finished speaking
        turn_detection="stt",
        # it has already waited out the pause, so do not wait again
        endpointing={"min_delay": 0},
    ),
    # ... llm, tts, etc.
)
```

That is all a transcript and turn detection need.

The plugin also reports a preflight transcript as soon as the caller sounds
finished, a little before the final one. With LiveKit's preemptive generation
on, the reply is started from it.

## Decisions

Give the STT the questions you want answered, and listen for
`decision_updated`. A reading arrives while the caller is still speaking, so
the agent can prepare before the turn ends.

```python
stt = accelvoice.STT(
    questions=[
        {
            "id": "refund",
            "question": "Is the caller requesting a refund?",
            "options": [
                {"id": "yes", "text": "Yes"},
                {"id": "no", "text": "No"},
                {"id": "unclear", "text": "Not enough information"},
            ],
        }
    ],
)


@stt.on("decision_updated")
def on_decision(reading: accelvoice.DecisionReading) -> None:
    print(reading.selected)  # {"refund": "yes"}
```

A reading can change until `reading.final` is true, which it is on the one
reading made as the turn closes. `reading.results` carries every option with
its probability.

### Changing the questions during a call

`stt.update_options(questions=...)` sends the new questions to the open
session, and the next reading answers them. Changes made within a second of
each other are sent together, as they stand at the end of that second.

### The conversation

A short answer such as "yes" means something only next to what it answers.
`stt.update_options(messages=...)` gives the questions the conversation to be
read against: its last six turns at most, as they now stand, replacing what
was sent before. Nothing of the conversation is sent unless you send it:

```python
@session.on("conversation_item_added")
def on_item(ev) -> None:
    turns = [
        {"role": item.role, "content": item.text_content}
        for item in session.history.items
        if getattr(item, "role", None) in ("user", "assistant") and item.text_content
    ]
    stt.update_options(messages=turns[-6:])
```

`end_of_turn_updated` reports the API's own judgement of whether the caller
has finished, as an `EndOfTurnReading` with `status`, `probability` and
`threshold`.

## Options

| Option | What it does |
|---|---|
| `questions` | The questions to decide. Leave out for transcription and turns alone. |
| `messages` | The conversation so far, up to six turns. See above. |
| `language` | Two-letter language to transcribe, or `"auto"` to detect it, the same as leaving it out. Each transcript carries the language it was transcribed in. |
| `eagerness` | `"high"` closes a turn soonest, `"low"` waits longest. |
| `window_ms` | How much recent audio each decision reading considers. |
| `updates_interval_ms` | How often a decision reading is reported. |
| `reset_each_turn` | Whether each turn's readings forget earlier audio. Default `True`. |
| `api_key` | The server key. Read from `ACCELVOICE_API_KEY` when left out. |

`stt.update_options(...)` changes any of them during a call. The questions
and messages change in place; any other option moves an open stream to a new
session.

Audio goes to the API at 16 kHz, the rate the model listens at; the plugin
resamples whatever the room delivers.

## Licence

Apache-2.0. Use of the Accelvoice API is governed by the Accelvoice terms of
service.
