# Changelog

## Unreleased

The questions change in place during a call, and `add_message` gives the
questions the conversation to be read against. Neither is sent more than
once a second.

## 0.1.0

First version: `accelvoice.STT` for LiveKit Agents, with transcripts, turn
detection, a preflight transcript for early replies, and the `decision_updated`
and `end_of_turn_updated` events.
