# Changelog

## Unreleased

The questions change in place during a call, and `messages` gives them the
conversation to be read against: the last six turns, sent whole each time.
Needs `accelvoice` 1.2.

Audio goes to the API at 16 kHz instead of 24 kHz: the model listens at
16 kHz, so it is read as it is sent.

## 0.1.0

First version: `accelvoice.STT` for LiveKit Agents, with transcripts, turn
detection, a preflight transcript for early replies, and the `decision_updated`
and `end_of_turn_updated` events.
