# Changelog

## 0.1.0

The first release. Needs `accelvoice` 1.2.

`accelvoice.STT` for LiveKit Agents: interim and final transcripts, each with
the language the API transcribed in (the one set, or the one it detected);
turn detection; a preflight transcript for early replies; and the
`decision_updated` and `end_of_turn_updated` events. The questions change in
place during a call, and `messages` gives them the conversation to be read
against: the last six turns, sent whole each time. Audio goes to the API at
16 kHz.
