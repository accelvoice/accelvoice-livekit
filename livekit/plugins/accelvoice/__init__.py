"""Accelvoice plugin for LiveKit Agents.

Streaming speech-to-text from Accel1, with two things on the same socket that
a transcript alone cannot give: the end of the caller's turn, judged from how
they sound and not from how long they have been quiet, and a reading of every
authored question several times a second while they are still speaking.

See https://accelvoice.io/docs/livekit for more information.
"""

from livekit.agents import Plugin

from .log import logger
from .stt import STT, DecisionReading, EndOfTurnReading, SpeechStream
from .version import __version__

__all__ = [
    "STT",
    "DecisionReading",
    "EndOfTurnReading",
    "SpeechStream",
    "__version__",
    "logger",
]


class AccelvoicePlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(AccelvoicePlugin())
