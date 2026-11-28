"""Types for existing JSON records; these do not change their serialized format."""
from typing import Any, Protocol, TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from .analysis import Frame
    from .sources import RingBuffer


class _PluckLabelRequired(TypedDict):
    sample: int
    string: int | None
    fret: int | None
    uncertain: bool


class PluckLabel(_PluckLabelRequired, total=False):
    suggestion: dict[str, Any]


class LabelState(TypedDict):
    events: list[PluckLabel]
    suggestion_runs: list[dict[str, Any]]
    no_notes: bool
    verified: bool
    partition: str


class StringFret(TypedDict):
    string: int
    fret: int


class TimedPrediction(TypedDict):
    time_s: float
    positions: list[StringFret]


class AudioIdentity(TypedDict):
    sample_rate: int
    samples: int
    waveform_sha256: str


class Analyzer(Protocol):
    name: str
    mode: str
    sr: int

    def process(self, ring: "RingBuffer") -> "Frame": ...
