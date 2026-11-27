"""Known sequences for scoring: let-ring single notes, and first-position chord progressions.

Picking notes are (string number, fret) with string 1 = high E, the same convention as labels.csv.
Chord exercises are library names; shapes come from VOICINGS (index 0 = low E).
"""
from .guitar import OPEN_MIDI, VOICINGS, tab_string

EXERCISES = {
    "open_strings": (
        "Open strings low to high and back",
        [(6, 0), (5, 0), (4, 0), (3, 0), (2, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0)],
    ),
    "c_arpeggio": (
        "C chord shape x32010, one string at a time, up and back",
        [(5, 3), (4, 2), (3, 0), (2, 1), (1, 0), (2, 1), (3, 0), (4, 2)],
    ),
    "g_d_arpeggios": (
        "G shape 320003 low to high, then D shape xx0232 low to high",
        [(6, 3), (5, 2), (4, 0), (3, 0), (2, 0), (1, 3), (4, 0), (3, 2), (2, 3), (1, 2)],
    ),
    "octaves": (
        "Octaves over a ringing root: E E E, A A A, D D",
        [(6, 0), (4, 2), (1, 0), (5, 0), (3, 2), (1, 5), (4, 0), (2, 3)],
    ),
}

# First-position shapes for live Chords mode. One down-strum each, about one per second.
CHORD_EXERCISES = {
    "cowboy": (
        "C G Am F, one down-strum each, about one per second, let the previous chord ring",
        ["C", "G", "Am", "F"],
    ),
    "folk": (
        "G D Em C, one down-strum each, about one per second, let the previous chord ring",
        ["G", "D", "Em", "C"],
    ),
    "walk": (
        "C D Em E F G A Am, one down-strum of each, about one per second",
        ["C", "D", "Em", "E", "F", "G", "A", "Am"],
    ),
}


def midi_of(string, fret):
    return OPEN_MIDI[6 - string] + fret


def ascii_tab(notes):
    """Six-line tab of a note sequence, high E on top."""
    lines = {s: f"{'eBGDAE'[s - 1]}|-" for s in range(1, 7)}
    for string, fret in notes:
        for s in lines:
            lines[s] += (str(fret) if s == string else "-" * len(str(fret))) + "--"
    return "\n".join(lines[s] + "|" for s in range(1, 7))


def chord_shape(name):
    """{string index 0 = low E: fret} for a library voicing."""
    return {i: f for i, f in enumerate(VOICINGS[name]) if f is not None}


def chord_shapes(names):
    return [chord_shape(n) for n in names]


def ascii_chords(names):
    """One line per chord: name and x32010-style shape."""
    return "\n".join(f"{name:4} {tab_string(chord_shape(name))}" for name in names)
