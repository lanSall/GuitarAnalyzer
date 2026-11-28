"""Bounded label-edit history independent of Qt widgets and audio playback."""
from copy import deepcopy

from .records import LabelState

Snapshot = tuple[LabelState, int | None]


class AnnotationHistory:
    def __init__(self, limit: int = 50):
        self.limit = limit
        self.undo_stack: list[Snapshot] = []
        self.redo_stack: list[Snapshot] = []
        self.saved: LabelState | None = None
        self.last: LabelState | None = None

    @property
    def can_undo(self) -> bool:
        return bool(self.undo_stack)

    @property
    def can_redo(self) -> bool:
        return bool(self.redo_stack)

    def mark_saved(self, state: LabelState, *, reset: bool = False) -> None:
        if reset:
            self.undo_stack.clear()
            self.redo_stack.clear()
        self.saved = deepcopy(state)
        self.last = deepcopy(state)

    def record(self, state: LabelState, selected_sample: int | None) -> bool:
        if self.last is not None and state != self.last:
            self.undo_stack.append((deepcopy(self.last), selected_sample))
            del self.undo_stack[:-self.limit]
            self.redo_stack.clear()
        return self.restored(state)

    def restored(self, state: LabelState) -> bool:
        self.last = deepcopy(state)
        return state != self.saved

    def undo(self, state: LabelState, selected_sample: int | None) -> Snapshot | None:
        if not self.undo_stack:
            return None
        self.redo_stack.append((deepcopy(state), selected_sample))
        return self.undo_stack.pop()

    def redo(self, state: LabelState, selected_sample: int | None) -> Snapshot | None:
        if not self.redo_stack:
            return None
        self.undo_stack.append((deepcopy(state), selected_sample))
        return self.redo_stack.pop()
