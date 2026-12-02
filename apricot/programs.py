from __future__ import annotations


class CallableProgram:
    """Takes in a symbolic assignment and returns a boolean value."""

    def __call__(self, assignment: dict[str, int]) -> bool:
        raise NotImplementedError()

    def __and__(self, other: CallableProgram) -> CallableProgram:
        return ConjunctionProgram(self, other)


class ConjunctionProgram(CallableProgram):
    """Conjunction (AND) of two programs."""

    def __init__(self, left: CallableProgram, right: CallableProgram):
        self.left = left
        self.right = right

    def __call__(self, assignment: dict[str, int]) -> bool:
        return self.left(assignment) and self.right(assignment)
