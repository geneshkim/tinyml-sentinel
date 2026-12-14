"""Exceptions shared between the runner and the Stream."""


class ContextOverflow(Exception):
    """Raised by a full-mode Stream when feed would exceed the model's context length.

    The runner records where it happened and moves on to the next scenario (SDD 3.3.5).
    """
