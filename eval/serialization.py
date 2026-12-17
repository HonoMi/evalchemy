"""Shared JSON fallback for evaluation previews and saved result files."""

import math

from lm_eval.utils import handle_non_serializable as _original_handle


_BIT_CAP = 15_000


def _estimated_digits(value):
    return int(value.bit_length() * math.log10(2)) + 1


def handle_non_serializable_extended(value):
    """Preserve normal values; summarize enormous SymPy integers and rationals.

    The fallback changes only the saved representation of a parsed answer. Raw
    model outputs and already-computed labels/metrics are retained unchanged.
    """
    try:
        from sympy import Integer, Rational

        if isinstance(value, Integer):
            if value.p.bit_length() <= _BIT_CAP:
                try:
                    return str(int(value))
                except ValueError:
                    # Python's decimal-conversion guard can be below _BIT_CAP.
                    pass
            return f"<Integer ~{_estimated_digits(value.p)} digits>"

        if isinstance(value, Rational):
            if max(value.p.bit_length(), value.q.bit_length()) <= _BIT_CAP:
                try:
                    return str(value)
                except ValueError:
                    pass
            return f"<Rational {_estimated_digits(value.p)}/{_estimated_digits(value.q)} digits>"
    except ModuleNotFoundError:
        pass

    return _original_handle(value)
