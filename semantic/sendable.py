"""Whether a value of a type can cross into another task (typesys.crossing_kind), as a SemanticError."""

from semantic.errors import SemanticError
from typesys import Refused, Type, crossing_kind


def refuse_crossing(t: Type, structs: dict, sum_types: dict, crossing: str, node) -> str:
    """`t`'s kind, for a value that crosses as `crossing` ("to a task", "on a channel"); a SemanticError at
    `node` if it can't."""
    try:
        return crossing_kind(t, structs, sum_types)
    except Refused as refused:
        where = 'it is' if not refused.path else (
            f"its field '{refused.path}' is" if refused.path.isidentifier() else f"its part '{refused.path}' is")
        raise SemanticError(f"Can't send a {t} {crossing}: {where} {refused.why}", node) from None
