"""Architecture-agnostic IR. Values live in typed Temps (virtual registers).
Every block ends in exactly one terminator (IRJump, IRBranch, IRReturn); no fallthrough.
An instruction that can panic has `where`, the `file:line:col` its panic reports (None: no position).
"""

from dataclasses import dataclass, field
from typing import Optional, Union

from ops import BinaryOp, UnaryOp
from typesys import Type


@dataclass(frozen=True)
class Temp:
    """Virtual register; identity is `id` alone."""
    id: int
    type: Type

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        return isinstance(other, Temp) and self.id == other.id


@dataclass(frozen=True)
class IRConst:
    """Constant operand."""
    value: int
    type: Type


@dataclass(frozen=True)
class IRFlag:
    """`hornet_cancelled`, a byte the runtime sets while the running task is to return (cancelled, and
    not running its `defer`s): only ever a branch's condition, after a call that can park. `loop`: at the
    head of a loop, where the loop's safepoint takes the branch's place (optimize/safepoints.py)."""
    loop: bool = False
    name: str = 'hornet_cancelled'
    type: Type = Type.BOOL


IRValue = Union[Temp, IRConst, IRFlag]


@dataclass
class IRMove:
    """dst = src."""
    dst: Temp
    src: IRValue


@dataclass
class IRBinOp:
    """dst = left OP right. `where` is for a division's panics."""
    dst: Temp
    op: BinaryOp
    left: IRValue
    right: IRValue
    where: Optional[str] = field(default=None, compare=False, repr=False)


@dataclass
class IRUnOp:
    """dst = OP operand."""
    dst: Temp
    op: UnaryOp
    operand: IRValue


@dataclass
class IRCast:
    """dst = src converted to dst.type."""
    dst: Temp
    src: IRValue


@dataclass
class IRCall:
    """dst = name(args); dst None for void."""
    dst: Optional[Temp]
    name: str
    args: list[IRValue]


@dataclass
class IRReturn:
    """Return value; None for bare return."""
    value: Optional[IRValue]


@dataclass
class IRLoad:
    """dst = *(address + offset) at dst.type's width; `offset` is a constant byte count."""
    dst: Temp
    address: IRValue
    offset: int = 0


@dataclass
class IRStore:
    """*(address + offset) = value at value_type's width (the destination's declared type)."""
    address: IRValue
    value: IRValue
    value_type: Type
    offset: int = 0


@dataclass
class IRLocalAddress:
    """dst = address of frame slot `slot` (logical id; offsets resolved at lowering)."""
    dst: Temp
    slot: int


@dataclass
class IRStaticDataAddress:
    """dst = address of a static data label."""
    dst: Temp
    label: str


@dataclass
class IRFunctionAddress(IRStaticDataAddress):
    """dst = address of the function linked as `label` (a symbol, named as the target names them)."""


@dataclass
class IRCopy:
    """Copy value_type's width from src_address + src_offset to dst_address + dst_offset."""
    dst_address: IRValue
    src_address: IRValue
    value_type: Type
    dst_offset: int = 0
    src_offset: int = 0


@dataclass
class IRNullCheck:
    """Panic if pointer is none. Built by the IR builder at each dereference and expanded into a
    branch to a panic block right after the function is built (ir/null_checks.py), so passes and
    backends never see it."""
    pointer: IRValue
    where: Optional[str] = field(default=None, compare=False, repr=False)


@dataclass
class IRBoundsCheck:
    """Panic if unsigned index >= length. The panic reports both, so a backend passes them, after
    the `message`, to the runtime's `routine` (as it does a slice check's value and bound). The
    defaults are an index's; an enum conversion checks its integer against the member count."""
    index: IRValue
    length: IRValue
    where: Optional[str] = field(default=None, compare=False, repr=False)
    message: str = "index out of bounds"
    routine: str = "hornet_panic_index"


@dataclass
class IRSliceBoundsCheck:
    """Panic if unsigned value > bound. `part` says which check of `a[start:end]` this is: its start
    or its end against the length, or ('order') its start against its end."""
    value: IRValue
    bound: IRValue
    where: Optional[str] = field(default=None, compare=False, repr=False)
    part: str = 'start'

    message = "slice bounds out of range"
    ROUTINES = {
        'start': "hornet_panic_slice_start", 'end': "hornet_panic_slice_end", 'order': "hornet_panic_slice_order",
    }

    @property
    def routine(self) -> str:
        return self.ROUTINES[self.part]


@dataclass
class IRSafepoint:
    """Where a task may be stopped: if the runtime's flag is set, call into it (which keeps every
    register). Placed after optimization, by optimize/safepoints.py. `slow` labels the call, placed
    after the function's code, and `back` where it returns to; `cancel`, if any, where it goes instead
    if the task is to return then (an IRFlag's branch's exit, which it replaces)."""
    slow: str
    back: str
    cancel: Optional[str] = None


@dataclass
class IRLabel:
    """Jump target."""
    name: str


@dataclass
class IRJump:
    """Unconditional jump."""
    label: str


@dataclass
class IRBranch:
    """Conditional jump; both targets explicit."""
    cond: IRValue
    true_label: str
    false_label: str


IRInstr = Union[
    IRBinOp,
    IRBoundsCheck,
    IRBranch,
    IRCall,
    IRCast,
    IRCopy,
    IRFunctionAddress,
    IRJump,
    IRLabel,
    IRLoad,
    IRLocalAddress,
    IRMove,
    IRReturn,
    IRSafepoint,
    IRSliceBoundsCheck,
    IRStaticDataAddress,
    IRStore,
    IRUnOp,
]


@dataclass
class IRFunction:
    """One function's IR plus its frame-slot registry (slot id -> width, label).

    `params` are the Temps holding the function's incoming argument words, in order. Hornet's
    calling convention, independent of any target: a composite return value's destination
    address comes first, then each parameter as one word, except str (ptr, len) and slices
    (ptr, len, cap); arrays, structs, sum types, and dicts are passed by address. Where each
    word arrives is the backend's business."""
    name: str
    body: list = field(default_factory=list)
    return_type: Optional[Type] = None
    params: list = field(default_factory=list)
    slot_widths: dict = field(default_factory=dict)
    slot_labels: dict = field(default_factory=dict)
    hidden_return_ptr_slot: Optional[int] = None
    var_slots: dict = field(default_factory=dict)
    temp_homes: dict = field(default_factory=dict)  # named-variable Temp id -> its variable's slot
    exits: list = field(default_factory=list)  # (label, length) of each way out for a cancelled task, in order
    exits_at: int = 0  # where they are in `body` (before optimization: see ir/tasks.py)


@dataclass
class IRProgram:
    """Whole-program IR: functions, static data, semantic registries, and the shared IdAllocator."""
    functions: list = field(default_factory=list)
    string_literals: list = field(default_factory=list)
    type_descriptors: list = field(default_factory=list)
    struct_registry: dict = field(default_factory=dict)
    sum_type_registry: dict = field(default_factory=dict)
    enum_registry: dict = field(default_factory=dict)
    escape_summaries: dict = field(default_factory=dict)  # function name -> per-param escape flags
    ids: object = None
    spawns: bool = False  # whether `main` can reach a spawn: if so, tasks are cancelled and preempted
    own: frozenset = frozenset()  # the link names of the program's own functions
    blocking_calls: dict = field(default_factory=dict)  # blocking extern called -> (its parameters' types, result)
    _empty_str_label: object = None
