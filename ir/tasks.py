"""Cancellation: which functions can park, and the checks after calls to them.

A cancelled task returns at its next check: after any call that can park (only then can another task
have cancelled it), and at a loop's safepoint. The IR builder puts a check after each call of a parking
routine or of one of the program's own functions, each going to a way out for what is deferred there;
here, once every function is built, the checks after calls that can't park go, and so do the ways out
no check goes to any more. A function can park if it calls a parking routine, has a loop (whose
safepoint may switch tasks), is in a cycle of calls (each checks at its entry), or calls one that can.

A program that can't reach a spawn has none of this: one task, never cancelled or preempted."""

from dataclasses import fields

import typed_ast as typed
from ir.cfg import build_blocks
from ir.ir import IRBranch, IRCall, IRFlag, IRFunction, IRJump, IRLabel, IRProgram, IRReturn
from typesys import Type

# The runtime's routines that may switch to another task.
PARKING_ROUTINES = frozenset({
    'hornet_join', 'hornet_group_join', 'hornet_group_wait', 'hornet_send', 'hornet_recv', 'hornet_select',
    'hornet_sleep', 'hornet_blocking_call', 'hornet_tcp_connect', 'hornet_tcp_listen', 'hornet_tcp_accept',
    'hornet_tcp_read', 'hornet_tcp_write', 'hornet_tcp_finish'})


def blocking_wrapper(name: str) -> str:
    """The function through which the runtime calls the blocking extern `name` (an extern's own address isn't
    to be had the same way everywhere: one in a shared library is reached through a table). Named as the
    extern, in a stack overflow's report ('blocking' is a keyword: no module has the name)."""
    return f"blocking${name}"


def add_blocking_wrappers(ir_program: IRProgram) -> None:
    """For each blocking extern called, a function of the program's taking its arguments and calling it."""
    for name, (param_types, result_type) in sorted(ir_program.blocking_calls.items()):
        fn = IRFunction(name=blocking_wrapper(name))
        fn.params = [ir_program.ids.new_temp(t) for t in param_types]
        result = None if result_type in (Type.VOID, Type.NEVER) else ir_program.ids.new_temp(result_type)
        fn.return_type = Type.VOID if result is None else result_type
        fn.body = [IRCall(dst=result, name=name, args=list(fn.params)), IRReturn(value=result)]
        ir_program.functions.append(fn)


def is_spawn_entry(name: str) -> bool:
    """Whether `name` is the function a spawn's task starts in (semantic/typed_tree_builder.py's spawn)."""
    return name.startswith('spawn.')


def spawns(functions) -> bool:
    """Whether any of the typed functions spawns."""
    def found(node) -> bool:
        if isinstance(node, tuple):
            return any(found(item) for item in node)
        if isinstance(node, typed._Node):
            return isinstance(node, typed.Spawn) or any(found(getattr(node, f.name)) for f in fields(node))
        return False
    return any(found(fn.body) for fn in functions)


def parking_functions(ir_program: IRProgram) -> set:
    """Names of the program's functions that can park (see the module's docstring)."""
    from optimize.safepoints import loop_headers, recursive_functions
    calls = {fn.name: {i.name for i in fn.body if isinstance(i, IRCall)} for fn in ir_program.functions}
    parks = {fn.name for fn in ir_program.functions
             if calls[fn.name] & PARKING_ROUTINES or loop_headers(build_blocks(fn.body))}
    parks |= recursive_functions(ir_program)
    changed = True
    while changed:
        changed = False
        for name, called in calls.items():
            if name not in parks and called & parks:
                parks.add(name)
                changed = True
    return parks


def drop_needless_checks(ir_program: IRProgram) -> None:
    """Each check after a call of a function that can't park becomes a jump on; each way out no check goes
    to any more goes."""
    if not ir_program.spawns:
        return
    parks = parking_functions(ir_program)
    for fn in ir_program.functions:
        body = list(fn.body)
        for i, instr in enumerate(body):
            if (isinstance(instr, IRBranch) and isinstance(instr.cond, IRFlag) and not instr.cond.loop and i > 0
                    and isinstance(body[i - 1], IRCall) and body[i - 1].name in ir_program.own
                    and body[i - 1].name not in parks):
                body[i] = IRJump(instr.false_label)
        targets = {i.true_label for i in body if isinstance(i, IRBranch) and isinstance(i.cond, IRFlag)}
        kept, at = [], fn.exits_at
        for label, length in fn.exits:
            exit_ir = body[at:at + length]
            assert isinstance(exit_ir[0], IRLabel) and exit_ir[0].name == label, (fn.name, label)
            if label in targets:
                kept += exit_ir
            at += length
        fn.body = body[:fn.exits_at] + kept + body[at:]
        fn.exits = []
