"""Tasks: `spawn f(x)` runs a call as a task of its own, `task[T] t = spawn f(x)` keeps it, and `spawn f(x) in g`
puts it in a group; `wait` gives what a task, or a group's tasks, returned. Leaving the block a task or group
is declared in waits for it, in order with the block's `defer`s. A task or group is only ever a local or a
parameter. The spawner goes on; a task runs once something waits, in the order tasks became ready."""

import os
import signal

import pytest

from parser import ParseError
from tests.targets import build_and_run, on_every_target
from tests.test_compiler import (
    GCC_SKIP, _parse, analyze, assert_program_panics, assert_program_semantic_error, assert_program_stdout)
from typed_ast import dump

DECLS = (
    "type Point struct:\n"
    "    int x\n"
    "    int y\n"
    "    def int sum(p):\n"
    "        return p.x + p.y\n"
    "    def move(*p):\n"
    "        p.x += 1\n"
    "type Holder struct:\n"
    "    *int at\n"
    "type Shape is Point | none\n"
    "type Color enum:\n"
    "    Red\n"
    "extern int getpid()\n"
    "def int f(int n):\n"
    "    return n\n"
    "def g():\n"
    "    print('g')\n"
    "def int total([]int xs):\n"
    "    return len(xs)\n"
    "def int held(Holder h):\n"
    "    return 0\n"
    "def int many(int... xs):\n"
    "    return len(xs)\n"
)


def _lines(*lines: str) -> str:
    return "".join(line + "\n" for line in lines)


@pytest.mark.parametrize("statement,message", [
    # What can be spawned: a call of the program's own function, or a method with a value receiver.
    ("spawn print(1)", "'print' is a builtin: only the program's own functions and methods can be spawned"),
    ("spawn getpid()", "'getpid' is an extern"),
    ("spawn Point(1, 2)", r"'spawn' takes a call to a function or a method; `Point\(...\)` makes a value"),
    ("spawn Color(0)", r"`Color\(...\)` makes a value"),
    ("Point p = Point(1, 2)\n    spawn p.move()", "Method 'move' of 'Point' has a pointer receiver, so it can't be"),
    ("spawn missing()", "Call to undeclared function 'missing'"),
    ("spawn f('one')", "Argument 1 to 'f' should be int, got str"),
    # Its arguments can't share memory with the spawner.
    ("spawn total([1])", r"Can't spawn 'total': its parameter 1 is a \[\]int, and would share memory with the "
                         r"spawner -- a task's arguments can't hold a slice, dict, or pointer yet"),
    ("spawn held(Holder(none))", r"its parameter 1 is Holder, which holds a \*int, and would share memory"),
    ("spawn many(1, 2)", r"its parameter 1 is a \[\]int"),
    # What it gives must be what the task or group is of.
    ("spawn f(1)", r"'f' gives a value \(int\) that nothing would use -- keep its task \(`task\[int\] t = spawn"),
    ("task[int] t = spawn g()", r"'g' gives nothing, so it is spawned as a task without a result type, not a "
                                r"task\[int\]"),
    ("task t = spawn f(1)", r"'f' gives int, so it is spawned as a task\[int\], not a task"),
    ("task[str] t = spawn f(1)", r"spawned as a task\[int\], not a task\[str\]"),
    ("group[int] gs\n    spawn g() in gs", r"'g' gives nothing, so it is spawned as a group without a result type"),
    ("group gs\n    spawn f(1) in gs", r"'f' gives int, so it is spawned as a group\[int\], not a group"),
    ("int n = 0\n    spawn g() in n", "'spawn ... in' takes a group to spawn into, got int"),
    # How a task or a group is declared.
    ("task[int] t", r"A task is declared with the spawn it is the task of, as in `task\[int\] t = spawn f\(\)`"),
    ("task[int] t = 5", "A task is declared with the spawn it is the task of"),
    ("group gs\n    group hs = gs", "A group is declared empty, as in `group hs`"),
    ("int n = spawn f(1)", r"A spawn gives a task, which 'n' \(declared int\) can't hold"),
    ("group[int] gs\n    task[int] t = spawn f(1) in gs", "A task spawned into a group is the group's"),
    ("for task t = spawn g(); true; t = t:\n        break", "A for-loop's init clause can't declare a task"),
    # Neither is ever anywhere else but where it is declared, or given as a parameter of its type.
    ("task t = spawn g()\n    t = spawn g()", "A spawn gives a task, which is declared with it"),
    ("task t = spawn g()\n    task u = spawn g()\n    t = u", r"'t' is a task \(task\), which can't be assigned"),
    ("task[int] t = spawn f(1)\n    print(t)", r"'t' is a task \(task\[int\]\): it can only be waited for "
                                             r"\(`wait\(t\)`\), cancelled, or given to a function's task parameter"),
    ("group gs\n    _ = gs", r"'gs' is a group \(group\): it can only be spawned into \(`spawn f\(\) in gs`\), "
                             r"waited for"),
    ("task t = spawn g()\n    *int p = &t", "'t' is a task"),
    ("task t = spawn g()\n    task u = spawn g()\n    bool same = t == u", "'t' is a task"),
    ("group gs\n    takes_int(gs)", "'gs' is a group"),
    ("wait(1)", "'wait' takes a task or a group, got int"),
    ("wait()", r"'wait' takes one task or group, got 0 argument\(s\)"),
])
def test_what_is_refused(statement, message):
    assert_program_semantic_error(
        DECLS + "def takes_int(int n):\n    return\n" + f"def int main():\n    {statement}\n    return 0\n", message)


@pytest.mark.parametrize("declaration,message", [
    ("type S struct:\n    task t\n", "Field 't' can't be a task"),
    ("type U is int | group\n", "A sum type's variant can't be a group"),
    ("def task make():\n    return\n", "A function's result can't be a task"),
    ("def f([]task ts):\n    return\n", "A slice's element can't be a task"),
    ("def f([2]group gs):\n    return\n", "An array's element can't be a group"),
    ("def f(dict[int]task ts):\n    return\n", "A dict's value can't be a task"),
    ("def f(*group g):\n    return\n", "What a pointer points to can't be a group"),
    ("def f(task[group] t):\n    return\n", "A task's result can't be a group"),
    ("extern int e(task t)\n", "Extern function 'e''s parameter 't' can't be a task"),
    ("def wait():\n    return\n", "'wait' is a builtin and can't be redefined"),
])
def test_where_a_task_or_group_cannot_be(declaration, message):
    assert_program_semantic_error(declaration + "def int main():\n    return 0\n", message)


@pytest.mark.parametrize("statement,message", [
    ("spawn f", "'spawn' takes a call, as in `spawn work.job.`"),
    ("spawn 5", "'spawn' takes a call"),
    ("spawn f(1) in", "Expected an expression"),
    ("task[int t = spawn f(1)", r"Expected '\]' after a task's own result type"),
])
def test_what_does_not_parse(statement, message):
    with pytest.raises(ParseError, match=message):
        _parse(f"def int main():\n    {statement}\n    return 0\n")


def test_a_spawn_is_a_call_from_a_function_of_its_own():
    # The task starts in a function made for the spawn, given a block with room for the result and the
    # arguments, stored there where the spawn is; and the task is waited for when its block is left.
    source = "def int f(int n):\n    return n\ndef int main():\n    task[int] t = spawn f(2)\n    return wait(t)\n"
    tree = dump(analyze(_parse(source)))
    assert tree.endswith(
        "function main() -> int\n"
        "  Declare symbol=t#1\n"
        "    init:\n"
        "      Spawn entry=spawn.0$f block=block : task[int]\n"
        "        args:\n"
        "          IntLit value=2 : int\n"
        "  Defer\n"
        "    call:\n"
        "      Join : void\n"
        "        value:\n"
        "          Local symbol=t#1 : task[int]\n"
        "  Return\n"
        "    value:\n"
        "      Wait : int\n"
        "        value:\n"
        "          Local symbol=t#1 : task[int]\n"
        "\n"
        "function spawn.0$f(block#2: *block) -> void\n"
        "  Assign\n"
        "    target:\n"
        "      FieldAccess name=result index=0 through_pointer=true : int\n"
        "        base:\n"
        "          Local symbol=block#2 : *block\n"
        "    value:\n"
        "      Call name=f kind=function : int\n"
        "        args:\n"
        "          FieldAccess name=a0 index=1 through_pointer=true : int\n"
        "            base:\n"
        "              Local symbol=block#2 : *block\n")


@GCC_SKIP
def test_results_come_through_wait():
    assert_program_stdout(
        DECLS +
        "def Point point(int n):\n"
        "    return Point(n, n * 2)\n"
        "def str name(int n):\n"
        "    return format('task {}', n)\n"
        "def Shape shape(bool some):\n"
        "    if some:\n"
        "        return Point(3, 4)\n"
        "    return none\n"
        "def [3]int three(int n):\n"
        "    return [n, n + 1, n + 2]\n"
        "def int main():\n"
        "    task[int] a = spawn f(7)\n"
        "    task[Point] b = spawn point(5)\n"
        "    task[str] c = spawn name(3)\n"
        "    task[Shape] d = spawn shape(true)\n"
        "    task[[3]int] e = spawn three(10)\n"
        "    task[int] m = spawn Point(20, 22).sum()\n"
        "    print(wait(a))\n"
        "    print(wait(b))\n"
        "    print(wait(b).y)\n"            # waiting again gives the same
        "    print(wait(c))\n"
        "    print(wait(d))\n"
        "    print(wait(e))\n"
        "    print(wait(m))\n"
        "    return 0\n",
        _lines("7", "Point(x: 5, y: 10)", "10", "task 3", "Point(x: 3, y: 4)", "[3]int[10, 11, 12]", "42"))


@GCC_SKIP
@pytest.mark.fixed_order
def test_the_spawner_goes_on_and_tasks_run_in_turn_as_it_waits():
    assert_program_stdout(
        "def say(str s):\n"
        "    print(s)\n"
        "def int main():\n"
        "    task a = spawn say('a')\n"
        "    spawn say('b')\n"
        "    task c = spawn say('c')\n"
        "    print('spawned')\n"
        "    wait(c)\n"                     # a, b, and c each run to their end, in the order spawned
        "    print('waited')\n"
        "    wait(a)\n"
        "    return 0\n",
        _lines("spawned", "a", "b", "c", "waited"))


@GCC_SKIP
@pytest.mark.fixed_order
def test_leaving_a_block_waits_for_its_tasks_in_order_with_its_defers():
    assert_program_stdout(
        "def note(str s):\n"
        "    print(s)\n"
        "def int early(int n):\n"
        "    defer note('first defer')\n"
        "    spawn note('a task')\n"
        "    defer note('second defer')\n"
        "    if n > 0:\n"
        "        return n\n"                # the second defer, the task, then the first defer
        "    note('the end')\n"
        "    return 0\n"
        "def loops():\n"
        "    for int i = 0; i < 3; i += 1:\n"
        "        spawn note(format('task {}', i))\n"
        "        if i == 1:\n"
        "            continue\n"
        "        if i == 2:\n"
        "            break\n"
        "        note(format('end of {}', i))\n"
        "    group gs\n"
        "    for i in []int[1, 2]:\n"
        "        spawn note(format('in the group: {}', i)) in gs\n"
        "    note('loop done')\n"           # the group's tasks are waited for as the function ends
        "def int main():\n"
        "    print(early(1))\n"
        "    print(early(0))\n"
        "    loops()\n"
        "    return 0\n",
        _lines("second defer", "a task", "first defer", "1",
               "the end", "second defer", "a task", "first defer", "0",
               "end of 0", "task 0", "task 1", "task 2",
               "loop done", "in the group: 1", "in the group: 2"))


@GCC_SKIP
def test_a_group_gives_its_results_in_the_order_spawned():
    # Each task waits for one of its own, so they are done in another order than they were spawned.
    assert_program_stdout(
        "def int square(int n):\n"
        "    return n * n\n"
        "def int slow(int n):\n"
        "    task[int] t = spawn square(n)\n"
        "    return wait(t) + 1\n"
        "def int fast(int n):\n"
        "    return n\n"
        "def add(group[int] gs, int n):\n"            # a group given to a function, which spawns into it
        "    spawn fast(n) in gs\n"
        "def int main():\n"
        "    group[int] gs\n"
        "    spawn slow(3) in gs\n"
        "    add(gs, 100)\n"
        "    spawn slow(4) in gs\n"
        "    print(wait(gs))\n"
        "    spawn fast(5) in gs\n"
        "    print(wait(gs))\n"                       # all of them so far
        "    group none_kept\n"
        "    wait(none_kept)\n"                       # (an empty group: nothing to wait for)
        "    return 0\n",
        _lines("[]int[10, 100, 17]", "[]int[10, 100, 17, 5]"))


@GCC_SKIP
def test_many_tasks_and_tasks_of_tasks(monkeypatch):
    if os.environ.get('HORNET_GC_STRESS'):
        monkeypatch.setenv('HORNET_GC_STRESS', '1000')  # (each collection looks through every task)
    assert_program_stdout(
        "def int leaf(int n):\n"
        "    return n % 10\n"
        "def int branch(int n):\n"
        "    group[int] gs\n"
        "    for int i = 0; i < 10; i += 1:\n"
        "        spawn leaf(n + i) in gs\n"
        "    int total = 0\n"
        "    for x in wait(gs):\n"
        "        total += x\n"
        "    return total\n"
        "def int main():\n"
        "    group[int] gs\n"
        "    for int i = 0; i < 1000; i += 1:\n"     # 1,000 tasks, each of 10: 11,000 in all
        "        spawn branch(i) in gs\n"
        "    int total = 0\n"
        "    for x in wait(gs):\n"
        "        total += x\n"
        "    print(total)\n"
        "    group untyped\n"
        "    for int i = 0; i < 10000; i += 1:\n"    # 10,000 at once, none of them kept once done
        "        spawn idle(i) in untyped\n"
        "    return 0\n"
        "def idle(int n):\n"
        "    return\n",
        "45000\n")


def _gc_stress(monkeypatch, every: str) -> None:
    """Collect before every `every`th allocation (and poison what is freed), whatever the tier."""
    monkeypatch.setenv('HORNET_GC_STRESS', every)
    monkeypatch.setenv('HORNET_GC_POISON', '1')


@GCC_SKIP
def test_what_waiting_tasks_hold_is_kept(monkeypatch):
    # Each task holds a str and a slice on its stack while it waits for one of its own, which allocates:
    # collections meanwhile must find them on the waiting tasks' stacks, in their blocks, and in groups.
    _gc_stress(monkeypatch, '1')
    assert_program_stdout(
        "def str churn(int n):\n"
        "    str s = ''\n"
        "    for int i = 0; i < n; i += 1:\n"
        "        s = s + format('{}', i % 10)\n"
        "    return s\n"
        "def str hold(int n):\n"
        "    str mine = format('held {}', n)\n"
        "    []int xs = [n, n + 1]\n"
        "    task[str] t = spawn churn(20)\n"
        "    str got = wait(t)\n"
        "    return format('{} {} {}', mine, xs, len(got))\n"
        "def int main():\n"
        "    group[str] gs\n"
        "    for int i = 0; i < 30; i += 1:\n"
        "        spawn hold(i) in gs\n"
        "    []str all = wait(gs)\n"
        "    print(all[0])\n"
        "    print(all[29])\n"
        "    return 0\n",
        _lines("held 0 []int[0, 1] 20", "held 29 []int[29, 30] 20"))


@GCC_SKIP
def test_a_panic_in_a_task_says_which_task():
    assert_program_panics(
        "def int boom(int n):\n"
        "    []int xs = [n]\n"
        "    return xs[n]\n"
        "def int main():\n"
        "    print('before')\n"
        "    task[int] t = spawn boom(3)\n"
        "    return wait(t)\n",
        "index out of bounds: index 3, length 1 (in a task spawned at program.lang:6:19)", "before\n")


@GCC_SKIP
def test_a_task_s_stack_size_is_a_setting(monkeypatch):
    # Deeper than a task's 1 MB stack holds, but not 8 MB.
    source = (
        "def int depth(int n):\n"
        "    if n == 0:\n"
        "        return 0\n"
        "    return depth(n - 1) + 1\n"
        "def int main():\n"
        "    task[int] t = spawn depth(100000)\n"
        "    print(wait(t))\n"
        "    return 0\n")
    if os.environ.get('HORNET_GC_STRESS'):
        monkeypatch.setenv('HORNET_GC_STRESS', '1000')
    small = on_every_target(lambda target: build_and_run(source, target), agree=False)
    assert (small.returncode, small.stderr) == (
        -signal.SIGABRT, "panic: stack overflow in 'depth' (in a task spawned at p.ht:6:19)\n")
    monkeypatch.setenv('HORNET_TASK_STACK', '8M')
    large = on_every_target(lambda target: build_and_run(source, target))
    assert (large.returncode, large.stdout, large.stderr) == (0, "100000\n", "")
    monkeypatch.setenv('HORNET_TASK_STACK', 'lots')
    wrong = on_every_target(lambda target: build_and_run(source, target))
    assert (wrong.returncode, wrong.stderr) == (
        -signal.SIGABRT, "panic: HORNET_TASK_STACK is a task's stack size, at least 16K, as in 1M or 65536: got "
                         "'lots'\n")


@GCC_SKIP
def test_a_frame_larger_than_the_protected_memory_still_overflows_cleanly(monkeypatch):
    # Each call's frame is over 100 KB: it touches its pages as it grows, so it faults in the protected memory
    # below the task's stack rather than stepping past it into whatever is below (another task's stack).
    source = (
        "def int wide(int n):\n"
        + "".join(f"    [2000]int t{i}\n    t{i}[n % 2000] = n\n" for i in range(7))
        + "    return wide(n + 1) + t0[0] + t6[0]\n"
        "def int quiet(int n):\n"
        "    return n\n"
        "def int main():\n"
        "    print('before')\n"
        "    group[int] gs\n"
        "    spawn quiet(1) in gs\n"
        "    spawn wide(0) in gs\n"
        "    spawn quiet(2) in gs\n"
        "    print(wait(gs))\n"
        "    return 0\n")
    if os.environ.get('HORNET_GC_STRESS'):
        monkeypatch.setenv('HORNET_GC_STRESS', '1000')
    result = on_every_target(lambda target: build_and_run(source, target))
    assert (result.returncode, result.stdout, result.stderr) == (
        -signal.SIGABRT, "before\n", "panic: stack overflow in 'wide' (in a task spawned at p.ht:23:5)\n")


def test_a_frame_of_64_kb_or_more_probes_its_pages():
    from compile import generate_asm
    from target import Target
    source = "def int wide():\n" + "".join(f"    [2000]int t{i}\n" for i in range(5)) + \
        "    return t0[0]\ndef int main():\n    return wide()\n"
    for target in ('x86_64-linux', 'x86_64-macos', 'aarch64-linux', 'aarch64-macos'):
        asm = generate_asm(analyze(_parse(source)), target=Target.parse(target))
        wide = asm[asm.index('wide$:'):asm.index('main:')]
        assert '.Lstack_probe_' in wide and ('movq    $0, 0(%rsp)' in wide or 'str     xzr, [sp]' in wide), target
        assert '.Lstack_probe_' not in asm[asm.index('main:'):], target
    windows = generate_asm(analyze(_parse(source)), target=Target.parse('x86_64-windows'))
    assert '___chkstk_ms' in windows and '.Lstack_probe_' not in windows
