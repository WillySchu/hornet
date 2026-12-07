"""Channels: `chan[T](n)` makes one with room for n values (0: each send waits for its receive). `send(c, v)`
waits for room; `recv(c)` waits for a value, giving T's variants or `closed` once c is closed and drained;
`close(c)` closes it. `select` takes the first arm that can go, picking among those ready at random, or its
`else` if none can. When every task is blocked, the program panics and says where each one is."""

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
    "type Holder struct:\n"
    "    []int xs\n"
    "type Next is int | closed\n"
    "type Maybe is int | none\n"
)


def _lines(*lines: str) -> str:
    return "".join(line + "\n" for line in lines)


def _main(*lines: str) -> str:
    return DECLS + "def int main():\n" + "".join(f"    {line}\n" for line in lines) + "    return 0\n"


@pytest.mark.parametrize("statement,message", [
    ("chan[int] c\n    send(c, 'one')", "Argument 2 to 'send' should be int, got str"),
    # What is sent can't share memory with the sender.
    ("chan[[]int] c\n    send(c, [1])", r"Can't send a \[\]int on a channel: it would share memory with the sender -- "
                                       r"what is sent can't hold a slice, dict, or pointer yet"),
    ("chan[Holder] c\n    send(c, Holder([1]))", r"Can't send a Holder, which holds a \[\]int, on a channel"),
    ("chan[*int] c\n    int n = 1\n    send(c, &n)", r"Can't send a \*int on a channel"),
    # What is received is its own sum, with `closed`.
    ("chan[Next] c\n    print(recv(c))", r"Receiving from a chan\[Next\] would give `closed` both as a value and as "
                                        r"the channel's being closed -- send a sum without `closed`"),
    ("chan[int] c\n    int n = recv(c)", r"Cannot initialize 'n' \(declared int\) with a value of type int \| closed"),
    ("chan[task] c", r"A channel's element can't be a task \(task\)"),
    ("chan[int] c = chan[int]('two')", "A channel's capacity is an int, got str"),
    ("send(1, 2)", "'send' takes a channel, got int"),
    ("recv(1)", "'recv' takes a channel, got int"),
    ("close('c')", "'close' takes a channel, got str"),
    ("chan[int] c\n    for i, v in c:\n        print(v)", "'for ... in' over a channel takes one name"),
    ("dict[chan[int]]int d", r"'chan\[int\]' can't be a dict's own key type"),
])
def test_what_is_refused(statement, message):
    assert_program_semantic_error(_main(statement), message)


def test_the_builtins_can_t_be_redefined():
    assert_program_semantic_error("def send():\n    return\ndef int main():\n    return 0\n",
                                  "'send' is a builtin and can't be redefined")


@pytest.mark.parametrize("statement,message", [
    ("chan[int] c\n    select:\n        print(c)", r"A select's arm is `recv\(c\):`, `recv\(c\) as NAME:`, "
                                                     r"`send\(c, value\):`, or `else:`"),
    ("chan[int] c\n    select:\n        recv(c, 1):\n            print(1)", "A select's arm is"),
    ("chan[int] c\n    select:\n        send(c) as v:\n            print(1)", "A select's arm is"),
    ("chan[int] c\n    select:\n        else:\n            print(1)\n        recv(c):\n            print(2)",
     "A select's 'else' is its last arm"),
    ("select:\n        else:\n            print(1)", "A select needs at least one `recv` or `send` arm"),
    ("chan[closed] c", "got 'closed'"),
])
def test_what_does_not_parse(statement, message):
    with pytest.raises(ParseError, match=message):
        _parse(_main(statement))


def test_what_recv_gives():
    # T's variants and `closed`, flowing into any declared sum of the same; a sum's own variants are flattened.
    tree = dump(analyze(_parse(_main(
        "chan[int] c = chan[int](1)",
        "Next n = recv(c)",
        "chan[Maybe] m = chan[Maybe](1)",
        "match recv(m) as v:",
        "    is int:",
        "        print(v)",
        "    is none:",
        "        print('none')",
        "    is closed:",
        "        print('closed')",
        "select:",
        "    recv(c) as got:",
        "        print(got)"))))
    assert 'Recv' in tree and 'MakeChan' in tree and 'Select' in tree
    assert 'int | closed' in tree and 'int | none | closed' in tree


@GCC_SKIP
@pytest.mark.fixed_order
def test_values_pass_in_order_and_wait_for_each_other():
    assert_program_stdout(
        DECLS +
        "def produce(chan[int] out, int n):\n"
        "    for int i = 0; i < n; i += 1:\n"
        "        print(format('send {}', i))\n"
        "        send(out, i)\n"
        "    close(out)\n"
        "def int main():\n"
        "    chan[int] c\n"            # unbuffered: each send waits for its receive
        "    spawn produce(c, 3)\n"
        "    for v in c:\n"
        "        print(format('got {}', v))\n"
        "    print(recv(c))\n"
        "    chan[Point] b = chan[Point](2)\n"   # buffered: sends go on until it is full
        "    send(b, Point(1, 2))\n"
        "    send(b, Point(3, 4))\n"
        "    close(b)\n"
        "    for p in b:\n"
        "        print(p)\n"
        "    match recv(b) as v:\n"
        "        is Point:\n"
        "            print(v.x)\n"
        "        is closed:\n"
        "            print('drained')\n"
        "    return 0\n",
        _lines("send 0", "send 1", "got 0", "got 1", "send 2", "got 2", "closed",
               "Point(x: 1, y: 2)", "Point(x: 3, y: 4)", "drained"))


@GCC_SKIP
@pytest.mark.fixed_order
def test_a_full_channel_blocks_its_sender():
    assert_program_stdout(
        "def fill(chan[str] c):\n"
        "    for int i = 0; i < 4; i += 1:\n"
        "        send(c, format('v{}', i))\n"
        "        print(format('sent {}', i))\n"
        "    close(c)\n"
        "def int main():\n"
        "    chan[str] c = chan[str](2)\n"
        "    task t = spawn fill(c)\n"
        "    chan[none] pause\n"
        "    select:\n"            # doesn't wait: fill hasn't run yet
        "        recv(pause):\n"
        "            print('never')\n"
        "        else:\n"
        "            print('nothing ready')\n"
        "    print(recv(c))\n"         # (only waiting lets fill run; the receives move v3 in)
        "    for v in c:\n"
        "        print(v)\n"
        "    return 0\n",
        _lines("nothing ready", "sent 0", "sent 1", "sent 2", "'v0'", "v1", "v2", "v3", "sent 3"))


@GCC_SKIP
def test_select_takes_what_is_ready():
    assert_program_stdout(
        "def int pick(chan[int] a, chan[str] b):\n"
        "    select:\n"
        "        recv(a) as v:\n"
        "            return 1\n"
        "        send(b, 'x'):\n"
        "            return 2\n"
        "def int main():\n"
        "    chan[int] a = chan[int](1)\n"
        "    chan[str] b\n"            # no receiver: only `a` can go
        "    send(a, 5)\n"
        "    print(pick(a, b))\n"
        "    chan[str] roomy = chan[str](1)\n"
        "    print(pick(a, roomy))\n"  # `a` is now empty
        "    print(recv(roomy))\n"
        "    close(a)\n"
        "    print(pick(a, b))\n"      # a closed channel is ready: it gives `closed`
        "    chan[none] done = chan[none](1)\n"
        "    send(done, none)\n"
        "    select:\n"
        "        recv(done) as d:\n"
        "            print(d)\n"
        "    return 0\n",
        _lines("1", "2", "'x'", "1", "none"))


@GCC_SKIP
def test_select_waits_for_the_first_arm_to_go():
    assert_program_stdout(
        "def later(chan[int] c, int v):\n"
        "    send(c, v)\n"
        "def int main():\n"
        "    chan[int] a\n"
        "    chan[int] b\n"
        "    spawn later(b, 7)\n"
        "    select:\n"
        "        recv(a) as x:\n"
        "            print(format('a {}', x))\n"
        "        recv(b) as y:\n"
        "            print(format('b {}', y))\n"
        "    spawn later(a, 8)\n"
        "    for int i = 0; i < 1; i += 1:\n"
        "        select:\n"
        "            recv(a) as x:\n"
        "                print(format('a {}', x))\n"
        "                break\n"      # leaves the loop, not just the select
        "        print('not here')\n"
        "    return 0\n",
        _lines("b 7", "a 8"))


@GCC_SKIP
def test_select_picks_among_ready_arms_at_random(monkeypatch):
    source = (
        "def int main():\n"
        "    chan[int] a = chan[int](1)\n"
        "    chan[int] b = chan[int](1)\n"
        "    int firsts = 0\n"
        "    for int i = 0; i < 1000; i += 1:\n"
        "        send(a, 1)\n"
        "        send(b, 2)\n"
        "        select:\n"
        "            recv(a) as x:\n"
        "                firsts += 1\n"
        "                _ = recv(b)\n"
        "            recv(b) as y:\n"
        "                _ = recv(a)\n"
        "    print(firsts > 100 and firsts < 900)\n"
        "    print(firsts)\n"
        "    return 0\n")
    monkeypatch.setenv('HORNET_SCHED_SEED', '12345')
    one = on_every_target(lambda target: build_and_run(source, target), agree=False)
    again = on_every_target(lambda target: build_and_run(source, target), agree=False)
    assert one.stdout.startswith("true\n") and one.stdout == again.stdout  # the same seed, the same choices
    monkeypatch.setenv('HORNET_SCHED_SEED', '54321')
    other = on_every_target(lambda target: build_and_run(source, target), agree=False)
    assert other.stdout.startswith("true\n")


@GCC_SKIP
def test_channels_are_values_shared_by_copies():
    assert_program_stdout(
        "type Pipe struct:\n"
        "    chan[int] c\n"
        "def put(chan[int] c, int v):\n"
        "    send(c, v)\n"
        "def int main():\n"
        "    Pipe p\n"                 # a zero channel is one of its own: unbuffered and open
        "    Pipe q = p\n"
        "    Pipe r\n"
        "    print(p.c == q.c)\n"
        "    print(p.c == r.c)\n"
        "    spawn put(q.c, 3)\n"
        "    print(recv(p.c))\n"
        "    chan[chan[int]] cc = chan[chan[int]](1)\n"   # channels go over channels, too
        "    send(cc, p.c)\n"
        "    match recv(cc) as got:\n"
        "        is chan[int]:\n"
        "            print(got == q.c)\n"
        "            print(got)\n"
        "        is closed:\n"
        "            print('closed')\n"
        "    return 0\n",
        _lines("true", "false", "3", "true", "chan[int]"))


@pytest.mark.parametrize("body,message", [
    (("chan[int] c = chan[int](1)", "close(c)", "send(c, 1)"), "send on a closed channel"),
    (("chan[int] c", "close(c)", "close(c)"), "close of a closed channel"),
    (("int n = -3", "chan[int] c = chan[int](n)"), "negative channel capacity: -3"),
])
@GCC_SKIP
def test_what_panics(body, message):
    assert_program_panics(_main(*body), message)


@GCC_SKIP
def test_a_sender_waiting_when_its_channel_closes_panics():
    assert_program_panics(
        "def put(chan[int] c):\n"
        "    send(c, 1)\n"
        "def int main():\n"
        "    chan[int] c\n"
        "    task t = spawn put(c)\n"
        "    chan[none] pause = chan[none](1)\n"
        "    send(pause, none)\n"
        "    for int i = 0; i < 2; i += 1:\n"
        "        select:\n"            # lets put start, and wait on c
        "            recv(pause):\n"
        "                print('paused')\n"
        "            else:\n"
        "                print('on')\n"
        "    close(c)\n"
        "    wait(t)\n"
        "    return 0\n",
        "send on a closed channel (in a task spawned at program.lang:5:14)", "paused\non\n")


@GCC_SKIP
def test_when_every_task_is_blocked_each_says_where():
    source = (
        "def stuck(chan[int] c, chan[int] d):\n"
        "    send(d, first(c))\n"
        "def int first(chan[int] c):\n"
        "    if recv(c) is int as v:\n"
        "        return v\n"
        "    return -1\n"
        "def int main():\n"
        "    chan[int] c\n"
        "    chan[int] d = chan[int](0)\n"
        "    spawn stuck(c, d)\n"
        "    select:\n"
        "        recv(d) as x:\n"
        "            print(x)\n"
        "    return 0\n")
    result = on_every_target(lambda target: build_and_run(source, target))
    assert (result.returncode, result.stderr) == (-signal.SIGABRT, _lines(
        "panic: all tasks are blocked",
        "  main, in the select at p.ht:11:5",
        "  the task spawned at p.ht:10:5, receiving at p.ht:4:8 from the channel made at p.ht:8:5"))
    alone = on_every_target(lambda target: build_and_run(
        "def int main():\n    chan[str] c = chan[str](1)\n    send(c, 'a')\n    send(c, 'b')\n    return 0\n",
        target))
    assert (alone.returncode, alone.stderr) == (-signal.SIGABRT, _lines(
        "panic: all tasks are blocked",
        "  main, sending at p.ht:4:5 on the channel made at p.ht:2:19"))


def _gc_stress(monkeypatch, every: str) -> None:
    monkeypatch.setenv('HORNET_GC_STRESS', every)
    monkeypatch.setenv('HORNET_GC_POISON', '1')


@GCC_SKIP
def test_what_channels_hold_is_kept(monkeypatch):
    # Strings wait in a buffer, in parked senders' slots, and in parked receivers' frames while each task
    # allocates: collections meanwhile must find them all.
    _gc_stress(monkeypatch, '1')
    assert_program_stdout(
        "type Msg struct:\n"
        "    int n\n"
        "    str text\n"
        "def make(chan[Msg] out, int start):\n"
        "    for int i = start; i < start + 20; i += 1:\n"
        "        send(out, Msg(i, format('message {}', i)))\n"
        "def relay(chan[Msg] in_, chan[str] out, int n):\n"
        "    for int i = 0; i < n; i += 1:\n"
        "        if recv(in_) is Msg as m:\n"
        "            send(out, format('{}/{}', m.text, m.n))\n"
        "    close(out)\n"
        "def int main():\n"
        "    chan[Msg] msgs = chan[Msg](5)\n"
        "    chan[str] out\n"
        "    spawn make(msgs, 0)\n"
        "    spawn make(msgs, 100)\n"
        "    spawn relay(msgs, out, 40)\n"
        "    int count = 0\n"
        "    int total = 0\n"
        "    for s in out:\n"
        "        count += 1\n"
        "        total += len(s)\n"
        "    print(count)\n"
        "    print(total)\n"
        "    return 0\n",
        _lines("40", str(sum(len(f"message {i}/{i}") for i in [*range(20), *range(100, 120)]))))
