"""Cancellation and preemption: `cancel(t)`, `cancel(g)`. A cancelled task returns at its next check (after
a call that can park, or at a loop's safepoint), running its `defer`s with the checks off; a parked one is
readied for it; one not yet started never runs. Leaving its block cancels a cancelled task's own tasks
first, so cancelling runs down the tree. `wait` on a cancelled task gives its result type's zero value.
A task that runs on and on is preempted at its safepoints, so the others get their turns."""

import signal

import pytest

from compile import generate_asm
from target import Target
from tests.targets import build_and_run, on_every_target
from tests.test_compiler import (
    GCC_SKIP, _parse, analyze, assert_program_semantic_error, assert_program_stdout)


def _lines(*lines: str) -> str:
    return "".join(line + "\n" for line in lines)


NOTE = "def note(str s):\n    print(s)\n"

# Main waits a moment, eight times: each time, every task ready runs until it parks.
SETTLE = (
    "def nap(chan[none] done):\n"
    "    send(done, none)\n"
    "def settle():\n"
    "    for int i = 0; i < 8; i += 1:\n"
    "        chan[none] done\n"
    "        spawn nap(done)\n"
    "        _ = recv(done)\n"
)

# A task that receives until its channel is closed (never, here), saying when it returns.
FOREVER = (
    NOTE + SETTLE +
    "def int forever(chan[int] c, str name):\n"
    "    defer note(format('{} returns', name))\n"
    "    int got = 0\n"
    "    for v in c:\n"
    "        got += v\n"
    "    return got\n"
)


@pytest.mark.parametrize("statement,message", [
    ("cancel(1)", "'cancel' takes a task or a group, got int"),
    ("cancel()", r"'cancel' takes one task or group, got 0 argument\(s\)"),
    ("chan[int] c\n    cancel(c)", r"'cancel' takes a task or a group, got chan\[int\]"),
    ("task t = spawn g()\n    int n = cancel(t)", r"Cannot initialize 'n' \(declared int\)"),
])
def test_what_is_refused(statement, message):
    assert_program_semantic_error(f"def g():\n    return\ndef int main():\n    {statement}\n    return 0\n", message)


def test_cancel_is_a_builtin():
    assert_program_semantic_error("def cancel():\n    return\ndef int main():\n    return 0\n",
                                  "'cancel' is a builtin and can't be redefined")


@GCC_SKIP
@pytest.mark.fixed_order
def test_a_parked_task_returns_at_once_running_its_defers():
    assert_program_stdout(
        FOREVER +
        "def int main():\n"
        "    chan[int] c = chan[int](1)\n"
        "    task[int] t = spawn forever(c, 'receiver')\n"
        "    send(c, 5)\n"
        "    send(c, 6)\n"            # (the first has been received: the receiver is parked again)
        "    cancel(t)\n"
        "    print(wait(t))\n"        # its result's zero value, not what it had got
        "    cancel(t)\n"             # (done: nothing happens)
        "    return 0\n",
        _lines("receiver returns", "0"))


@GCC_SKIP
@pytest.mark.fixed_order
def test_leaving_a_block_only_waits_unless_cancelled():
    assert_program_stdout(
        NOTE +
        "def int slow(chan[int] c):\n"
        "    defer note('slow returns')\n"
        "    return recv_or(c, 7)\n"
        "def int recv_or(chan[int] c, int otherwise):\n"
        "    if recv(c) is int as v:\n"
        "        return v\n"
        "    return otherwise\n"
        "def int early(chan[int] c, bool stop):\n"
        "    task[int] t = spawn slow(c)\n"
        "    if stop:\n"
        "        cancel(t)\n"
        "        return 1\n"          # waits for t, which returns at once
        "    close(c)\n"
        "    return 2\n"              # waits for t, which gets `closed`
        "def int main():\n"
        "    chan[int] c\n"
        "    print(early(c, true))\n"
        "    print(early(c, false))\n"
        "    return 0\n",
        _lines("1", "slow returns", "2"))  # (the first never ran: cancelled before it started)


@GCC_SKIP
@pytest.mark.fixed_order
def test_cancelling_reaches_a_task_s_own_tasks_and_theirs():
    assert_program_stdout(
        FOREVER +
        "def int middle(chan[int] c, int depth):\n"
        "    defer note(format('middle {} returns', depth))\n"
        "    if depth == 0:\n"
        "        task[int] leaf = spawn forever(c, 'leaf')\n"
        "        return wait(leaf)\n"
        "    group[int] gs\n"
        "    spawn middle(c, depth - 1) in gs\n"
        "    spawn forever(c, format('beside {}', depth)) in gs\n"
        "    return len(wait(gs))\n"
        "def int main():\n"
        "    chan[int] c\n"
        "    task[int] top = spawn middle(c, 2)\n"
        "    settle()\n"                      # (every task starts, and parks)
        "    print('cancelling')\n"
        "    cancel(top)\n"
        "    print(wait(top))\n"
        "    return 0\n",
        _lines("cancelling", "beside 2 returns", "beside 1 returns", "leaf returns", "middle 0 returns",
               "middle 1 returns", "middle 2 returns", "0"))


@GCC_SKIP
def test_a_task_that_never_parks_is_cancelled_at_its_next_safepoint():
    # It runs on after its send (a send doesn't switch), until its turn is up: then main cancels it.
    assert_program_stdout(
        NOTE +
        "def int spin(chan[none] started):\n"
        "    defer note('spin returns')\n"
        "    send(started, none)\n"
        "    int n = 0\n"
        "    while true:\n"
        "        n = (n + 1) % 1000\n"
        "    return n\n"
        "def int main():\n"
        "    chan[none] started\n"
        "    task[int] t = spawn spin(started)\n"
        "    _ = recv(started)\n"
        "    cancel(t)\n"
        "    print(wait(t))\n"
        "    return 0\n",
        _lines("spin returns", "0"))


@GCC_SKIP
@pytest.mark.fixed_order
def test_defers_run_on_the_way_out_and_may_park():
    assert_program_stdout(
        FOREVER +
        "def tell(chan[str] out, str s):\n"
        "    send(out, s)\n"
        "def int worker(chan[int] c, chan[str] out):\n"
        "    defer tell(out, 'first deferred')\n"          # sends on a buffered channel
        "    task[int] child = spawn forever(c, 'child')\n"
        "    defer note(format('child gave {}', wait(child)))\n"  # (its operand is evaluated here: waits)
        "    return 1\n"
        "def int waits_in_defer(chan[int] c, chan[str] out):\n"
        "    task[int] child = spawn forever(c, 'deferred child')\n"
        "    defer join_noisily(child)\n"
        "    int n = 0\n"
        "    for v in c:\n"
        "        n += v\n"
        "    return n\n"
        "def join_noisily(task[int] t):\n"
        "    cancel(t)\n"
        "    print(format('joined: {}', wait(t)))\n"
        "def int main():\n"
        "    chan[int] c\n"
        "    chan[str] out = chan[str](4)\n"
        "    task[int] w = spawn worker(c, out)\n"
        "    task[int] v = spawn waits_in_defer(c, out)\n"
        "    settle()\n"
        "    cancel(w)\n"
        "    cancel(v)\n"
        "    print(wait(w))\n"
        "    print(wait(v))\n"
        "    close(out)\n"
        "    for s in out:\n"
        "        print(s)\n"
        "    return 0\n",
        # The worker returns from its wait in its defer's operand (that defer not yet made), cancelling and
        # joining its child; the other's defer cancels and waits for its child, as its block's end then
        # would (done by then).
        _lines("child returns", "deferred child returns", "joined: 0", "0", "0", "first deferred"))


@GCC_SKIP
@pytest.mark.fixed_order
def test_a_group_cancelled_mid_flight_and_after():
    assert_program_stdout(
        FOREVER +
        "def int quick(int n):\n"
        "    return n * 10\n"
        "def int main():\n"
        "    chan[int] c\n"
        "    group[int] gs\n"
        "    spawn quick(1) in gs\n"
        "    spawn forever(c, 'second') in gs\n"
        "    spawn quick(3) in gs\n"
        "    send(c, 4)\n"                        # (quick(1) is done, the second has the 4)
        "    cancel(gs)\n"
        "    spawn forever(c, 'never runs') in gs\n"  # starts cancelled: it never runs
        "    print(wait(gs))\n"
        "    return 0\n",
        _lines("second returns", "[]int[10, 0, 30, 0]"))


@GCC_SKIP
@pytest.mark.fixed_order
def test_a_cancelled_task_s_result_is_its_zero_value():
    assert_program_stdout(
        SETTLE +
        "type Pair struct:\n"
        "    int a\n"
        "    str b\n"
        "def int stuck(chan[int] c):\n"
        "    if recv(c) is int as v:\n"
        "        return v\n"
        "    return -1\n"
        "def Pair pair(chan[int] c):\n"
        "    return Pair(stuck(c), 'set')\n"
        "def str text(chan[int] c):\n"
        "    return format('{}', stuck(c))\n"
        "def chan[int] channel(chan[int] c):\n"
        "    _ = stuck(c)\n"
        "    return chan[int](3)\n"
        "def dict[str]int table(chan[int] c):\n"
        "    return dict[str]int{'a': stuck(c)}\n"
        "type Either is Pair | str\n"
        "def Either either(chan[int] c):\n"         # (no `none`: its first variant's zero value)
        "    return 'got ' + text(c)\n"
        "def int main():\n"
        "    chan[int] c\n"
        "    task[Pair] p = spawn pair(c)\n"
        "    task[str] s = spawn text(c)\n"
        "    task[chan[int]] k = spawn channel(c)\n"
        "    task[dict[str]int] d = spawn table(c)\n"
        "    task[Either] e = spawn either(c)\n"
        "    task[dict[str]int] unstarted = spawn table(c)\n"
        "    cancel(unstarted)\n"                      # (before it ever runs)
        "    settle()\n"
        "    cancel(p)\n"
        "    cancel(s)\n"
        "    cancel(k)\n"
        "    cancel(d)\n"
        "    cancel(e)\n"
        "    print(wait(p))\n"
        "    print(wait(e))\n"
        "    print(len(wait(s)))\n"
        "    chan[int] got = wait(k)\n"
        "    close(got)\n"                             # a channel of its own, not none
        "    print(got)\n"
        "    dict[str]int got_table = wait(d)\n"
        "    got_table['b'] = 2\n"
        "    print(got_table)\n"
        "    dict[str]int other = wait(unstarted)\n"
        "    other['c'] = 3\n"
        "    print(other)\n"
        "    return 0\n",
        _lines("Pair(a: 0, b: '')", "Pair(a: 0, b: '')", "0", "chan[int]", "dict[str]int{'b': 2}",
               "dict[str]int{'c': 3}"))


@GCC_SKIP
def test_a_task_that_never_parks_lets_the_others_run():
    # The poller never parks (a select with `else` doesn't): preempted at its loop's safepoint, it lets
    # the sender run.
    assert_program_stdout(
        "def later(chan[int] c):\n"
        "    send(c, 42)\n"
        "def int main():\n"
        "    chan[int] c = chan[int](1)\n"
        "    task t = spawn later(c)\n"
        "    int tries = 0\n"
        "    while true:\n"
        "        select:\n"
        "            recv(c) as v:\n"
        "                print(v)\n"
        "                break\n"
        "            else:\n"
        "                tries += 1\n"
        "    return 0\n",
        "42\n")


@GCC_SKIP
def test_a_seed_gives_the_same_order_each_run(monkeypatch):
    source = (
        "def work(chan[str] out, str name):\n"
        "    for int i = 0; i < 300; i += 1:\n"
        "        send(out, format('{}{}', name, i % 3))\n"
        "def int main():\n"
        "    chan[str] out = chan[str](1000)\n"
        "    group gs\n"
        "    for name in []str['a', 'b', 'c']:\n"
        "        spawn work(out, name) in gs\n"
        "    wait(gs)\n"
        "    close(out)\n"
        "    str all = ''\n"
        "    for s in out:\n"
        "        all = all + s\n"
        "    print(len(all))\n"
        "    print(all)\n"
        "    return 0\n")
    monkeypatch.setenv('HORNET_SCHED_STRESS', '1')
    runs = {}
    for seed in ('7', '7', '8'):
        monkeypatch.setenv('HORNET_SCHED_SEED', seed)
        result = on_every_target(lambda target: build_and_run(source, target))
        assert result.stdout.startswith("1800\n")
        runs.setdefault(seed, set()).add(result.stdout)
    assert len(runs['7']) == 1 and runs['7'] != runs['8']  # (orders at random, but each seed's its own)


def test_a_program_that_never_spawns_has_no_checks():
    source = ("def int sum([]int xs):\n    int total = 0\n    for x in xs:\n        total += x\n    return total\n"
              "def int fib(int n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n"
              "def int main():\n    defer print('done')\n    return sum([]int[1, 2]) + fib(5)\n")
    spawning = source.replace("def int main():\n", "def idle():\n    return\ndef int main():\n    spawn idle()\n")
    for target in ('x86_64-linux', 'aarch64-linux', 'x86_64-windows'):
        plain = generate_asm(analyze(_parse(source)), target=Target.parse(target))
        assert not any(word in plain for word in ('hornet_cancelled', 'hornet_preempt', 'hornet__shield')), target
        spawned = generate_asm(analyze(_parse(spawning)), target=Target.parse(target))
        assert all(word in spawned for word in ('hornet_cancelled', 'hornet_preempt', 'hornet__shield')), target


@GCC_SKIP
def test_a_panic_in_a_way_out_still_says_which_task():
    result = on_every_target(lambda target: build_and_run(
        SETTLE +
        "def boom():\n"
        "    []int xs = []int[]\n"
        "    print(xs[1])\n"
        "def int stuck(chan[int] c):\n"
        "    defer boom()\n"
        "    if recv(c) is int as v:\n"
        "        return v\n"
        "    return 0\n"
        "def int main():\n"
        "    chan[int] c\n"
        "    task[int] t = spawn stuck(c)\n"
        "    settle()\n"
        "    cancel(t)\n"
        "    return wait(t)\n", target))
    assert result.returncode == -signal.SIGABRT
    assert result.stderr.endswith("index out of bounds: index 1, length 0 (in a task spawned at p.ht:18:19)\n")
