"""The send rule: no two tasks share an object they can change. What crosses into a task (a spawn's
arguments, a sent value) is copied: plain values bit for bit, and each slice (its window), dict, and pointer's
target in a value copied too (deep), once each, so what is shared within the value stays shared, what overlaps
overlaps as it did, and a cycle stays a cycle. A str's bytes and a channel are carried over. A task or group,
and a pointer to a plain value, can't cross."""

import pytest

import escape_analysis as ea
from tests.test_compiler import GCC_SKIP, _parse, analyze, assert_program_semantic_error, assert_program_stdout


def _lines(*lines: str) -> str:
    return "".join(line + "\n" for line in lines)


DECLS = (
    "type Item struct:\n"
    "    str name\n"
    "    []int counts\n"
    "type Node struct:\n"
    "    int v\n"
    "    *Node next\n"
    "type Bag is []int | none\n"
    "type Counter struct:\n"
    "    *int count\n"
    "type Crew struct:\n"
    "    []Counter members\n"
    "type Raw struct:\n"
    "    *byte data\n"
)


@pytest.mark.parametrize("statement,message", [
    ("chan[Counter] c\n    send(c, Counter(none))",
     r"Can't send a Counter on a channel: its field 'count' is a pointer to a plain value, which isn't copied to "
     r"another task -- send the value itself"),
    ("chan[Crew] c\n    send(c, Crew([]Counter[]))",
     r"Can't send a Crew on a channel: its part 'members\[\].count' is"),
    ("chan[Raw] c\n    send(c, Raw(none))", r"its field 'data' is a pointer to a plain value"),
    ("chan[*int] c\n    send(c, none)", r"Can't send a \*int on a channel: it is a pointer to a plain value"),
    ("spawn counts(Counter(none))", r"Can't send a Counter to a task: its field 'count' is a pointer"),
    ("task t = spawn idle()\n    spawn handed(t)", r"Can't send a task to a task: it is a task, which never leaves its "
                                                  r"block"),
    ("chan[[]Counter] c\n    select:\n        send(c, []Counter[]):\n            print(1)",
     r"Can't send a \[\]Counter on a channel: its part '\[\].count' is"),
])
def test_what_can_t_cross(statement, message):
    assert_program_semantic_error(
        DECLS + "def idle():\n    return\ndef counts(Counter c):\n    return\ndef handed(task t):\n    return\n"
        f"def int main():\n    {statement}\n    return 0\n", message)


@GCC_SKIP
def test_a_task_s_arguments_are_its_own():
    assert_program_stdout(
        DECLS +
        "def []Item change([]Item items, dict[str]Bag bags, *Node at):\n"
        "    items[0].counts[0] = 100\n"
        "    items[1].name = 'changed'\n"
        "    if bags['b'] is []int as b:\n"
        "        b[0] = 200\n"
        "    at.v = 300\n"
        "    return items\n"
        "def int main():\n"
        "    []Item items = []Item[Item('a', []int[1, 2]), Item('b', []int[3])]\n"
        "    dict[str]Bag bags = dict[str]Bag{'b': []int[4, 5], 'n': none}\n"
        "    Node node = Node(6, none)\n"
        "    task[[]Item] t = spawn change(items, bags, &node)\n"
        "    items[1].counts[0] = 30\n"           # (after the spawn: not the task's)
        "    []Item theirs = wait(t)\n"
        "    print(items)\n"
        "    print(bags)\n"
        "    print(node.v)\n"
        "    print(theirs)\n"
        "    return 0\n",
        _lines("[]Item[Item(name: 'a', counts: []int[1, 2]), Item(name: 'b', counts: []int[30])]",
               "dict[str]Bag{'n': none, 'b': []int[4, 5]}",
               "6",
               "[]Item[Item(name: 'a', counts: []int[100, 2]), Item(name: 'changed', counts: []int[3])]"))


@GCC_SKIP
def test_a_sent_value_is_the_receiver_s_own():
    # Buffered, then straight to a receiver waiting, then from a sender waiting: each a copy as it was sent.
    assert_program_stdout(
        DECLS +
        "def take(chan[[]Item] c, chan[str] out):\n"
        "    for items in c:\n"
        "        items[0].counts[0] += 1000\n"
        "        send(out, format('{}', items))\n"
        "def int main():\n"
        "    []Item items = []Item[Item('a', []int[1])]\n"
        "    chan[[]Item] c = chan[[]Item](1)\n"
        "    chan[str] out = chan[str](8)\n"
        "    send(c, items)\n"                      # into the buffer
        "    items[0].counts[0] = 2\n"
        "    task t = spawn take(c, out)\n"
        "    send(c, items)\n"                      # waits: the task takes it when it runs
        "    items[0].counts[0] = 3\n"
        "    send(c, items)\n"
        "    close(c)\n"
        "    wait(t)\n"
        "    close(out)\n"
        "    for s in out:\n"
        "        print(s)\n"
        "    print(items)\n"
        "    return 0\n",
        _lines("[]Item[Item(name: 'a', counts: []int[1001])]", "[]Item[Item(name: 'a', counts: []int[1002])]",
               "[]Item[Item(name: 'a', counts: []int[1003])]", "[]Item[Item(name: 'a', counts: []int[3])]"))


@GCC_SKIP
def test_what_was_shared_within_a_value_stays_shared():
    assert_program_stdout(
        DECLS +
        "type Pair struct:\n"
        "    []int one\n"
        "    []int other\n"
        "    []int part\n"
        "def str check(Pair p, *Node ring, dict[str]int d):\n"
        "    p.one[0] = 9\n"                         # the same slice twice: one copy, twice
        "    p.part[0] = 8\n"                        # an overlapping window: part of that copy
        "    int seen = 0\n"
        "    *Node at = ring\n"
        "    for int i = 0; i < 6; i += 1:\n"
        "        seen = seen * 10 + at.v\n"
        "        at = at.next\n"
        "    return format('{} {} {} {}', p, seen, at == ring, keys(d))\n"
        "def []str keys(dict[str]int d):\n"
        "    []str found\n"
        "    for k, v in d:\n"
        "        found = append(found, k)\n"
        "    return found\n"
        "def int main():\n"
        "    []int xs = []int[1, 2, 3]\n"
        "    Node a = Node(1, none)\n"
        "    Node b = Node(2, &a)\n"
        "    Node c = Node(3, &b)\n"
        "    a.next = &c\n"                          # a ring of three
        "    dict[str]int d = dict[str]int{'z': 1, 'a': 2, 'm': 3}\n"
        "    d['q'] = 4\n"
        "    del(d, 'a')\n"
        "    task[str] t = spawn check(Pair(xs, xs, xs[1:]), &a, d)\n"
        "    print(wait(t))\n"
        "    print(xs)\n"
        "    print(keys(d))\n"                     # (in the same order as the copy's)
        "    return 0\n",
        _lines("Pair(one: []int[9, 8, 3], other: []int[9, 8, 3], part: []int[8, 3]) 132132 true []str['m', 'z', 'q']",
               "[]int[1, 2, 3]", "[]str['m', 'z', 'q']"))


OVERLAPS = (
    "type Inner struct:\n"
    "    int n\n"
    "type Outer struct:\n"
    "    Inner inner\n"
    "    int m\n"
    "type View struct:\n"
    "    []Inner all\n"
    "    *Inner second\n"          # into `all`
    "    []Inner tail\n"           # `all[1:]`
    "    *Outer outer\n"
    "    *Inner inside\n"          # `&outer.inner`
    "    Inner own\n"
    "    *Inner at_own\n"          # into the value itself, where it was: a copy of that, not this `own`
    "def str change(View v):\n"
    "    v.second.n = 20\n"
    "    v.tail[1].n = 30\n"
    "    v.inside.n = 40\n"
    "    v.at_own.n = 50\n"
    "    return format('{} {} {} {}', v.all, v.outer.inner.n, v.own.n, v.at_own.n)\n"
    "def View made():\n"
    "    []Inner all = []Inner[Inner(1), Inner(2), Inner(3)]\n"
    "    *Outer outer = &Outer(Inner(4), 5)\n"
    "    View v = View(all, &all[1], all[1:], outer, &outer.inner, Inner(6), none)\n"
    "    v.at_own = &v.own\n"
    "    return v\n"
)
EXPECTED_OVERLAPS = "[]Inner[Inner(n: 1), Inner(n: 20), Inner(n: 30)] 40 6 50"


@GCC_SKIP
@pytest.mark.parametrize("stress", [False, True])
def test_what_overlaps_overlaps_in_the_copy(stress, monkeypatch):
    # Called, then spawned, then sent: each the same, but for what the call changes of the caller's.
    if stress:
        monkeypatch.setenv('HORNET_GC_STRESS', '1')
        monkeypatch.setenv('HORNET_GC_POISON', '1')
    assert_program_stdout(
        OVERLAPS +
        "def take(chan[View] c, chan[str] out):\n"
        "    for v in c:\n"
        "        send(out, change(v))\n"
        "def int main():\n"
        "    View v = made()\n"
        "    print(change(v))\n"
        "    print(v.all)\n"
        "    View w = made()\n"
        "    task[str] t = spawn change(w)\n"
        "    print(wait(t))\n"
        "    print(w.all)\n"
        "    chan[View] c = chan[View](1)\n"
        "    chan[str] out = chan[str](1)\n"
        "    spawn take(c, out)\n"
        "    send(c, w)\n"
        "    if recv(out) is str as got:\n"
        "        print(got)\n"
        "    close(c)\n"
        "    return 0\n",
        _lines(EXPECTED_OVERLAPS, "[]Inner[Inner(n: 1), Inner(n: 20), Inner(n: 30)]",
               EXPECTED_OVERLAPS, "[]Inner[Inner(n: 1), Inner(n: 2), Inner(n: 3)]", EXPECTED_OVERLAPS))


@GCC_SKIP
def test_a_large_copy_while_collecting_at_every_allocation(monkeypatch):
    monkeypatch.setenv('HORNET_GC_STRESS', '1')
    monkeypatch.setenv('HORNET_GC_POISON', '1')
    assert_program_stdout(
        DECLS +
        "def int total([]Item items, *Node list, dict[int][]str names):\n"
        "    int sum = 0\n"
        "    for item in items:\n"
        "        for n in item.counts:\n"
        "            sum += n\n"
        "        sum += len(item.name)\n"
        "    *Node at = list\n"
        "    while at != none:\n"
        "        sum += at.v\n"
        "        at = at.next\n"
        "    for k, v in names:\n"
        "        sum += len(v)\n"
        "    return sum\n"
        "def int main():\n"
        "    []Item items\n"
        "    for int i = 0; i < 200; i += 1:\n"
        "        items = append(items, Item(format('item {}', i), []int[i, 1]))\n"
        "    *Node list = none\n"
        "    for int i = 0; i < 300; i += 1:\n"
        "        list = &Node(i, list)\n"
        "    dict[int][]str names = dict[int][]str{}\n"
        "    for int i = 0; i < 50; i += 1:\n"
        "        names[i] = []str['x', format('{}', i)]\n"
        "    task[int] t = spawn total(items, list, names)\n"
        "    print(wait(t))\n"
        "    return 0\n",
        f"{sum(i + 1 + len(f'item {i}') for i in range(200)) + sum(range(300)) + 100}\n")


def test_a_value_only_sent_stays_in_the_frame():
    # A copy is what crosses, so a sent slice's array needn't be on the heap.
    program = parse_program(
        "def f(chan[[]int] c):\n    [4]int a = [1, 2, 3, 4]\n    send(c, a[0:2])\n    spawn g(a[1:3])\n"
        "def g([]int xs):\n    return\n")
    assert ea.analyze_array_escapes(program.functions[0], program.structs) == set()


def parse_program(source: str):
    return analyze(_parse(source + "def int main():\n    return 0\n"))
