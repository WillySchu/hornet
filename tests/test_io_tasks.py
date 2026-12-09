"""Tasks waiting on the world: a socket that can't be read or written yet, a deadline (`sleep`, `after`, a
connection's timeout), or a system call on a helper thread (a `blocking extern`) parks its task, and the
others go on. All tasks are blocked only when none is ready and nothing they wait on can ready one."""

import signal
import socket
import threading
import time

import pytest

from build import build_executable, executable_name
from target import host_target
from tests.targets import E2E_TARGETS, build_and_run, on_every_target
from tests.test_compiler import GCC_SKIP, _parse, analyze, assert_program_semantic_error

pytestmark = GCC_SKIP


def _lines(*lines: str) -> str:
    return "".join(line + "\n" for line in lines)


def _posix(target) -> bool:
    return target.os != 'windows'  # (Windows' sockets still block)


@pytest.mark.parametrize("declaration,message", [
    ("blocking extern int f(int a, int b, int c, int d, int e, int f, int g)",
     "Blocking extern 'f' takes 7 parameters -- a blocking extern takes at most 6"),
    ("type P struct:\n    int x\nblocking extern int f(*P p)",
     r"Blocking extern 'f''s parameter 'p' is a \*P -- a blocking extern runs while the collector may, so it takes "
     r"plain values and pointers to them \(as `\*byte`\)"),
    ("blocking extern int f([]int xs)", r"has type \[\]int -- only scalar and pointer types"),
    ("type Color enum:\n    Red\nblocking extern int f(int a, *Color c, bool b, *byte d)\ndef g():\n    return", ""),
])
def test_what_a_blocking_extern_can_t_take(declaration, message):
    if not message:  # (what it can)
        analyze(_parse(declaration + "\ndef int main():\n    return 0\n"))
        return
    assert_program_semantic_error(declaration + "\ndef int main():\n    return 0\n", message)


@pytest.mark.parametrize("target", ['x86_64-linux', 'aarch64-macos'])
def test_a_blocking_extern_is_called_through_the_runtime_in_a_program_that_spawns(target):
    from compile import generate_asm
    from target import Target
    call = 'call    ' if target.startswith('x86_64') else 'bl      '
    prefix = '_' if target.endswith('macos') else ''
    source = ("blocking extern int usleep(int us)\nextern int getpid()\ndef idle():\n    return\n"
              "def int main():\n    spawn idle()\n    return usleep(1) + getpid()\n")
    asm = generate_asm(analyze(_parse(source)), target=Target.parse(target))
    assert f'{call}{prefix}hornet_blocking_call' in asm and f'{call}{prefix}getpid' in asm
    assert f'{prefix}blocking$usleep:' in asm and '.asciz "usleep"' in asm  # (the wrapper, named as the extern)
    alone = generate_asm(analyze(_parse(source.replace("    spawn idle()\n", ""))), target=Target.parse(target))
    assert 'hornet_blocking_call' not in alone and f'{call}{prefix}usleep' in alone


def test_sleep_order_and_after_in_a_select():
    source = (
        "from 'std:time' import after, sleep, monotonic_ms\n"
        "def nap(int ms, chan[int] out):\n"
        "    sleep(ms)\n"
        "    send(out, ms)\n"
        "def late(chan[str] out, int ms):\n"
        "    sleep(ms)\n"
        "    send(out, 'late')\n"
        "def str first(int slow, int timeout):\n"
        "    chan[str] c = chan[str](1)\n"
        "    spawn late(c, slow)\n"
        "    select:\n"
        "        recv(c) as got:\n"
        "            return 'the channel'\n"
        "        recv(after(timeout)):\n"
        "            return 'the timeout'\n"
        "def int main():\n"
        "    chan[int] out = chan[int](3)\n"
        "    group gs\n"
        "    for ms in []int[60, 20, 40]:\n"
        "        spawn nap(ms, out) in gs\n"
        "    wait(gs)\n"
        "    for int i = 0; i < 3; i += 1:\n"
        "        print(recv(out))\n"
        "    print(first(300, 30))\n"
        "    print(first(10, 300))\n"
        "    int start = monotonic_ms()\n"
        "    sleep(50)\n"                                   # (main alone: it waits, as the thread would)
        "    print(monotonic_ms() - start >= 50)\n"
        "    chan[none] done = after(20)\n"
        "    print(recv(done))\n"
        "    print(recv(done))\n"                           # (closed after it fired)
        "    return 0\n")
    result = on_every_target(lambda target: build_and_run(source, target))
    assert (result.returncode, result.stdout) == (0, _lines("20", "40", "60", "the timeout", "the channel", "true",
                                                            "none", "closed"))


def test_a_task_that_waits_on_a_call_lets_the_others_run():
    def source(target):
        call = "Sleep(int ms)" if target.os == 'windows' else "usleep(int us)"
        amount = "300" if target.os == 'windows' else "300000"
        return (
            f"blocking extern int {call}\n"
            "from 'std:time' import sleep\n"
            "def int slow():\n"
            f"    return {call.split('(')[0]}({amount}) * 0\n"
            "def counted(chan[str] out):\n"
            "    for int i = 0; i < 5; i += 1:\n"
            "        sleep(10)\n"
            "    send(out, 'counted')\n"
            "def int main():\n"
            "    chan[str] out = chan[str](2)\n"
            "    task[int] t = spawn slow()\n"
            "    spawn counted(out)\n"
            "    print(recv(out))\n"           # (long before the call returns)
            "    print(wait(t))\n"
            "    print(slow())\n"              # (without tasks waiting on it: at once, on the thread)
            "    return 0\n")
    result = on_every_target(lambda target: build_and_run(source(target), target))
    assert (result.returncode, result.stdout) == (0, "'counted'\n0\n0\n")


def test_a_task_cancelled_during_a_call_waits_for_it():
    source = (
        "blocking extern int usleep(int us)\n"
        "from 'std:time' import sleep, monotonic_ms\n"
        "def int slow():\n"
        "    defer print('slow returns')\n"
        "    _ = usleep(200000)\n"
        "    print('not here')\n"
        "    return 1\n"
        "def int main():\n"
        "    int start = monotonic_ms()\n"
        "    task[int] t = spawn slow()\n"
        "    sleep(20)\n"
        "    cancel(t)\n"
        "    print(wait(t))\n"
        "    print(monotonic_ms() - start >= 200)\n"   # (a call that has begun can't be stopped)
        "    return 0\n")
    result = on_every_target(lambda target: build_and_run(source, target), only=_posix)
    assert (result.returncode, result.stdout) == (0, "slow returns\n0\ntrue\n")


NET = (
    "from 'std:errors' import Error\n"
    "from 'std:net' import connect, listen, Conn, ConnResult, Listener, ListenerResult\n"
    "from 'std:time' import sleep\n"
    "def Conn must(ConnResult c):\n"
    "    if c is Conn:\n"
    "        return c\n"
    "    panic('no connection')\n"
)


def test_a_read_deadline_passes_while_others_run():
    source = NET + (
        "def reader(Conn c, chan[str] out):\n"
        "    if c.read() is Error as e:\n"
        "        send(out, e.message)\n"
        "def ticker(chan[str] out):\n"
        "    for int i = 0; i < 3; i += 1:\n"
        "        sleep(10)\n"
        "    send(out, 'ticked')\n"
        "def int main():\n"
        "    ListenerResult l = listen('127.0.0.1', 0)\n"
        "    if l is Error:\n"
        "        return 1\n"
        "    group gs\n"
        "    Conn quiet = must(connect('127.0.0.1', l.port(), 200))\n"   # (nothing is ever sent on it)
        "    Conn other = must(l.accept(0))\n"
        "    chan[str] out = chan[str](2)\n"
        "    spawn reader(quiet, out) in gs\n"
        "    spawn ticker(out) in gs\n"
        "    print(recv(out))\n"
        "    print(recv(out))\n"
        "    other.close()\n"
        "    return 0\n")
    result = on_every_target(lambda target: build_and_run(source, target), only=_posix)
    assert (result.returncode, result.stdout) == (0, "'ticked'\n'read failed: timed out'\n")


def test_two_tasks_reading_one_connection_panic_and_many_may_accept():
    source = NET + (
        "def reader(Conn c):\n"
        "    _ = c.read()\n"
        "def acceptor(Listener l, chan[int] out):\n"
        "    Conn c = must(l.accept(0))\n"
        "    if c.read() is str as got:\n"
        "        send(out, len(got))\n"
        "def int main():\n"
        "    ListenerResult l = listen('127.0.0.1', 0)\n"
        "    if l is Error:\n"
        "        return 1\n"
        "    chan[int] out = chan[int](2)\n"
        "    group acceptors\n"
        "    spawn acceptor(l, out) in acceptors\n"
        "    spawn acceptor(l, out) in acceptors\n"
        "    sleep(20)\n"
        "    Conn a = must(connect('127.0.0.1', l.port(), 0))\n"
        "    Conn b = must(connect('127.0.0.1', l.port(), 0))\n"
        "    _ = a.write('x')\n"
        "    _ = b.write('x')\n"
        "    print(recv(out))\n"
        "    print(recv(out))\n"
        "    spawn reader(a)\n"
        "    spawn reader(a)\n"
        "    return 0\n")
    result = on_every_target(lambda target: build_and_run(source, target), only=_posix)
    assert (result.returncode, result.stdout) == (-signal.SIGABRT, "1\n1\n")
    assert result.stderr.startswith("panic: two tasks reading the same connection (in a task spawned at p.ht:")


def test_one_task_s_error_text_survives_another_s_failure():
    source = (
        "from 'std:c' import from_cstring, to_cstring\n"
        "from 'std:os' import hornet_open_read, hornet_open_write, hornet_error_message\n"
        "from 'std:time' import sleep\n"
        "def opener(chan[str] out):\n"
        "    if hornet_open_read(to_cstring('/no/such/file')) < 0:\n"
        "        sleep(30)\n"                              # (meanwhile, main's call fails otherwise)
        "        send(out, from_cstring(hornet_error_message()))\n"
        "def int main():\n"
        "    chan[str] out = chan[str](1)\n"
        "    spawn opener(out)\n"
        "    sleep(10)\n"
        "    if hornet_open_write(to_cstring('/dev/null/x')) < 0:\n"  # (the same error on Linux and macOS)
        "        print(from_cstring(hornet_error_message()))\n"
        "    print(recv(out))\n"
        "    return 0\n")
    result = on_every_target(lambda target: build_and_run(source, target), only=_posix)
    assert (result.returncode, result.stdout) == (0, "Not a directory\n'No such file or directory'\n")


def test_all_tasks_are_blocked_once_nothing_can_ready_one():
    source = (
        "from 'std:time' import sleep\n"
        "def napper():\n"
        "    sleep(30)\n"
        "    print('napped')\n"
        "def int main():\n"
        "    chan[int] nobody\n"
        "    spawn napper()\n"
        "    print(recv(nobody))\n"
        "    return 0\n")
    result = on_every_target(lambda target: build_and_run(source, target))
    assert (result.returncode, result.stdout) == (-signal.SIGABRT, "napped\n")
    assert result.stderr.startswith("panic: all tasks are blocked\n  main, receiving at p.ht:8:11 from the channel")


def test_an_interrupted_call_goes_on(monkeypatch, tmp_path):
    # Signals every 300 microseconds, interrupting sleeps, socket waits, file reads, a program run, and
    # reading standard input.
    monkeypatch.setenv('HORNET_SIGNAL_STORM', '300')
    (tmp_path / 'f.txt').write_text('in a file\n' * 1000)
    source = NET + (
        "from 'std:os' import read_file, read_stdin\n"
        "from 'std:process' import run, Finished\n"
        "def echo(Listener l):\n"
        "    Conn c = must(l.accept(0))\n"
        "    if c.read() is str as got:\n"
        "        _ = c.write(got)\n"
        "def int main():\n"
        "    ListenerResult l = listen('127.0.0.1', 0)\n"
        "    if l is Error:\n"
        "        return 1\n"
        "    group gs\n"
        "    spawn echo(l) in gs\n"
        "    sleep(30)\n"
        "    Conn c = must(connect('localhost', l.port(), 0))\n"
        "    _ = c.write('ping')\n"
        "    print(c.read())\n"
        f"    if read_file('{tmp_path / 'f.txt'}') is str as text:\n"
        "        print(len(text))\n"
        "    if run([]str['true']) is Finished as f:\n"
        "        print(f.code)\n"
        "    if read_stdin() is str as input:\n"
        "        print(len(input))\n"
        "    return 0\n")
    result = on_every_target(lambda target: build_and_run(source, target, stdin='x' * 100000), only=_posix)
    assert (result.returncode, result.stdout, result.stderr) == (0, "'ping'\n10000\n0\n100000\n", "")


SLEEPY_SERVER = """\
from 'std:errors' import Error
from 'std:http' import listen, respond, Incoming, IncomingResult, Request, RequestResult, Response, ServerResult
from 'std:time' import sleep

def handle(Incoming incoming):
    RequestResult r = incoming.read()
    if r is Error:
        return
    sleep(50)
    _ = respond(r, Response(200, '', [], 'ok\\n'))

def int main():
    ServerResult s = listen('127.0.0.1', 0)
    if s is Error:
        return 1
    print(s.port())
    group handlers
    while true:
        IncomingResult incoming = s.accept()
        if incoming is Error:
            return 1
        spawn handle(incoming) in handlers
"""


def test_two_hundred_clients_at_once(tmp_path):
    from tests.test_http_server import Running, _request
    exe = tmp_path / executable_name("p", host_target())
    (tmp_path / "p.ht").write_text(SLEEPY_SERVER)
    build_executable(str(tmp_path / "p.ht"), str(exe), target=host_target())
    running = Running(host_target(), [exe])
    try:
        answers, start = [], time.monotonic()

        def client():
            answers.append(_request(running.port, b"GET / HTTP/1.1\r\nHost: x\r\n\r\n"))
        threads = [threading.Thread(target=client) for _ in range(200)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        took = time.monotonic() - start
        assert len(answers) == 200 and all(a.endswith(b"\r\n\r\nok\n") for a in answers)
        assert took < 3, f"{took:.1f} s for what would take 10 s a request at a time"
    finally:
        running.kill()


@pytest.mark.parametrize("target", [t for t in E2E_TARGETS if _posix(t)], ids=str)
def test_a_slow_client_keeps_no_other_waiting(target, tmp_path):
    from tests.test_http_server import Running, _request
    (tmp_path / "p.ht").write_text(SLEEPY_SERVER)
    exe = tmp_path / executable_name("p", target)
    build_executable(str(tmp_path / "p.ht"), str(exe), target=target)
    running = Running(target, [exe])
    try:
        slow = socket.create_connection(("127.0.0.1", running.port), timeout=10)
        slow.sendall(b"GET / HTTP/1.1\r\n")  # (and no more, yet)
        start = time.monotonic()
        assert _request(running.port, b"GET / HTTP/1.1\r\nHost: x\r\n\r\n").endswith(b"ok\n")
        assert time.monotonic() - start < 2
        slow.close()
    finally:
        running.kill()
