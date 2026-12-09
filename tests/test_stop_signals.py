"""Stop signals as a channel: `std:os`'s stop_signals(). Once called, SIGINT and SIGTERM arrive on it (as 2 and
15) instead of ending the program, and one that comes while 4 wait unread still ends it. On Windows, Ctrl-C
and its kin do the same (Wine doesn't deliver them, so that is untested here); there, a socket call a
cancelled task is in runs to its end (Wine can't cancel one), and sockets wait on helper threads."""

import signal
import subprocess
import threading
import time

import pytest

from build import build_executable, executable_name
from tests.targets import E2E_TARGETS, build_and_run, on_every_target, program_prefix
from tests.test_compiler import GCC_SKIP

pytestmark = GCC_SKIP

POSIX = [t for t in E2E_TARGETS if t.os != 'windows']
WINDOWS = [t for t in E2E_TARGETS if t.os == 'windows']


def _built(tmp_path, source: str, target):
    (tmp_path / "p.ht").write_text(source)
    exe = tmp_path / executable_name("p", target)
    build_executable(str(tmp_path / "p.ht"), str(exe), target=target)
    return exe


def _started(target, exe, *args) -> subprocess.Popen:
    process = subprocess.Popen(program_prefix(target) + [str(exe), *map(str, args)], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    assert process.stdout.readline() == "ready\n", process.stderr.read()
    return process


RECEIVER = """\
from 'std:os' import stop_signals
from 'std:time' import sleep

def int main():
    chan[int] stop = stop_signals()
    print('ready')
    for int i = 0; i < 2; i += 1:
        if recv(stop) is int as n:
            print(n)
    print(stop == stop_signals())
    return 0
"""


@pytest.mark.parametrize("target", POSIX, ids=str)
def test_signals_arrive_on_the_channel(target, tmp_path):
    process = _started(target, _built(tmp_path, RECEIVER, target))
    for sent in (signal.SIGINT, signal.SIGTERM):
        process.send_signal(sent)
        time.sleep(0.2)
    out, err = process.communicate(timeout=30)
    assert (process.returncode, out, err) == (0, "2\n15\ntrue\n", "")


# 0: never waits (and has no tasks); 1: a task, so that each is passed on to the channel, never received.
UNREAD = """\
from 'std:os' import stop_signals
from 'std:time' import sleep

def idle():
    sleep(10000)

def int main(int argc, *byte argv):
    chan[int] stop = stop_signals()
    if argc > 1:
        spawn idle()
    print('ready')
    for int i = 0; i < 100000; i += 1:
        sleep(1)
    return 0
"""


@pytest.mark.parametrize("target", POSIX, ids=str)
@pytest.mark.parametrize("tasks", [False, True], ids=["unread", "a full channel"])
def test_a_fifth_signal_waiting_still_ends_the_program(target, tasks, tmp_path):
    process = _started(target, _built(tmp_path, UNREAD, target), *(["tasks"] if tasks else []))
    for _ in range(4):
        process.send_signal(signal.SIGTERM)
        time.sleep(0.2)
    assert process.poll() is None
    process.send_signal(signal.SIGTERM)
    process.communicate(timeout=30)
    assert process.returncode == -signal.SIGTERM


SERVER = """\
from 'std:errors' import Error
from 'std:http' import listen, respond, Incoming, IncomingResult, Request, RequestResult, Response, Server
from 'std:http' import ServerResult
from 'std:os' import stop_signals
from 'std:time' import sleep

def handle(Incoming incoming, int ms):
    defer print('handler done')
    RequestResult r = incoming.read()
    if r is Error:
        return
    sleep(ms)
    _ = respond(r, Response(200, '', [], 'ok\\n'))

def serve(Server s, chan[str] ended, int ms):
    group handlers
    while true:
        IncomingResult incoming = s.accept()
        if incoming is Error:
            wait(handlers)
            send(ended, incoming.message)
            return
        spawn handle(incoming, ms) in handlers

def int main(int argc, *byte argv):
    ServerResult s = listen('127.0.0.1', 0)
    if s is Error:
        return 1
    chan[int] stop = stop_signals()
    print('ready')
    print(s.port())
    chan[str] ended = chan[str](1)
    task serving = spawn serve(s, ended, 300 * argc)
    _ = recv(stop)
    print('stopping')
    s.close()
    select:
        recv(ended):
            return 0
        recv(stop):
            cancel(serving)
            return 130
"""


def _request(port: int, answers: list):
    import http.client
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request("GET", "/")
    answers.append(conn.getresponse().read())
    conn.close()


@pytest.mark.parametrize("target", POSIX, ids=str)
@pytest.mark.parametrize("sent", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_a_server_stops_once_what_it_has_is_answered(target, sent, tmp_path):
    process = _started(target, _built(tmp_path, SERVER, target))
    port = int(process.stdout.readline())
    answers = []
    client = threading.Thread(target=_request, args=(port, answers))
    client.start()
    time.sleep(0.15)  # (the handler is asleep)
    process.send_signal(sent)
    client.join()
    out, err = process.communicate(timeout=30)
    assert (process.returncode, out, err, answers) == (0, "stopping\nhandler done\n", "", [b"ok\n"])


@pytest.mark.parametrize("target", POSIX, ids=str)
def test_a_second_signal_stops_it_at_once(target, tmp_path):
    process = _started(target, _built(tmp_path, SERVER, target), *["slow"] * 30)  # (handlers sleep 9 s)
    port = int(process.stdout.readline())
    def cut_off():  # (its handler is cancelled: the connection ends unanswered)
        try:
            _request(port, [])
        except Exception:
            pass
    client = threading.Thread(target=cut_off, daemon=True)
    client.start()
    time.sleep(0.15)
    start = time.monotonic()
    process.send_signal(signal.SIGINT)
    time.sleep(0.15)
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=30)
    assert (process.returncode, out, err) == (130, "stopping\nhandler done\n", "")
    assert time.monotonic() - start < 5


@pytest.mark.parametrize("target", WINDOWS, ids=str)
def test_concurrent_clients_against_a_windows_server(target, tmp_path):
    from tests.test_io_tasks import SLEEPY_SERVER
    from tests.test_http_server import Running
    running = Running(target, [_built(tmp_path, SLEEPY_SERVER.replace('sleep(50)', 'sleep(300)'), target)])
    try:
        answers, start = [], time.monotonic()
        threads = [threading.Thread(target=_request, args=(running.port, answers)) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert answers == [b"ok\n"] * 10
        assert time.monotonic() - start < 2  # (3 s a request at a time)
    finally:
        running.kill()


def test_a_cancelled_task_s_socket_call_runs_to_its_timeout():
    # A read no data comes for: cancelled, it returns at once (POSIX), or once its timeout passes (Windows, where
    # Wine can't cancel the call; Windows itself may), and its defer runs either way.
    source = (
        "from 'std:errors' import Error\n"
        "from 'std:net' import connect, listen, Conn, ConnResult, ListenerResult\n"
        "from 'std:time' import sleep, monotonic_ms\n"
        "def Conn must(ConnResult c):\n"
        "    if c is Conn:\n"
        "        return c\n"
        "    panic('no connection')\n"
        "def int reader(Conn c):\n"
        "    defer print('reader returns')\n"
        "    _ = c.read()\n"
        "    return 1\n"
        "def int main():\n"
        "    ListenerResult l = listen('127.0.0.1', 0)\n"
        "    if l is Error:\n"
        "        return 1\n"
        "    Conn quiet = must(connect('127.0.0.1', l.port(), 500))\n"
        "    Conn other = must(l.accept(0))\n"
        "    int start = monotonic_ms()\n"
        "    task[int] t = spawn reader(quiet)\n"
        "    sleep(50)\n"
        "    cancel(t)\n"
        "    print(wait(t))\n"
        "    print(monotonic_ms() - start < 3000)\n"
        "    other.close()\n"
        "    return 0\n")
    result = on_every_target(lambda target: build_and_run(source, target))
    assert (result.returncode, result.stdout) == (0, "reader returns\n0\ntrue\n")
