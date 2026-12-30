"""The API connection pool must survive api.anthropic.com closing idle
keep-alive connections (5-15 s), which made every call answer
"izvini, nesto mi se zaglavilo" on 2026-12-20."""
import http.client

import pytest

from hotline_call import haikuagent
from hotline_call.haikuagent import HaikuUnavailable, _Pool


class Conn:
    def __init__(self, dead=False):
        self.dead = dead
        self.closed = False

    def request(self, *a, **k):
        if self.dead:
            raise http.client.RemoteDisconnected(
                "Remote end closed connection without response")

    def getresponse(self):
        return "resp"

    def close(self):
        self.closed = True


def pool_with(fresh):
    p = _Pool()
    made = []

    def _new():
        c = fresh()
        made.append(c)
        return c
    p._new = _new
    return p, made


def test_retry_uses_fresh_connection_not_another_pooled_one():
    p, made = pool_with(Conn)
    stale = [Conn(dead=True) for _ in range(3)]
    for c in stale:
        p.give_back(c, reuse=True)
    conn, resp = p.post(b"{}", {})
    assert resp == "resp"
    assert len(made) == 1 and conn is made[0]
    assert stale[-1].closed


def test_connection_idle_past_max_is_dropped_untried(monkeypatch):
    p, made = pool_with(Conn)
    clock = [100.0]
    monkeypatch.setattr(haikuagent.time, "monotonic", lambda: clock[0])
    old = Conn(dead=True)
    p.give_back(old, reuse=True)
    clock[0] += haikuagent.MAX_IDLE + 20
    conn, _ = p.post(b"{}", {})
    assert old.closed and conn is made[0]
    assert p.idle == []


def test_young_pooled_connection_is_reused(monkeypatch):
    p, made = pool_with(Conn)
    clock = [100.0]
    monkeypatch.setattr(haikuagent.time, "monotonic", lambda: clock[0])
    young = Conn()
    p.give_back(young, reuse=True)
    clock[0] += 1
    conn, _ = p.post(b"{}", {})
    assert conn is young and made == []


def test_fresh_failure_raises():
    p, _ = pool_with(lambda: Conn(dead=True))
    with pytest.raises(HaikuUnavailable):
        p.post(b"{}", {})


def test_dead_connections_from_an_earlier_call_do_not_evict_a_live_one(monkeypatch):
    """The pool is process-wide: a call hours later found it full of dead
    connections, and give_back closed the fresh one as overflow."""
    p, _ = pool_with(Conn)
    clock = [100.0]
    monkeypatch.setattr(haikuagent.time, "monotonic", lambda: clock[0])
    old = [Conn(dead=True) for _ in range(p.keep)]
    for c in old:
        p.give_back(c, reuse=True)
    clock[0] += 3600
    live = Conn()
    p.give_back(live, reuse=True)
    assert not live.closed and all(c.closed for c in old)
    assert [c for c, _ in p.idle] == [live]


def test_old_pool_full_of_dead_connections_still_answers(monkeypatch):
    """The 2026-12-20 22:25 failure end to end: three dead connections left
    from the previous call, the next turn must still get an answer."""
    p, made = pool_with(Conn)
    clock = [100.0]
    monkeypatch.setattr(haikuagent.time, "monotonic", lambda: clock[0])
    for _ in range(p.keep):
        p.give_back(Conn(dead=True), reuse=True)
    clock[0] += 2.0     # even young-looking dead ones
    conn, resp = p.post(b"{}", {})
    assert resp == "resp" and conn is made[-1]
