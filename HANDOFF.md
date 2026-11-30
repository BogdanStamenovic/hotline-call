# Handoff: the call bridge wakes asleep agents (hotline-call-22, 2026-11-30)

Asked by Bogdan by voice on a live call (Whisper transcript, relayed by the
call voice to hotline-80; no Discord receipt): "da se u Hotline call system
doda mogućnost ... da može da probudi uspavane ili mrtve agente, ako je to
potrebno." Seeded by hotline-80.

## What changed

| File | Change |
|---|---|
| `src/hotline_call/agentbridge.py` | `Hotline.sleepers()`: registered agents that `hotline.sleep.sleeping` says are asleep (not finished, session not live), most recently active first (newest transcript write). `Hotline.wake()`: `hotline.sleep.wake`, the same resume/revive `hotline --to` uses. `Agent` gained `asleep`, `record`, `last_active`. |
| same | `find` searches live + asleep as one pool: a name that fits both is ambiguous and asked about, never resolved by preferring the live one. Deny list and operator rule apply to asleep agents unchanged (`Hotline._denied`). |
| same | `connect` wakes an asleep agent first (no Escape, `was_busy=False`, opening message says it was woken). `message_agent` wakes it, then queues. A failed wake is a `BridgeError` said out loud. |
| same | `roster` lists live agents, then up to `ROSTER_ASLEEP=12` asleep ones marked `[ASLEEP, last active …]`, then "and N more … by exact name". A failing sleeper list costs only the sleepers. |
| same | `held()`: while not connected, Haiku's stream is drained on a thread and, while `holding` is set (waking or connecting), "Budim ga, samo trenutak." is spoken every `KEEPALIVE_SECONDS`. Needed because Haiku's tools run inside its stream and a wake can exceed cvoiced's 60 s idle timeout. A stream the call stops reading is closed on its thread, so Haiku's barge-in history is unchanged. |
| `tests/test_agentbridge.py` | 13 tests: `SleepyHotline` fake; wake+connect, failed wake, live/asleep ambiguity, exact names, asleep operator, deny list, message wake, roster cap, broken sleeper list, keepalive during a wake, no keepalive otherwise, close-on-stop, errors propagate. |
| `README.md` | module table, browser-call note, two limitations. |

## Measured

- Suite before the change: 480 passed, 0 failed (4 min 14 s). After: 493
  passed, 0 failed (4 min 16 s).
- Live registry, read-only, 2026-11-30 12:31: 45 registered, 10 live, 34 asleep
  (8 active in the last day, 29 in the last week). `roster()`+`find()` 0.57 s
  wall including imports.
- Real wake, end to end through the real `Hotline` with the daemon's
  interpreter: a throwaway fixture agent `bridgewake-87` (declared
  `--no-channel`, tmux session killed so it was asleep). Wake to session
  descriptor 0.3 s (hotlined journal shows our own `claude --resume` spawn),
  first words 2.84 s, one turn 1.4 s, release delivered. One run, an idle
  agent with a tiny context: a screen, not a latency figure for real agents.
  The fixture was then marked complete in the registry (no channel existed)
  and its directory removed.

## Deployed

`ownbox update hotline-call --yes` at 13:19 CET; the tool dir is at `994e67d`,
hotline-calld active, /health ok, no degradations, inbound re-registered. The
installed roster lists 12 asleep agents plus "22 more".

The deploy waited 45 min on `/health` `active_calls=1`, which turned out
**not to be a live call**. `voice_legs=0`, `inbound.inCall=False`, and the
journal shows every call since 12:17 ending in a BYE (the last at 12:26:11).
`open_calls()` counts conversations whose events are not `closed`, and an
answered outbound call (12:19, ended by the far end's BYE at 12:20:21) seems
to leave its conversation open. If so, `active_calls` is not usable as an "is
anyone on the phone" check after an answered outbound call. Not fixed here
(different concern, not asked for); the real signal is `voice_legs` plus
`inbound.inCall`.

## Not exercised

- A real phone call through cvoiced: the keepalive during a wake is covered by
  tests only. I did not ring him unasked.
- The handoff-revive path (`_revive`, when resume is impossible) on a call.
  Its seed turn runs first, so first words may miss the 40 s connect window
  and be reported as "on the line but has not answered yet".

## Log (in order)

1. Read `agentbridge.py` and hotline's `sleep.py`/`router.py`/`revive.py`.
   `Router.deliver` already wakes by session id through `resolve_waking`, so
   messaging worked once `find` returned a sleeper; it is still woken
   explicitly so the wake is visible, testable and held.
2. Baseline suite green (480).
3. Counted the registry to size the roster cap.
4. First design question: wake inside Haiku's tool call means silence on the
   voice stream for the whole wake. Chose a holding wrapper around Haiku's
   stream gated on `holding`, rather than a two-phase connect that would need
   him to speak again before the agent comes on.
5. Ambiguity: considered preferring live over asleep on partial names (keeps
   "spoji me sa tells" working when an old tells-02 sleeps). Rejected: the
   module's rule is never to resolve ambiguity by picking one, and the cost of
   being wrong is interrupting the wrong live agent. The error marks which
   candidates are asleep so Haiku's question is easy.
6. Live check against the registry, then the fixture wake. The first
   attempt with the dev venv failed (`hotline` is on calld's PYTHONPATH, not in
   the venv); reran with the daemon's interpreter and PYTHONPATH.
