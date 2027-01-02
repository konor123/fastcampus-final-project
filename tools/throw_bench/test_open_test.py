import types

import bottle_throw as bt  # puts the sort_* packages on sys.path
import open_test as ot
import pytest
from sort_task.bench import workflows as wf
from test_bottle_throw import World, stage_json  # noqa: F401


def crc(d):
    c = 0xFFFF
    for b in d:
        c ^= b
        for _ in range(8):
            c = (c >> 1) ^ 0xA001 if c & 1 else c >> 1
    return [c & 255, c >> 8]


def test_drl_reports_the_opening_curve():
    """Run the program text against a stand-in gripper that opens 1 pulse per ms after the opening frame."""
    regs, pages, sent, clock = {}, [], [], [32700]  # the tick wraps during the test
    box = {"rx": [], "t_open": None}

    def write(frame):
        f = list(frame)
        clock[0] += 20
        if f[1] == 3:
            n, addr = f[5], f[2] * 256 + f[3]
            pos = 446 if box["t_open"] is None else max(0, 446 - (clock[0] - box["t_open"]))
            words = [7] * n if addr == 276 else [clock[0] & 32767, 0, 0, 65436, 0, 0, pos, 0]
            d = [1, 3, 2 * n] + [b for w in words for b in (w >> 8, w & 255)]
        else:
            sent.append(f)
            box["t_open"] = clock[0]
            d = f[:6]
        box["rx"] = d + crc(d)

    def read(_t=None):
        rx, box["rx"] = box["rx"], []
        return len(rx), rx

    def setreg(a, v):
        regs[a] = v
        if a == 15 and v:
            pages.append((v, [regs.get(i) for i in range(16, 22)]))

    exec(ot.render_open_sampling_drl(550), dict(
        flange_serial_open=lambda **_k: None, flange_serial_close=lambda: None, flange_serial_write=write, flange_serial_read=read,
        set_output_register_int=setreg, wait=lambda _s: None, DR_EIGHTBITS=8, DR_PARITY_NONE=0, DR_STOPBITS_ONE=1))
    assert len(sent) == 1 and sent[0][7:9] == [550 >> 8, 550 & 255] and sent[0][-6:-2] == [0, 0, 0, 0]
    assert pages[-1][0] == 250 and len(pages) == ot.SAMPLES + 2


def test_currents_are_limited():
    with pytest.raises(ValueError):
        ot.render_open_sampling_drl(900)


def test_time_to_gap():
    rows = [{"t_ms": 0, "pulse": 446}, {"t_ms": 100, "pulse": 446}, {"t_ms": 200, "pulse": 246}]
    assert ot.time_to_gap(rows, ot.gap_mm(346)) == 150.0
    assert ot.time_to_gap(rows, 105.0) is None


def test_open_test_never_lifts_or_throws(monkeypatch, tmp_path, stage_json):
    w = World(monkeypatch)
    lifted = []
    real = w.move_line
    monkeypatch.setattr(wf, "move_line", lambda b, px, **k: (lifted.append(w.held), real(b, px, **k))[1])

    def sample(_bot, _ma, _first):
        w.held = False
        return [{"t_ms": 0, "pulse": 400, "cur_ma": 0}, {"t_ms": 300, "pulse": 0, "cur_ma": 0}]

    monkeypatch.setattr(ot.make_gripper, "__defaults__", (sample,))
    assert bt.run(stage_json, False, tmp_path, w.detect, open_currents=[550, 650]) == 0
    assert not w.threw and not any(lifted)
    assert len([x for x in w.log if x == ("grip", "grasp")]) == 2
    assert w.log[-1] == ("joint", (0.0, 0.0, 90.0, 0.0, 90.0, 0.0))
    assert len(list(tmp_path.glob("open_test_*.json"))) == 1
