"""qpu-smi: shows how busy the QPU (V3D) is, which processes use it, and the manager service state.

Run: python3 -B -m qpu_smi [-l N] [--json] [--url URL]
The unpacked driver directory must be on PYTHONPATH (host: `. /run/qpu-engine/env.sh`; CDI containers already have it).
`-B` keeps .pyc files out of the unpacked tree. Interactive shells that sourced env.sh also get a `qpu-smi` alias;
`sudo make install-smi` installs scripts/qpu-smi as a real command that also works under `watch`.
Uses only the standard library (Python 3.11+) and writes no files.

Sources:
- Device: v3d sysfs `gpu_stats` (per-queue cumulative job count and run time in ns, kernel 6.8+). Utilization is
  growth of csd + cache_clean run time / growth of timestamp. Other queues (bin, render, tfu, cpu) show as "other GPU".
- Processes: fdinfo of /dev/dri/ links under /proc/<pid>/fd (`drm-driver: v3d`). Only processes the caller can read
  are shown (same uid, all if root, within its own PID namespace). The rest, global growth minus the visible sum, is
  reported as "invisible use". A `drm-client-id` shared via dup or fork is counted once, under the lowest PID.
- Manager service: GET /healthz, /driver, /v1/stats, /v1/models (read only). Attached-process entries from /driver
  are paired when PID (in the user's namespace), uid and container flag match exactly one on each side. Those values
  lag by up to 5 s.
- Clock: vcgencmd (if present). Temperature: thermal_zone0.
"""

from __future__ import annotations

import argparse
import json
import os
import pwd
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

PORT = 4377
SAMPLE_S = 1.0              # sampling window when no -l is given
HTTP_TIMEOUT_S = 2.0
OWN = ("csd", "cache_clean")            # our kernels: CSD jobs plus the cache clean attached to each job
OTHER = ("bin", "render", "tfu", "cpu")
THERMAL = Path("/sys/class/thermal/thermal_zone0/temp")
_KV = re.compile(r"^([A-Za-z0-9_-]+):[ \t]*(.*?)[ \t]*$", re.M)
_UNITS = {"": 1, "B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}


# ---- reading ---------------------------------------------------------------------------------------------------------

def parse_size(text: str) -> int:
    """fdinfo memory value ("0", "18696 KiB") to bytes."""
    num, _, unit = text.strip().partition(" ")
    unit = unit.strip()
    if unit not in _UNITS:
        raise ValueError(f"unknown size unit: {text!r}")
    return int(num) * _UNITS[unit]


def parse_fdinfo(text: str) -> dict[str, Any] | None:
    """fdinfo of a v3d render node fd → {client_id, busy_ns(csd + cache_clean), jobs(csd), mem}. None if not v3d."""
    kv = dict(_KV.findall(text))
    if kv.get("drm-driver") != "v3d" or "drm-client-id" not in kv:
        return None

    def num(key: str) -> int:
        v = kv.get(key)
        return int(v.split()[0]) if v else 0
    return {"client_id": kv["drm-client-id"], "busy_ns": sum(num(f"drm-engine-{q}") for q in OWN),
            "jobs": num("v3d-jobs-csd"), "mem": parse_size(kv.get("drm-total-memory", "0"))}


def gpu_stats_path(sys_root: Path, env: Mapping[str, str]) -> Path | None:
    """Same rule as the manager service tuner: sysfs of QPU_RENDER_NODE, else card*. None on kernels before 6.8."""
    drm = sys_root / "class" / "drm"
    cands = []
    node = env.get("QPU_RENDER_NODE")
    if node:
        cands.append(drm / Path(node).name / "device" / "gpu_stats")
    cands += sorted(drm.glob("card*/device/gpu_stats"))
    return next((c for c in cands if c.is_file()), None)


def read_gpu_stats(path: Path) -> dict[str, tuple[int, int, int]] | None:
    """queue → (timestamp ns, cumulative job count, cumulative run time ns). None if unreadable."""
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return None
    out = {}
    for line in lines[1:]:
        f = line.split()
        if len(f) == 4 and all(x.isdigit() for x in f[1:]):
            out[f[0]] = (int(f[1]), int(f[2]), int(f[3]))
    return out or None


def read_status(path: Path) -> dict[str, Any] | None:
    try:
        kv = dict(_KV.findall(path.read_text()))
        return {"name": kv["Name"], "uid": int(kv["Uid"].split()[0]), "nspid": [int(x) for x in kv["NSpid"].split()]}
    except (OSError, KeyError, ValueError):
        return None


def reader_nested(proc_root: Path) -> bool:
    """Is this process outside the outer (host) PID namespace? If so, every visible process is in a container."""
    st = read_status(proc_root / "self" / "status")
    return st is not None and len(st["nspid"]) > 1


def in_container() -> bool:
    return Path("/.dockerenv").exists() or reader_nested(Path("/proc"))


def scan(proc_root: Path) -> dict[int, dict[str, Any]]:
    """Readable processes holding a v3d fd: PID → {pid, name, uid, nspid, clients{client_id: fdinfo}}."""
    procs: dict[int, dict[str, Any]] = {}
    seen: set[str] = set()
    for pid in sorted(int(d.name) for d in proc_root.iterdir() if d.name.isdigit()):
        d = proc_root / str(pid)
        try:
            fds = os.listdir(d / "fd")
        except OSError:
            continue        # no permission or already exited; its share goes to invisible use.
        clients: dict[str, dict[str, Any]] = {}
        for fd in fds:
            try:
                if not os.readlink(d / "fd" / fd).startswith("/dev/dri/"):
                    continue
                info = parse_fdinfo((d / "fdinfo" / fd).read_text())
            except OSError:
                continue
            if info is not None and info["client_id"] not in seen:
                clients[info["client_id"]] = info
        if not clients:
            continue
        st = read_status(d / "status")
        if st is None:
            continue
        seen.update(clients)
        procs[pid] = {"pid": pid, **st, "clients": clients}
    return procs


def snapshot(proc_root: Path, stats_path: Path | None) -> dict[str, Any]:
    return {"gpu": read_gpu_stats(stats_path) if stats_path is not None else None, "procs": scan(proc_root),
            "mono": time.monotonic()}


def clock_mhz() -> int | None:
    exe = shutil.which("vcgencmd")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "measure_clock", "v3d"], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"=(\d+)", out)
    return round(int(m.group(1)) / 1e6) if m else None


def temperature_c(path: Path = THERMAL) -> float | None:
    try:
        return round(int(path.read_text()) / 1000, 1)
    except (OSError, ValueError):
        return None


# ---- manager service -------------------------------------------------------------------------------------------------

def default_urls(in_container: bool) -> list[str]:
    host = f"http://127.0.0.1:{PORT}"
    return [f"http://qpu-engine:{PORT}", host] if in_container else [host]


def _get(url: str) -> tuple[int, Any]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except ValueError:
            return e.code, None


def _why(e: Exception) -> str:
    return str(e.reason) if isinstance(e, urllib.error.URLError) else str(e) or type(e).__name__


def manager_view(urls: list[str]) -> tuple[dict[str, Any] | None, str | None]:
    """Try each URL in turn; state of the first manager service that answers. (None, reason) if none is reachable."""
    errors = []
    for base in urls:
        base = base.rstrip("/")
        try:
            code, health = _get(base + "/healthz")
        except (OSError, ValueError) as e:
            errors.append(f"{base}: {_why(e)}")
            continue
        return _assemble(base, code, health), None
    return None, "; ".join(errors)


def _assemble(base: str, code: int, health: Any) -> dict[str, Any]:
    def part(path: str) -> dict[str, Any]:
        try:
            c, body = _get(base + path)
        except (OSError, ValueError):
            return {}
        return body if c == 200 and isinstance(body, dict) else {}
    ok = code == 200 and isinstance(health, dict)
    h: dict[str, Any] = health if ok else {}
    reason = "ok" if ok else (health.get("reason") if isinstance(health, dict) and health.get("reason")
                              else f"HTTP {code}")
    drv, st, md = part("/driver"), part("/v1/stats"), part("/v1/models")
    http = st.get("http") or {}
    lat = http.get("latency_ms") or {}
    ident = h.get("v3d_ident") or {}
    hdrv = h.get("driver") or {}
    clients = drv.get("clients") if isinstance(drv.get("clients"), list) else []
    return {"url": base, "health": reason,
            "driver_status": drv.get("status", hdrv.get("status")),
            "driver_version": drv.get("version", hdrv.get("version")),
            "clients": len(clients) if drv else hdrv.get("clients"),
            "v3d": f"{ident['major']}.{ident['minor']}" if "major" in ident and "minor" in ident else None,
            "node": h.get("device"),
            "mem_budget": drv.get("mem_budget") or h.get("mem_budget"),
            "reset_count": h.get("reset_count"),
            "global_reset_count": st.get("global_reset_count", h.get("global_reset_count")),
            "resets_in_window": http.get("resets_in_window"), "reset_storm": http.get("reset_storm"),
            "waiting": http.get("waiting"), "latency_ms": {"p50": lat.get("p50"), "p99": lat.get("p99")},
            "tuning_queued": (st.get("tuning") or drv.get("tuning") or {}).get("queued"),
            "models": [{"name": m.get("name"), "precision": m.get("precision"), "status": m.get("status")}
                       for m in md.get("models", []) if isinstance(m, dict)],
            "client_list": clients}


# ---- computing -------------------------------------------------------------------------------------------------------

def _user(uid: int) -> str:
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


def build_report(s0: dict[str, Any], s1: dict[str, Any], manager: dict[str, Any] | None, manager_error: str | None,
                 extras: Mapping[str, Any]) -> dict[str, Any]:
    """Build the device line, process table and invisible use from the growth between two snapshots."""
    g0, g1 = s0["gpu"], s1["gpu"]
    nested = bool(extras.get("reader_nested", False))
    busy: int | None = None
    if g0 and g1 and "csd" in g0 and "csd" in g1 and g1["csd"][0] > g0["csd"][0]:
        window_ns = g1["csd"][0] - g0["csd"][0]

        def grew(q: str) -> int:
            return g1[q][2] - g0[q][2] if q in g0 and q in g1 else 0
        busy = sum(grew(q) for q in OWN)
        jobs = g1["csd"][1] - g0["csd"][1]
        device = {"util_pct": round(min(100.0, 100 * busy / window_ns), 1),
                  "csd_jobs_per_s": round(jobs * 1e9 / window_ns, 1),
                  "other_util_pct": round(min(100.0, 100 * sum(grew(q) for q in OTHER) / window_ns), 1)}
    else:
        window_ns = max(1, round((s1["mono"] - s0["mono"]) * 1e9))
        device = {"util_pct": None, "csd_jobs_per_s": None, "other_util_pct": None}
    device = {"v3d": manager["v3d"] if manager else None,
              "node": (manager or {}).get("node") or extras.get("node"), **device,
              "clock_mhz": extras.get("clock_mhz"), "temperature_c": extras.get("temperature_c")}

    procs = []
    visible = 0
    for pid, p in sorted(s1["procs"].items()):
        before = (s0["procs"].get(pid) or {}).get("clients", {})
        ns = jobs_p = 0
        for cid, c in p["clients"].items():
            b = before.get(cid)
            ns += max(0, c["busy_ns"] - (b["busy_ns"] if b else 0))
            jobs_p += max(0, c["jobs"] - (b["jobs"] if b else 0))
        visible += ns
        procs.append({"pid": pid, "user": _user(p["uid"]), "name": p["name"], "uid": p["uid"], "nspid": p["nspid"],
                      "container": nested or len(p["nspid"]) > 1, "gpu_ms": round(ns / 1e6, 1),
                      "util_pct": round(100 * ns / window_ns, 1), "jobs": jobs_p,
                      "mem": sum(c["mem"] for c in p["clients"].values()), "driver": None})
    invisible = None
    if busy is not None:
        rest = max(0, busy - visible)
        invisible = {"gpu_ms": round(rest / 1e6, 1), "util_pct": round(100 * rest / window_ns, 1)}
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "window_s": round(window_ns / 1e9, 3), "device": device,
            "processes": procs, "invisible": invisible, "manager": manager, "manager_error": manager_error}


def pair(procs: list[dict[str, Any]], clients: list[dict[str, Any]], reader_nested: bool) -> None:
    """Attach the /driver entry to `driver` only when (PID, uid, in-container) matches exactly one on each side."""
    def pkey(p: dict[str, Any]) -> tuple[Any, ...]:
        return (p["nspid"][-1], p["uid"], reader_nested or len(p["nspid"]) > 1)

    def ckey(c: dict[str, Any]) -> tuple[Any, ...]:
        return (c.get("pid"), c.get("uid"), bool(c.get("container")))
    pc = Counter(pkey(p) for p in procs)
    cc = Counter(ckey(c) for c in clients)
    by_key = {ckey(c): c for c in clients}
    for p in procs:
        k = pkey(p)
        if pc[k] == 1 and cc[k] == 1:
            p["driver"] = by_key[k]


# ---- table -----------------------------------------------------------------------------------------------------------

def width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 0 if unicodedata.combining(ch) else 1 for ch in s)


def fit(s: str, w: int) -> str:
    """Truncate to display width w (ending in … if it overflows)."""
    if width(s) <= w:
        return s
    out, used = [], 0
    for ch in s:
        cw = width(ch)
        if used + cw > w - 1:
            break
        out.append(ch)
        used += cw
    return "".join(out) + "…"


def _cell(s: str, w: int, right: bool = False) -> str:
    s = fit(s, w)
    pad = " " * (w - width(s))
    return pad + s if right else s + pad


def _size(n: int | None) -> str:
    if n is None:
        return "-"
    for unit, k in (("GiB", 30), ("MiB", 20), ("KiB", 10)):
        if n >= 1 << k:
            return f"{n / (1 << k):.1f} {unit}"
    return f"{n} B"


def _num(x: float | int | None, suffix: str = "") -> str:
    return "-" if x is None else f"{x}{suffix}"


# The screen is plain ASCII boxes so it lines up in any terminal, under `watch`, and in logs.
#   +---- W ----+          full-width row:  "| " + text(W - 4) + " |"
#   | L  | R    |          two-column row:  "| " + left(HALF_L) + " | " + right(HALF_R) + " |"
HALF_L, HALF_R = 41, 41
W = HALF_L + HALF_R + 7     # 89 columns, borders included

# processes table: (header, width, right-aligned); widths plus one space between columns == W - 4
COLS = (("PID", 7, True), ("USER", 8, False), ("NAME", 12, False), ("GPU ms", 8, True), ("UTIL", 6, True),
        ("JOBS", 6, True), ("DEV MEM", 9, True), ("CTR", 3, False), ("MEM SHARE", 9, True), ("FALLBACK", 8, True))


def _lr(left: str, right: str, w: int) -> str:
    """`left` flush left and `right` flush right inside width w (left is cut first)."""
    right = fit(right, w)
    left = fit(left, max(0, w - width(right) - 1))
    return left + " " * (w - width(left) - width(right)) + right


def _rule(fill: str = "-", split: bool = False, end: str = "+") -> str:
    if split:
        return end + fill * (HALF_L + 2) + "+" + fill * (HALF_R + 2) + end
    return end + fill * (W - 2) + end


def _full(text: str) -> str:
    return "| " + _cell(text, W - 4) + " |"


def _pair(left: str, right: str) -> str:
    return "| " + _cell(left, HALF_L) + " | " + _cell(right, HALF_R) + " |"


def _row(cells: list[str]) -> str:
    return _full(" ".join(_cell(c, w, r) for c, (_, w, r) in zip(cells, COLS)))


def _wrap(head: str, items: list[str]) -> list[str]:
    """Join items after head, breaking into full-width rows."""
    lines, cur = [], head
    for it in items:
        piece = it if cur == head else ", " + it
        if width(cur + piece) > W - 4 and cur != head:
            lines.append(cur)
            cur = " " * width(head) + it
        else:
            cur += piece
    lines.append(cur)
    return [_full(x) for x in lines]


def _device_rows(d: dict[str, Any], m: dict[str, Any] | None) -> list[tuple[str, str]]:
    budget = (m or {}).get("mem_budget") or {}
    util = "n/a (no gpu_stats)" if d["util_pct"] is None else f"{d['util_pct']:.1f} %"
    return [("QPU", f"V3D {d['v3d'] or '?'}"),
            ("Node", d["node"] or "-"),
            ("QPU util", util),
            ("Other GPU use", "-" if d["other_util_pct"] is None else f"{d['other_util_pct']:.1f} %"),
            ("CSD jobs", "-" if d["csd_jobs_per_s"] is None else f"{d['csd_jobs_per_s']:.1f} /s"),
            ("Clock", _num(d["clock_mhz"], " MHz")),
            ("Temperature", "-" if d["temperature_c"] is None else f"{d['temperature_c']:.1f} C"),
            ("Device memory", f"{_size(budget.get('device_granted'))} / {_size(budget.get('device'))}")]


def _manager_rows(m: dict[str, Any] | None) -> list[tuple[str, str]]:
    if m is None:
        return [("Manager", "unreachable")]
    lat = m["latency_ms"]
    storm = "-" if m["reset_storm"] is None else ("yes" if m["reset_storm"] else "no")
    return [("Manager", m["url"]),
            ("Health", str(m["health"])),
            ("Attached processes", _num(m["clients"])),
            ("GPU resets", f"{_num(m['reset_count'])} (global {_num(m['global_reset_count'])})"),
            ("Resets in 10 min", f"{_num(m['resets_in_window'])}, storm {storm}"),
            ("HTTP queue", _num(m["waiting"])),
            ("Latency p50 / p99", f"{_num(lat['p50'])} / {_num(lat['p99'])} ms"),
            ("Tuning queue", _num(m["tuning_queued"]))]


def render(rep: dict[str, Any]) -> str:
    d, m = rep["device"], rep["manager"]
    left = [_lr(k, v, HALF_L) for k, v in _device_rows(d, m)]
    right = [_lr(k, v, HALF_R) for k, v in _manager_rows(m)]
    title = "unreachable" if m is None else f"{_num(m['driver_version'])} ({_num(m['driver_status'])})"
    stamp = rep["time"][:19].replace("T", " ") + " " + rep["time"][19:]
    lines = [_lr(stamp, f"sampled over {rep['window_s']:.1f} s", W),
             _rule(),
             _full(_lr("QPU-SMI", f"Driver: {title}", W - 4)),
             _rule(split=True, end="|")]
    for i in range(max(len(left), len(right))):
        lines.append(_pair(left[i] if i < len(left) else "", right[i] if i < len(right) else ""))
    lines.append(_rule(split=True, end="|"))
    if m is None:
        lines.append(_full(f"Manager error: {rep['manager_error']}"))
    else:
        lines += _wrap("Models: ", [f"{x['name']} {x['precision']} {x['status']}" for x in m["models"]] or ["none"])
    lines += [_rule(), "", _rule(), _full("Processes:"), _row([h for h, _, _ in COLS]), _rule("=", end="|")]
    for p in rep["processes"]:
        drv = p["driver"] or {}
        lines.append(_row([str(p["pid"]), p["user"], p["name"], f"{p['gpu_ms']:.1f}", f"{p['util_pct']:.1f}%",
                           str(p["jobs"]), _size(p["mem"]), "yes" if p["container"] else "no",
                           _size(drv["mem_share"]) if "mem_share" in drv else "-", _num(drv.get("fallback"))]))
    inv = rep["invisible"]
    if inv is not None and inv["gpu_ms"] > 0:
        lines.append(_row(["-", "-", "(not visible)", f"{inv['gpu_ms']:.1f}", f"{inv['util_pct']:.1f}%"]
                          + [""] * (len(COLS) - 5)))
    if not rep["processes"] and not (inv is not None and inv["gpu_ms"] > 0):
        lines.append(_full("No processes using the QPU"))
    lines.append(_rule())
    return "\n".join(lines)


# ---- main ------------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qpu-smi", description="QPU (V3D) utilization, processes using it, manager state")
    ap.add_argument("-l", "--loop", type=float, metavar="N", help="redraw every N s after the first table (Ctrl+C)")
    ap.add_argument("--json", action="store_true", help="same content as JSON (one object per line with -l)")
    ap.add_argument("--url", action="append", metavar="URL",
                    help=f"manager service URL; repeat to try several in order (default: host http://127.0.0.1:{PORT}, "
                         f"inside a container http://qpu-engine:{PORT} first)")
    args = ap.parse_args(argv)
    if args.loop is not None and args.loop <= 0:
        ap.error("-l must be greater than 0")
    urls = args.url or default_urls(in_container())
    proc = Path("/proc")
    stats = gpu_stats_path(Path("/sys"), os.environ)
    nested = reader_nested(proc)
    clear = args.loop is not None and not args.json and sys.stdout.isatty()
    try:
        prev = snapshot(proc, stats)
        due = time.monotonic() + SAMPLE_S
        while True:
            time.sleep(max(0.0, due - time.monotonic()))
            cur = snapshot(proc, stats)
            mgr, err = manager_view(urls)
            rep = build_report(prev, cur, mgr, err, {"clock_mhz": clock_mhz(), "temperature_c": temperature_c(),
                                                     "reader_nested": nested,
                                                     "node": os.environ.get("QPU_RENDER_NODE")})
            pair(rep["processes"], mgr["client_list"] if mgr else [], nested)
            if args.json:
                out = json.dumps(rep, ensure_ascii=False, indent=None if args.loop is not None else 1)
            else:
                out = ("\x1b[H\x1b[2J" if clear else "") + render(rep) + ("\n" if args.loop is not None else "")
            print(out, flush=True)
            if args.loop is None:
                return 0
            prev = cur
            due = max(due + args.loop, time.monotonic())
    except KeyboardInterrupt:
        return 0
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
