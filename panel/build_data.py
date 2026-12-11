"""Build panel/data.json and panel/index.html from two run logs and FAILURES.md.

No hand-typed numbers: everything comes from runs/*.jsonl (gitignored, so
index.html embeds what it needs) or is quoted from FAILURES.md.

Usage: python panel/build_data.py
"""
import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
PANEL = ROOT / "panel"
RUNS = {
    "direct": "runs/20261206T185331Z-direct-6b118966.jsonl",
    "code": "runs/20261208T235812Z-code-c8d5a9dd.jsonl",
}


def load(rel):
    return [json.loads(x) for x in open(ROOT / rel)]


def trajectory(rel):
    ev = load(rel)
    start = ev[0]["data"]
    end = next(e for e in ev if e["type"] == "run_end")
    turn, items, by_id = 0, [], {}
    for e in ev:
        t, d, src = e["type"], e["data"], f"{rel} · seq {e['seq']}"
        if t == "llm_request":
            turn = d["turn"]
        elif t == "llm_response":
            text = " ".join(c.get("text", "") for c in d["body"]["content"] if c["type"] == "text").strip()
            items.append({"turn": turn, "kind": "say", "text": text, "src": src,
                          "stop": d["body"]["stop_reason"]})
        elif t == "tool_call":
            it = {"turn": turn, "kind": "call", "name": d["name"], "input": d["input"], "src": src}
            by_id[d["id"]] = it
            items.append(it)
        elif t == "execution":
            it = next(i for i in reversed(items) if i["kind"] == "call" and i["name"] == "execute")
            it["execution"] = {**d, "src": src}
        elif t == "tool_result":
            it = by_id[d["id"]]
            it["result"] = {"content": d["content"], "is_error": d["is_error"], "src": src}
    return {"log": rel, "start": {**start, "src": f"{rel} · seq {ev[0]['seq']}"},
            "end": {**end["data"], "src": f"{rel} · seq {end['seq']} (run_end)"},
            "turns": max(i["turn"] for i in items), "items": items}


def failure(n):
    path = ROOT / "FAILURES.md"
    lines = path.read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith(f"## {n}."))
    j = next((k for k in range(i + 1, len(lines)) if lines[k].startswith("## ")), len(lines))
    body = " ".join(l.strip() for l in lines[i + 1:j] if l.strip())
    fields = dict(re.findall(r"- \*\*(.+?):\*\* (.+?)(?= - \*\*|$)", body))
    return {"title": lines[i][3:].strip(), "fields": fields, "src": f"FAILURES.md:{i+1}"}


def quote(rel, text):
    """Locate `text` in a file (whitespace-normalised); fail loudly if absent."""
    raw = (ROOT / rel).read_text()
    norm, idx = [], []
    for n, ch in enumerate(raw):
        if ch.isspace():
            if norm and norm[-1] == " ":
                continue
            ch = " "
        norm.append(ch)
        idx.append(n)
    pos = "".join(norm).find(text)
    assert pos >= 0, f"not found in {rel}: {text!r}"
    return {"text": text, "src": f"{rel}:{raw[:idx[pos]].count(chr(10)) + 1}"}


def where(rel, needle):
    """file:line of the first line containing `needle` (asserted to exist)."""
    for n, line in enumerate((ROOT / rel).read_text().splitlines(), 1):
        if needle in line:
            return f"{rel}:{n}  {line.strip()}"
    raise AssertionError(f"{needle!r} not in {rel}")


def context():
    q = lambda t: quote("CLAUDE.md", t)
    return {
        "what": q("It writes a program that calls the tools as functions, the program runs in a sandbox, and only the return value goes back into context."),
        "who": q("Popularised by Cloudflare (Sep 2025) and Anthropic (\"Code execution with MCP\", Nov 2025)."),
        "when": q("direct tool calls are cheaper for roughly 1–2 calls, and code mode wins on long chains."),
        "question": q("where does code mode actually help, measured on my own domain?"),
        "no_frameworks": q("No LangChain, LangGraph or agent SDKs."),
    }


def harness():
    sb, br = "src/code_mode_lab/codemode/sandbox.py", "src/code_mode_lab/codemode/bridge.py"
    out = subprocess.run(["uv", "run", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True).stdout
    passed = int(re.search(r"(\d+) passed", out).group(1))
    assert "failed" not in out.splitlines()[-1], out.splitlines()[-1]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    provs = {}
    for f in sorted((ROOT / "runs").glob("2*.jsonl")):
        pv = json.loads(open(f).readline())["data"]["config"]["provider"]
        provs[pv] = provs.get(pv, 0) + 1
    return {
        "providers_used": {"v": provs, "src": f"runs/*.jsonl run_start.config.provider ({sum(provs.values())} runs)"},
        "tests": {"v": passed, "src": f"uv run pytest -q at build time (commit {commit}): {out.splitlines()[-1]}"},
        "src": {
            "loop": where("src/code_mode_lab/direct/loop.py", "Direct tool calling"),
            "providers": where("src/code_mode_lab/providers.py", '"ollama"'),
            "adapter": quote("src/code_mode_lab/ollama.py", "so the loop never knows which provider it's talking to.")["src"],
            "malformed": where("src/code_mode_lab/ollama.py", "MALFORMED_TOOL ="),
            "network": where(sb, '"--network", "none"'),
            "readonly": where(sb, '"--read-only"'),
            "limits": where(sb, '"--cpus"'),
            "caps": where(sb, '"--cap-drop", "ALL"'),
            "bridge": quote(br, "Every line from the sandbox is untrusted input")["src"],
            "watchdog": where(br, "Watchdog"),
            "oracle": where("README.md", "lab/oracle.py"),
            "surrogate": where("README.md", "lab/surrogate.py"),
            "tools": where("src/code_mode_lab/lab/tools.py", "def run_experiment"),
            "log": where("README.md", "telemetry/trajectory.py"),
        },
    }


def summary(rel):
    """Headline numbers of one run; works on an unfinished log (status 'running')."""
    ev = load(rel)
    cfg = ev[0]["data"]["config"]
    ex = [e["data"] for e in ev if e["type"] == "execution"]
    end = next((e for e in ev if e["type"] == "run_end"), None)
    out = {"log": rel, "mode": ev[0]["data"]["mode"], "model": cfg["model"], "seed": cfg["seed"],
           "budget": cfg["budget"], "max_turns": cfg["max_turns"],
           "executions": len(ex), "sandbox_calls": sum(x.get("calls", 0) for x in ex)}
    if end is None:
        out.update(status="running", turns=max(e["data"]["turn"] for e in ev if e["type"] == "llm_request"))
        return out
    d = end["data"]
    out.update(status="done", src=f"{rel} · seq {end['seq']} (run_end)", stop_reason=d["stop_reason"],
               turns=d["turns"], experiments_used=d["experiments_used"],
               regret=(d.get("reported") or {}).get("regret"),
               tokens=d["input_tokens"] + d["cache_read_input_tokens"] + d["output_tokens"],
               tokens_parts={k: d[k] for k in ("input_tokens", "cache_read_input_tokens", "output_tokens")})
    return out


def step4():
    batch = "runs/batch-20261209T093506Z.json"
    b = json.load(open(ROOT / batch))
    rows = [{"seed": r["seed"], "executions": r["executions"], "sandbox_calls": r["sandbox_calls"],
             "turns": r["turns"], "src": f"{batch} → rows[arm=code, seed={r['seed']}]"}
            for r in b["rows"] if r["arm"] == "code"]
    code20 = summary("runs/20261209T093644Z-code-687f1fce.jsonl")
    direct20 = None
    for f in sorted((ROOT / "runs").glob("2*-direct-*.jsonl")):
        c = json.loads(open(f).readline())["data"]["config"]
        if c["budget"] == 20 and c["model"] == code20["model"] and c["seed"] == code20["seed"]:
            direct20 = summary(f"runs/{f.name}")
    b8 = {arm: [{"seed": r["seed"], "turns": r["turns"], "experiments_used": r["experiments_used"],
                 "regret": r["reported_regret"], "stop_reason": r["stop_reason"],
                 "tokens": r["input_tokens"] + r["cache_read_input_tokens"] + r["output_tokens"],
                 "executions": r["executions"], "sandbox_calls": r["sandbox_calls"],
                 "src": f"{batch} → rows[arm={arm}, seed={r['seed']}]"}
                for r in b["rows"] if r["arm"] == arm] for arm in ("direct", "code")}
    return {"batch": {"model": b["args"]["model"], "budget": b["args"]["budget"], "rows": rows, "src": batch, "b8": b8},
            "code20": code20, "direct20": direct20, "failure11": failure(11)}


# Claude Sonnet 5.5 list prices, USD per million tokens (cache hit = 0.05x input).
PRICE = {"model": "Claude Sonnet 5.5", "input": 2.0, "cache_read": 0.10, "output": 10.0,
         "src": "https://platform.claude.com/docs/en/about-claude/pricing (read 2026-12-09)"}


def cost(u):
    """Estimate only: these runs used a local model, so the counts are Ollama's, via the adapter."""
    return (u["input_tokens"] * PRICE["input"] + u.get("cache_read_input_tokens", 0) * PRICE["cache_read"]
            + u["output_tokens"] * PRICE["output"]) / 1e6


def replay(rel):
    """Turn-by-turn record of one run for the replay page: times relative to run start."""
    from datetime import datetime
    ev = load(rel)
    ts = lambda e: datetime.fromisoformat(e["ts"])
    t0, turns, inner_open = ts(ev[0]), [], None
    for e in ev:
        t, d, src = e["type"], e["data"], f"{rel} · seq {e['seq']}"
        rel_t = (ts(e) - t0).total_seconds()
        if t == "llm_request":
            turns.append({"turn": d["turn"], "t_req": rel_t, "calls": []})
        elif t == "llm_response":
            u = d["body"]["usage"]
            turns[-1].update(t_resp=rel_t, src=src, usage=u, cost=cost(u),
                             text=" ".join(c.get("text", "") for c in d["body"]["content"] if c["type"] == "text").strip())
        elif t == "tool_call":
            turns[-1]["calls"].append({"name": d["name"], "input": d["input"], "inner": [], "src": src})
        elif t == "sandbox_tool_call":
            inner_open = {"name": d["name"], "input": d["input"], "t": rel_t}
            turns[-1]["calls"][-1]["inner"].append(inner_open)
        elif t == "sandbox_tool_result":
            inner_open.update(out=d["content"][:300], err=d["is_error"])
        elif t == "execution":
            turns[-1]["calls"][-1]["execution"] = {k: d[k] for k in ("status", "calls", "duration_s")}
        elif t == "tool_result":
            c = turns[-1]["calls"][-1]
            c.update(out=d["content"][:600], err=d["is_error"], t_out=rel_t)
    end = next(e for e in ev if e["type"] == "run_end")
    return {"log": rel, "config": ev[0]["data"]["config"], "mode": ev[0]["data"]["mode"],
            "end": {**end["data"], "t": (ts(end) - t0).total_seconds(), "src": f"{rel} · seq {end['seq']} (run_end)"},
            "turns": turns}


def main():
    data = {"runs": {k: trajectory(v) for k, v in RUNS.items()}, "failure9": failure(9),
            "context": context(), "harness": harness(), "s4": step4(), "price": PRICE}
    for k in ("direct20", "code20"):
        r = data["s4"][k]
        r["cost"] = cost(r["tokens_parts"])
    # sanity: the two runs differ only in mode
    a, b = (data["runs"][k]["start"] for k in RUNS)
    for k in ("model", "seed", "budget", "provider"):
        assert a["config"][k] == b["config"][k], k
    (PANEL / "data.json").write_text(json.dumps(data, indent=1))
    blob = json.dumps(data).replace("</", "<\\/")
    tpl = (PANEL / "template.html").read_text()
    (PANEL / "index.html").write_text(tpl.replace("/*__DATA__*/null", blob))
    rp = {"price": PRICE, "direct": replay(data["s4"]["direct20"]["log"]), "code": replay(data["s4"]["code20"]["log"])}
    rtpl = (PANEL / "replay_template.html").read_text()
    (PANEL / "replay.html").write_text(rtpl.replace("/*__DATA__*/null", json.dumps(rp).replace("</", "<\\/")))
    print("wrote panel/data.json, panel/index.html and panel/replay.html")


if __name__ == "__main__":
    main()
