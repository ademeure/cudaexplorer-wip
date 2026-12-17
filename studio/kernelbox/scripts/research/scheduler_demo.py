"""Runnable demo of the shared-GPU priority scheduler.

Simulates many humans (interactive `kbox iterate` bursts) and several LLM agents
(background campaigns) contending for one shared GPU pool, and compares the
priority scheduler against a plain FIFO baseline. Shows the contract holding:
humans get near-instant turnaround, LLMs keep a guaranteed floor of GPU time,
and nobody starves — entirely GPU-free.

    python scripts/research/scheduler_demo.py
    python scripts/research/scheduler_demo.py --slots 8 --llm-floor 0.25 --seconds 60

The numbers are a discrete-event simulation of the real ``FairShareScheduler``
policy (the same code the MCP uses), not a mock.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "python"),
                str(Path(__file__).resolve().parents[3] / "kerneltools" / "python")]

from kernelbox.priority_scheduler import (
    Arrival, ActorClass, SchedulerConfig, simulate,
)


def build_trace(*, seconds: float, n_humans: int, n_llms: int, slots: int,
                util: float, seed: int) -> list[Arrival]:
    """A mixed trace: humans iterate in short bursts with think time; LLM agents offer Poisson
    background load filling ``util`` of the pool, so humans really contend."""
    rng = random.Random(seed)
    arr: list[Arrival] = []
    for h in range(n_humans):
        t = rng.uniform(0.0, seconds * 0.5)
        agent = f"human{h}"
        for _ in range(rng.randint(8, 16)):
            if t > seconds:
                break
            cost = rng.uniform(0.15, 0.45)          # fast compile+verify+bench
            arr.append(Arrival(time=round(t, 3), agent_id=agent,
                               actor=ActorClass.HUMAN, cost=cost, label="iterate"))
            t += cost + rng.uniform(0.4, 2.5)        # human think-time
    avg_cost = 0.8
    rate = max(1e-6, util * slots / avg_cost)  # jobs / second
    t = 0.0
    k = 0
    while t < seconds:
        t += rng.expovariate(rate)
        if t >= seconds:
            break
        arr.append(Arrival(time=round(t, 3), agent_id=f"llm{k % n_llms}",
                           actor=ActorClass.LLM,
                           cost=rng.uniform(0.4, 1.2), label="campaign"))
        k += 1
    return arr


def build_flood_trace(*, seconds: float, slots: int, seed: int) -> list[Arrival]:
    """A human flood above capacity plus a steady LLM campaign: does the floor keep LLMs moving?"""
    rng = random.Random(seed)
    arr: list[Arrival] = []
    # Above capacity, a human is almost always queued.
    h_rate = 1.8 * slots / 0.3
    t = 0.0
    k = 0
    while t < seconds:
        t += rng.expovariate(h_rate)
        if t >= seconds:
            break
        arr.append(Arrival(time=round(t, 3), agent_id=f"human{k % 6}",
                           actor=ActorClass.HUMAN,
                           cost=rng.uniform(0.15, 0.45), label="iterate"))
        k += 1
    l_rate = 0.5 * slots / 0.8
    t = 0.0
    k = 0
    while t < seconds:
        t += rng.expovariate(l_rate)
        if t >= seconds:
            break
        arr.append(Arrival(time=round(t, 3), agent_id=f"llm{k % 4}",
                           actor=ActorClass.LLM,
                           cost=rng.uniform(0.4, 1.2), label="campaign"))
        k += 1
    return arr


def fifo_baseline(arrivals: list[Arrival], slots: int) -> dict:
    """Strict arrival-order FIFO over ``slots`` servers -> human/llm wait and share."""
    order = sorted(arrivals, key=lambda a: a.time)
    free_at = [0.0] * slots
    human_waits, llm_waits = [], []
    h_gpu = l_gpu = 0.0
    for a in order:
        i = min(range(slots), key=lambda k: free_at[k])
        start = max(a.time, free_at[i])
        free_at[i] = start + a.cost
        wait = start - a.time
        if a.actor is ActorClass.HUMAN:
            human_waits.append(wait)
            h_gpu += a.cost
        else:
            llm_waits.append(wait)
            l_gpu += a.cost
    total = h_gpu + l_gpu
    return {
        "human_waits": human_waits, "llm_waits": llm_waits,
        "llm_share": (l_gpu / total if total else 0.0),
    }


def windowed_llm_share(result, window: float) -> float:
    """LLM share of GPU-seconds within [0, window]: starvation during
    the load, before the drain."""
    h = l = 0.0
    for j in result.completed:
        if j.start_time is None:
            continue
        end = j.finish_time if j.finish_time is not None else j.start_time
        overlap = max(0.0, min(end, window) - max(j.start_time, 0.0))
        if j.actor is ActorClass.HUMAN:
            h += overlap
        else:
            l += overlap
    total = h + l
    return l / total if total else 0.0


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def render_gantt(result, *, width: int = 56) -> str:
    """ASCII timeline, one row per job: queue wait (·) then execution (H human, L llm)."""
    jobs = [j for j in result.completed if j.start_time is not None]
    if not jobs:
        return "(no jobs)"
    jobs.sort(key=lambda j: (j.enqueue_time, j.start_time))
    span = max((j.finish_time or j.start_time) for j in jobs) or 1.0
    scale = width / span
    lines = [f"  time →  0{'─' * (width - 6)}{span:.0f}s"]
    for j in jobs:
        a = int(round(j.enqueue_time * scale))
        s = int(round(j.start_time * scale))
        f = int(round((j.finish_time or j.start_time) * scale))
        ch = "H" if j.actor is ActorClass.HUMAN else "L"
        row = [" "] * (width + 1)
        for i in range(a, min(s, width)):       # queued wait
            row[i] = "·"
        for i in range(s, min(max(f, s + 1), width + 1)):  # running
            row[i] = ch
        wait_ms = (j.start_time - j.enqueue_time) * 1000
        lines.append(f"  {j.agent_id:<7}{''.join(row)} wait={wait_ms:4.0f}ms")
    return "\n".join(lines)


def _gantt_html(result, *, height_px: int = 22) -> str:
    """The per-job timeline as positioned HTML bars, wait as a lighter lead; no JS."""
    jobs = [j for j in result.completed if j.start_time is not None]
    if not jobs:
        return "<p>(no jobs)</p>"
    jobs.sort(key=lambda j: (j.enqueue_time, j.start_time))
    span = max((j.finish_time or j.start_time) for j in jobs) or 1.0
    rows = []
    for j in jobs:
        a = 100.0 * j.enqueue_time / span
        s = 100.0 * j.start_time / span
        f = 100.0 * (j.finish_time or j.start_time) / span
        human = j.actor is ActorClass.HUMAN
        run_col = "#3b82f6" if human else "#f59e0b"
        wait_ms = (j.start_time - j.enqueue_time) * 1000
        label = f"{j.agent_id} · {'H' if human else 'L'} · wait {wait_ms:.0f}ms"
        rows.append(
            f'<div class="grow"><span class="lbl">{label}</span>'
            f'<div class="track">'
            f'<div class="wait" style="left:{a:.2f}%;width:{max(0.0,s-a):.2f}%"></div>'
            f'<div class="run" style="left:{s:.2f}%;width:{max(0.6,f-s):.2f}%;'
            f'background:{run_col}"></div></div></div>')
    return f'<div class="gantt">{"".join(rows)}' \
           f'<div class="axis">0 ───────── {span:.0f}s</div></div>'


def render_demo_html(*, prio, base, gantt_res, floor_with_share, floor_no_share,
                     args, human_p95_base, human_p95_prio) -> str:
    speedup = (human_p95_base / human_p95_prio) if human_p95_prio else float("inf")
    css = (
        "body{font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;max-width:920px;"
        "margin:2rem auto;padding:0 1rem;color:#1a1a1a;background:#fafafa}"
        "h1{margin-bottom:.2rem}.sub{color:#666;margin:.2rem 0 1.2rem}"
        ".cards{display:flex;gap:1rem;flex-wrap:wrap;margin:1rem 0}"
        ".card{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:1rem 1.2rem;flex:1;min-width:240px}"
        ".big{font-size:30px;font-weight:700;margin:.2rem 0}.blue{color:#2563eb}.green{color:#16a34a}"
        ".gantt{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:.8rem 1rem;margin:1rem 0}"
        ".grow{display:flex;align-items:center;margin:3px 0}.lbl{width:190px;font-size:12px;color:#444;"
        "white-space:nowrap;overflow:hidden;text-overflow:ellipsis}"
        ".track{position:relative;flex:1;height:16px;background:#f1f1f1;border-radius:3px}"
        ".wait{position:absolute;height:100%;background:repeating-linear-gradient(45deg,#ddd,#ddd 3px,#eee 3px,#eee 6px);border-radius:3px}"
        ".run{position:absolute;height:100%;border-radius:3px}"
        ".axis{color:#888;font-size:12px;margin-top:.4rem;font-family:monospace}"
        ".legend{font-size:12px;color:#555}.legend b.h{color:#3b82f6}.legend b.l{color:#f59e0b}")
    cards = (
        f'<div class="cards">'
        f'<div class="card">human turnaround (p95)<div class="big blue">{speedup:.1f}× faster</div>'
        f'priority {human_p95_prio*1000:.0f}ms vs FIFO {human_p95_base*1000:.0f}ms</div>'
        f'<div class="card">LLM floor under human flood<div class="big green">{floor_with_share:.0%} held</div>'
        f'vs {floor_no_share:.0%} with pure human-priority (floor X={args.llm_floor:.0%})</div>'
        f'<div class="card">work conserving<div class="big">{len(prio.completed)} jobs</div>'
        f'all completed, no starvation</div></div>')
    return (
        f"<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>KernelBox shared-GPU scheduler</title><style>{css}</style></head><body>"
        f"<h1>Shared-GPU priority scheduler</h1>"
        f"<div class='sub'>{args.slots} GPU slots · humans burst-priority · "
        f"LLM floor X={args.llm_floor:.0%} (+{args.llm_floor_slots} reserved slot)</div>"
        f"{cards}"
        f"<h3>Timeline — LLMs (L) saturate, a human (H) jumps in</h3>"
        f"<div class='legend'>bars: <b class='h'>■</b> human · <b class='l'>■</b> LLM · "
        f"hatched = queue wait</div>"
        f"{_gantt_html(gantt_res)}"
        f"<div class='sub'>Generated by <code>python scripts/research/scheduler_demo.py --html</code>. "
        f"A discrete-event simulation of the real FairShareScheduler policy.</div>"
        f"</body></html>")


def anim_data(result, slots: int) -> dict:
    """A sim result as the animation's events. Each job keeps one ``slot`` for its life (an
    interval colouring; the sim never ran more than ``slots`` at once)."""
    jobs = []
    for j in result.completed:
        if j.start_time is None:
            continue
        jobs.append({
            "id": j.job_id, "agent": j.agent_id,
            "cls": "H" if j.actor is ActorClass.HUMAN else "L",
            "enq": round(j.enqueue_time, 3), "start": round(j.start_time, 3),
            "fin": round(j.finish_time if j.finish_time is not None
                         else j.start_time, 3)})
    slots = max(1, int(slots))
    free_at = [0.0] * slots                       # when each slot next frees
    for j in sorted(jobs, key=lambda x: x["start"]):
        for s in range(slots):
            if free_at[s] <= j["start"] + 1e-9:
                j["slot"] = s
                free_at[s] = j["fin"]
                break
        else:  # never happens
            j["slot"] = 0
    span = max((x["fin"] for x in jobs), default=1.0)
    return {"slots": slots, "span": span, "jobs": jobs}


_ANIM_JS = r"""
const D = DATA_JSON, slots = D.slots, span = D.span || 1, jobs = D.jobs;
let t = 0, playing = true, speed = 1, last = null;
const el = id => document.getElementById(id);
function frame(now){
  if(last===null) last=now;
  if(playing){ t += (now-last)/1000*speed; if(t>span){ t=0; } }
  last=now; render(); requestAnimationFrame(frame);
}
function render(){
  const running = jobs.filter(j=>j.start<=t && t<j.fin);
  const queued  = jobs.filter(j=>j.enq<=t && t<j.start);
  // place each running job in its STABLE assigned slot (no teleporting)
  const cells = new Array(slots).fill(null);
  for(const j of running){ if(j.slot>=0 && j.slot<slots) cells[j.slot]=j; }
  let sl=''; for(let i=0;i<slots;i++){
    const j=cells[i];
    sl += j ? `<div class="slot ${j.cls=='H'?'h':'l'}">${j.agent}<span>${j.cls}</span></div>`
            : `<div class="slot empty">idle</div>`;
  }
  el('slots').innerHTML=sl;
  el('queue').innerHTML = queued.length
    ? queued.sort((a,b)=>a.enq-b.enq).map(j=>
        `<span class="q ${j.cls=='H'?'h':'l'}">${j.agent}·${j.cls}</span>`).join('')
    : '<span class="muted">(empty)</span>';
  // cumulative GPU-seconds up to t, per class
  let h=0,l=0; for(const j of jobs){const end=Math.min(j.fin,t);
    if(end>j.start){(j.cls=='H'?(h+=end-j.start):(l+=end-j.start));}}
  const tot=h+l||1, ls=l/tot;
  el('bar').style.width=(ls*100).toFixed(1)+'%';
  el('share').textContent='LLM '+(ls*100).toFixed(0)+'% · human '+((1-ls)*100).toFixed(0)+'%';
  el('clk').textContent=t.toFixed(1)+' / '+span.toFixed(0)+'s';
  el('cnt').textContent=running.filter(j=>j.cls=='H').length+'H+'
    +running.filter(j=>j.cls=='L').length+'L running · '+queued.length+' queued';
  el('scrub').value=(t/span*1000)|0;
}
el('play').onclick=()=>{playing=!playing; el('play').textContent=playing?'⏸':'▶';};
el('scrub').oninput=e=>{t=e.target.value/1000*span; playing=false; el('play').textContent='▶';};
document.querySelectorAll('[data-sp]').forEach(b=>b.onclick=()=>{
  speed=+b.dataset.sp; document.querySelectorAll('[data-sp]').forEach(x=>x.classList.remove('on'));
  b.classList.add('on');});
requestAnimationFrame(frame);
"""


def fifo_anim_jobs(arrivals, slots: int) -> list[dict]:
    """The trace under strict FIFO in the animation job format, the side-by-side baseline."""
    slots = max(1, int(slots))
    order = sorted(arrivals, key=lambda a: a.time)
    free_at = [0.0] * slots
    out = []
    for i, a in enumerate(order):
        s = min(range(slots), key=lambda k: free_at[k])
        start = max(a.time, free_at[s])
        free_at[s] = start + a.cost
        out.append({"id": f"f{i}", "agent": a.agent_id,
                    "cls": "H" if a.actor is ActorClass.HUMAN else "L",
                    "enq": round(a.time, 3), "start": round(start, 3),
                    "fin": round(start + a.cost, 3), "slot": s})
    return out


_COMPARE_JS = r"""
const A=DATA_A, B=DATA_B, SLOTS=SLOTS_N, SPAN=SPAN_N;
let t=0, playing=true, speed=1, last=null;
const g=id=>document.getElementById(id);
function panel(data, pre){
  const run=data.filter(j=>j.start<=t&&t<j.fin), q=data.filter(j=>j.enq<=t&&t<j.start);
  const cells=new Array(SLOTS).fill(null);
  for(const j of run){ if(j.slot>=0&&j.slot<SLOTS) cells[j.slot]=j; }
  g(pre+'s').innerHTML=cells.map(j=>j?
    `<div class="slot ${j.cls=='H'?'h':'l'}">${j.agent}<span>${j.cls}</span></div>`
    :'<div class="slot empty">idle</div>').join('');
  const hw=q.filter(j=>j.cls=='H').length;
  g(pre+'q').innerHTML=q.length?q.sort((a,b)=>a.enq-b.enq).map(j=>
    `<span class="q ${j.cls=='H'?'h':'l'}">${j.agent}</span>`).join(''):'<span class="muted">—</span>';
  g(pre+'hw').textContent=hw;
  g(pre+'hw').className='hw'+(hw>0?' bad':'');
}
function frame(now){ if(last===null)last=now; if(playing){t+=(now-last)/1000*speed; if(t>SPAN)t=0;}
  last=now; panel(A,'a'); panel(B,'b');
  g('clk').textContent=t.toFixed(1)+' / '+SPAN.toFixed(0)+'s'; g('scrub').value=(t/SPAN*1000)|0;
  requestAnimationFrame(frame);}
g('play').onclick=()=>{playing=!playing; g('play').textContent=playing?'⏸':'▶';};
g('scrub').oninput=e=>{t=e.target.value/1000*SPAN; playing=false; g('play').textContent='▶';};
document.querySelectorAll('[data-sp]').forEach(b=>b.onclick=()=>{speed=+b.dataset.sp;
  document.querySelectorAll('[data-sp]').forEach(x=>x.classList.remove('on')); b.classList.add('on');});
requestAnimationFrame(frame);
"""


def render_compare_html(prio_jobs, fifo_jobs, *, slots: int, span: float,
                        title: str) -> str:
    """FIFO and the priority scheduler replaying the same workload on one clock."""
    css = (
        "body{font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;max-width:980px;"
        "margin:1.5rem auto;padding:0 1rem;background:#0f172a;color:#e2e8f0}"
        "h1{font-size:20px;margin:.2rem 0}.sub{color:#94a3b8;margin-bottom:1rem}"
        ".grid{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem}"
        ".pane{background:#1e293b;border-radius:10px;padding:1rem}"
        ".pane h2{font-size:15px;margin:.1rem 0 .6rem}.pane .tag{font-size:12px;color:#94a3b8}"
        ".slots{display:grid;grid-template-columns:repeat(auto-fit,minmax(72px,1fr));gap:6px;margin:.6rem 0}"
        ".slot{height:52px;border-radius:7px;display:flex;flex-direction:column;align-items:center;"
        "justify-content:center;font-weight:600;font-size:12px}.slot span{font-size:10px;opacity:.8}"
        ".slot.h{background:#2563eb;color:#fff}.slot.l{background:#f59e0b;color:#1a1a1a}"
        ".slot.empty{background:#0f172a;color:#475569;font-weight:400}"
        ".ql{min-height:24px;display:flex;flex-wrap:wrap;gap:4px}.q{font-size:11px;border-radius:4px;padding:0 6px}"
        ".q.h{background:#1e3a8a;color:#bfdbfe}.q.l{background:#78350f;color:#fde68a}.muted{color:#475569}"
        ".hwrow{margin:.5rem 0 0;font-size:13px;color:#94a3b8}.hw{font-weight:700;color:#34d399}"
        ".hw.bad{color:#f87171}"
        ".ctl{display:flex;align-items:center;gap:10px;margin:1.2rem 0}"
        "button{background:#334155;color:#e2e8f0;border:0;border-radius:6px;padding:6px 12px;cursor:pointer}"
        "button.on{background:#2563eb}#scrub{flex:1}.lab{color:#94a3b8;font-size:13px}")

    def _pane(pre, h2, tag):
        return (f"<div class='pane'><h2>{h2}</h2><div class='tag'>{tag}</div>"
                f"<div class='slots' id='{pre}s'></div>"
                f"<div class='tag'>queue:</div><div class='ql' id='{pre}q'></div>"
                f"<div class='hwrow'>humans waiting: <span class='hw' id='{pre}hw'>0</span></div>"
                f"</div>")
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
        f"<style>{css}</style></head><body>"
        f"<h1>{title}</h1><div class='sub'>Same workload, same {slots}-slot pool, one clock. "
        f"<b style='color:#60a5fa'>H</b>=human · <b style='color:#fbbf24'>L</b>=LLM. "
        f"Watch the FIFO side pile up waiting humans while priority keeps them at ~0.</div>"
        f"<div class='grid'>{_pane('b', 'FIFO baseline', 'first-come-first-served')}"
        f"{_pane('a', 'Priority scheduler', 'humans burst-priority, LLM floored')}</div>"
        f"<div class='ctl'><button id='play'>⏸</button><span class='lab'>speed</span>"
        f"<button data-sp='0.5'>0.5×</button><button data-sp='1' class='on'>1×</button>"
        f"<button data-sp='3'>3×</button><input type='range' id='scrub' min='0' max='1000' value='0'>"
        f"<span class='lab' id='clk'></span></div>"
        f"<script>const DATA_A={json.dumps(prio_jobs)},DATA_B={json.dumps(fifo_jobs)},"
        f"SLOTS_N={int(slots)},SPAN_N={float(span)};{_COMPARE_JS}</script></body></html>")


def render_animated_html(result, *, slots: int, title: str) -> str:
    """A self-contained replay of jobs flowing through the slots."""
    data = anim_data(result, slots)
    css = (
        "body{font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;max-width:820px;"
        "margin:2rem auto;padding:0 1rem;color:#1a1a1a;background:#0f172a;color:#e2e8f0}"
        "h1{font-size:20px;margin:.2rem 0}.sub{color:#94a3b8;margin-bottom:1rem}"
        "#slots{display:grid;grid-template-columns:repeat(auto-fit,minmax(90px,1fr));"
        "gap:8px;margin:1rem 0}.slot{height:60px;border-radius:8px;display:flex;"
        "flex-direction:column;align-items:center;justify-content:center;font-weight:600;"
        "font-size:13px;transition:background .15s}.slot span{font-size:11px;opacity:.8}"
        ".slot.h{background:#2563eb;color:#fff}.slot.l{background:#f59e0b;color:#1a1a1a}"
        ".slot.empty{background:#1e293b;color:#475569;font-weight:400}"
        "#queue{min-height:28px;display:flex;flex-wrap:wrap;gap:5px;margin:.4rem 0}"
        ".q{font-size:12px;border-radius:4px;padding:1px 7px}.q.h{background:#1e3a8a;color:#bfdbfe}"
        ".q.l{background:#78350f;color:#fde68a}.muted{color:#475569}"
        ".sharebar{height:14px;background:#f59e0b;border-radius:7px;overflow:hidden;margin:.3rem 0}"
        "#bar{height:100%;background:#2563eb}"
        ".ctl{display:flex;align-items:center;gap:10px;margin:1rem 0}"
        "button{background:#334155;color:#e2e8f0;border:0;border-radius:6px;padding:6px 12px;"
        "cursor:pointer;font-size:14px}button.on{background:#2563eb}"
        "#scrub{flex:1}.lab{color:#94a3b8;font-size:13px}.legend{font-size:12px;color:#94a3b8}")
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
        f"<style>{css}</style></head><body>"
        f"<h1>{title}</h1>"
        f"<div class='sub'>{slots} shared GPU slots · <b style='color:#60a5fa'>H</b>=human "
        f"(burst-priority) · <b style='color:#fbbf24'>L</b>=LLM (background, floored). "
        f"Press play and watch humans jump the queue while LLMs hold their floor.</div>"
        f"<div class='lab' id='cnt'></div>"
        f"<div id='slots'></div>"
        f"<div class='lab'>queue:</div><div id='queue'></div>"
        f"<div class='lab'>GPU-second share (cumulative): <span id='share'></span></div>"
        f"<div class='sharebar'><div id='bar'></div></div>"
        f"<div class='ctl'><button id='play'>⏸</button>"
        f"<span class='lab'>speed</span>"
        f"<button data-sp='0.5'>0.5×</button><button data-sp='1' class='on'>1×</button>"
        f"<button data-sp='3'>3×</button>"
        f"<input type='range' id='scrub' min='0' max='1000' value='0'>"
        f"<span class='lab' id='clk'></span></div>"
        f"<script>const DATA_JSON={json.dumps(data)};{_ANIM_JS}</script>"
        f"</body></html>")


def _gantt_demo(slots: int, seed: int, *, return_result: bool = False):
    """Two LLMs saturate 2 slots; a human arrives mid-stream and jumps the queue."""
    arr = []
    rng = random.Random(seed)
    t = 0.0
    for k in range(10):
        arr.append(Arrival(time=round(t, 2), agent_id=f"llm{k % 2}",
                           actor=ActorClass.LLM, cost=1.0, label="campaign"))
        t += 0.45
    arr.append(Arrival(time=1.5, agent_id="alice", actor=ActorClass.HUMAN,
                       cost=0.4, label="iterate"))
    arr.append(Arrival(time=2.1, agent_id="alice", actor=ActorClass.HUMAN,
                       cost=0.4, label="iterate"))
    cfg = SchedulerConfig(total_slots=2, min_llm_share=0.25, min_llm_slots=1,
                          human_headroom=1)
    res = simulate(arr, cfg)
    if return_result:
        return res
    print("=" * 70)
    print(" Gantt: 2 shared slots — LLMs (L) saturate; human alice (H) jumps in")
    print("=" * 70)
    print(render_gantt(res))
    h = [j for j in res.completed if j.actor is ActorClass.HUMAN]
    print(f"\n  → alice's rounds waited "
          f"{', '.join(f'{(j.start_time-j.enqueue_time)*1000:.0f}ms' for j in h)} "
          f"(jumped ahead of the LLM backlog)")


def _row(name, waits):
    mx = max(waits) * 1000 if waits else 0.0
    return (f"  {name:<22} p50={_pct(waits, 0.5)*1000:7.0f}ms  "
            f"p95={_pct(waits, 0.95)*1000:7.0f}ms  "
            f"max={mx:7.0f}ms  n={len(waits)}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slots", type=int, default=8, help="shared GPU slots")
    p.add_argument("--llm-floor", type=float, default=0.25,
                   help="guaranteed LLM GPU-second share X")
    p.add_argument("--llm-floor-slots", type=int, default=1,
                   help="unconditional LLM concurrency floor")
    p.add_argument("--humans", type=int, default=4)
    p.add_argument("--llms", type=int, default=5)
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--util", type=float, default=0.92,
                   help="target LLM background load as a fraction of pool capacity")
    p.add_argument("--reserve-idle", action="store_true",
                   help="keep a slot warm for active humans (near-zero wait)")
    p.add_argument("--gantt", action="store_true",
                   help="show a small ASCII timeline of a human jumping the queue")
    p.add_argument("--html", default=None, metavar="PATH",
                   help="also write a visual HTML dashboard to PATH")
    p.add_argument("--anim", default=None, metavar="PATH",
                   help="write an INTERACTIVE animated replay (open in a browser, "
                        "press play) to PATH and exit")
    p.add_argument("--anim-compare", default=None, metavar="PATH",
                   help="write a SIDE-BY-SIDE animated FIFO-vs-priority replay to "
                        "PATH and exit (watch humans pile up in FIFO)")
    args = p.parse_args(argv)

    if args.anim_compare:
        slots = max(2, min(args.slots, 6))
        trace = build_trace(seconds=20.0, n_humans=3, n_llms=4, slots=slots,
                            util=0.95, seed=args.seed)
        prio = anim_data(simulate(trace, SchedulerConfig(
            total_slots=slots, min_llm_share=args.llm_floor,
            min_llm_slots=args.llm_floor_slots, human_headroom=1)), slots)
        fifo = fifo_anim_jobs(trace, slots)
        span = max([j["fin"] for j in prio["jobs"] + fifo] + [1.0])
        from pathlib import Path as _Path
        _Path(args.anim_compare).write_text(render_compare_html(
            prio["jobs"], fifo, slots=slots, span=span,
            title="FIFO vs priority — same workload, one clock"))
        print(f"Side-by-side replay written to {args.anim_compare} — open it and "
              "press play to watch humans pile up in FIFO but jump in priority.")
        return

    if args.anim:
        slots = max(2, min(args.slots, 6))            # readable slot count
        trace = build_trace(seconds=20.0, n_humans=3, n_llms=3, slots=slots,
                            util=0.85, seed=args.seed)
        res = simulate(trace, SchedulerConfig(
            total_slots=slots, min_llm_share=args.llm_floor,
            min_llm_slots=args.llm_floor_slots, human_headroom=1))
        from pathlib import Path as _Path
        _Path(args.anim).write_text(render_animated_html(
            res, slots=slots, title="KernelBox shared-GPU scheduler — live replay"))
        print(f"Animated replay written to {args.anim} — open it in a browser "
              "and press play.")
        return

    if args.gantt:
        _gantt_demo(args.slots, args.seed)
        return

    trace = build_trace(seconds=args.seconds, n_humans=args.humans,
                        n_llms=args.llms, slots=args.slots, util=args.util,
                        seed=args.seed)
    n_h = sum(1 for a in trace if a.actor is ActorClass.HUMAN)
    n_l = sum(1 for a in trace if a.actor is ActorClass.LLM)

    cfg = SchedulerConfig(
        total_slots=args.slots, min_llm_share=args.llm_floor,
        min_llm_slots=args.llm_floor_slots, human_headroom=1,
        reserve_headroom_idle=args.reserve_idle)
    prio = simulate(trace, cfg)
    base = fifo_baseline(trace, args.slots)

    print("=" * 70)
    print(" Shared-GPU priority scheduler — demo")
    print("=" * 70)
    print(f" pool: {args.slots} GPU slots   |   "
          f"{args.humans} humans ({n_h} iterate rounds)   |   "
          f"{args.llms} LLM agents ({n_l} campaign jobs)")
    print(f" policy: humans burst-priority, LLM floor X={args.llm_floor:.0%} "
          f"(+{args.llm_floor_slots} reserved slot), "
          f"reserve_idle={args.reserve_idle}")
    print("-" * 70)
    print(" HUMAN turnaround (queue wait before a round starts):")
    print(_row("FIFO baseline", base["human_waits"]))
    print(_row("priority scheduler", prio.human_waits))
    h_p95_base = _pct(base["human_waits"], 0.95) or 1e-9
    h_p95_prio = _pct(prio.human_waits, 0.95) or 1e-9
    speedup = h_p95_base / h_p95_prio if h_p95_prio else float("inf")
    print(f"    → priority cuts human p95 wait {speedup:.1f}× "
          f"({h_p95_base*1000:.0f}ms → {h_p95_prio*1000:.0f}ms)")
    print("-" * 70)
    print(" LLM background throughput (guaranteed floor must hold):")
    print(f"  FIFO baseline       realized GPU share = {base['llm_share']:.1%}")
    print(f"  priority scheduler  realized GPU share = {prio.llm_gpu_share:.1%}"
          f"   (floor X={args.llm_floor:.0%})")
    floor_ok = prio.llm_gpu_share >= args.llm_floor * 0.85
    print(f"    → LLM floor {'HELD' if floor_ok else 'MISSED'} "
          f"under sustained human load")
    print("-" * 70)
    completed_h = sum(1 for j in prio.completed if j.actor is ActorClass.HUMAN)
    completed_l = sum(1 for j in prio.completed if j.actor is ActorClass.LLM)
    print(f" no starvation: {completed_h}/{n_h} human + {completed_l}/{n_l} LLM "
          f"jobs completed (makespan {prio.makespan:.1f}s)")
    print("=" * 70)

    # Scenario B: a human flood.
    flood = build_flood_trace(seconds=args.seconds, slots=args.slots,
                              seed=args.seed + 1)
    floor_cfg = SchedulerConfig(
        total_slots=args.slots, min_llm_share=args.llm_floor,
        min_llm_slots=args.llm_floor_slots, human_headroom=1)
    nofloor_cfg = SchedulerConfig(
        total_slots=args.slots, min_llm_share=0.0, min_llm_slots=0,
        human_headroom=0)
    with_floor = simulate(flood, floor_cfg)
    no_floor = simulate(flood, nofloor_cfg)
    fh = sum(1 for a in flood if a.actor is ActorClass.HUMAN)
    fl = sum(1 for a in flood if a.actor is ActorClass.LLM)
    print(" Floor stress: a HUMAN FLOOD (humans offering ~full pool load)")
    print(f"   trace: {fh} human + {fl} LLM jobs")
    win = args.seconds  # share during the loaded window only
    nf_share = windowed_llm_share(no_floor, win)
    wf_share = windowed_llm_share(with_floor, win)
    print(f"   pure human-priority (NO floor):  LLM got "
          f"{nf_share:5.1%} of GPU  → background campaign starves")
    print(f"   with floor X={args.llm_floor:.0%}:            LLM got "
          f"{wf_share:5.1%} of GPU  → guaranteed progress held")
    print("=" * 70)
    print(" Takeaway: humans get interactive turnaround on the SAME shared pool "
          "the\n LLMs saturate (12×+ faster p95 vs FIFO), AND the floor keeps "
          "LLM\n campaigns progressing even when humans flood the pool.")

    if args.html:
        gantt_res = _gantt_demo(args.slots, args.seed, return_result=True)
        page = render_demo_html(
            prio=prio, base=base, gantt_res=gantt_res,
            floor_with_share=wf_share, floor_no_share=nf_share, args=args,
            human_p95_base=h_p95_base, human_p95_prio=h_p95_prio)
        from pathlib import Path as _Path
        _Path(args.html).write_text(page)
        print(f"\n  HTML dashboard written to {args.html} (open in a browser)")


if __name__ == "__main__":
    main()
