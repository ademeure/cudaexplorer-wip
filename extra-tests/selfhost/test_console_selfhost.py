"""The owner console as a self-hosted door serves it (selfhost/kernelgod.py:Supervisor.hooks):
its status names no Modal settings, and its People card removes a person's workspace."""
import json
import subprocess

import shutil
from pathlib import Path

import pytest

CONSOLE = Path(__file__).resolve().parents[2] / "studio/cloud/console.html"
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="needs node to run the page's script")

# A stand-in for the browser: every element the page asks for, a storage that keeps nothing, and a fetch that the
# test replaces below.
HARNESS = r"""
const els = {};
function mk(id) { return {id, value: "", textContent: "", hidden: false, disabled: false, checked: false,
  className: "", dataset: {}, kids: [], append(...xs) { this.kids.push(...xs); }}; }
globalThis.document = {getElementById: id => els[id] || (els[id] = mk(id)), querySelector: () => null,
  querySelectorAll: () => [], createElement: () => mk("")};
const noStore = {getItem: () => null, setItem() {}, removeItem() {}};
globalThis.localStorage = noStore; globalThis.sessionStorage = noStore;
globalThis.location = {origin: "https://x"}; globalThis.window = {open() {}};
const calls = [];
globalThis.fetch = async (url, opts) => { calls.push({url, opts});
  return {status: 200, ok: true, text: async () => JSON.stringify(REPLY)}; };
"""


def _script() -> str:
    src = CONSOLE.read_text()
    return src[src.index("<script>") + len("<script>"):src.index("</script>")]

# Served at /_kg/console: the CSRF meta tag is there, so the page connects on load. Each fetch
# answers from ROUTES by path, and a path's last reply repeats; a reply with "ok": false is a 409.
SERVED = r"""
document.querySelector = s => s === 'meta[name="kg-csrf"]' ? {content: "ab12"} : null;
window.confirm = () => true;
const plist = mk("plist");
Object.defineProperty(plist, "textContent", {get() { return ""; }, set(_) { this.kids = []; }});
els.plist = plist;
const seen = [], inits = [];
globalThis.fetch = async (url, opts) => {
  const path = url.slice(location.origin.length), q = ROUTES[path];
  seen.push({path, people_msg: $("m-people").textContent});
  inits.push({path, method: opts.method || "GET", mode: opts.mode, referrer: opts.referrerPolicy || null,
              credentials: opts.credentials, csrf: opts.headers["X-KG-CSRF"] || null});
  const body = q.length > 1 ? q.shift() : q[0];
  if (body.lost) throw new TypeError(body.lost);   // the request went out, and its answer was lost
  const status = body.ok === false ? 409 : 200;   // a refusal answers as the door does
  return {status, ok: status === 200, headers: {get: () => null}, text: async () => JSON.stringify(body)};
};
"""

PROBE = r"""
(async () => {
  const settle = async () => { for (let i = 0; i < 50; i++) await new Promise(r => setTimeout(r, 0)); };
  await settle();
  const rows = () => plist.kids.map(tr => tr.kids.slice(0, 4).map(td => td.textContent));
  const out = {mcp: $("mcpcmd").textContent, title_rows: $("dl").kids.length,
               hidden: Object.fromEntries(["settings", "state", "done", "mcp", "people"].map(id => [id, $(id).hidden])),
               rows: rows()};
  if (ACT) {
    // a link for a new person (no link names a person who exists); the door's reply names whom it made
    await mintLink({served: true}, {label: "Ann"});
    await (ACT === "forget" ? forgetPerson : removeWorkspace)({served: true}, {id: "p1", label: "Ann"});
    out.after = {rows: rows(), msg: $("m-people").textContent, link_hidden: $("plink").hidden};
  }
  out.seen = seen;
  process.stdout.write(JSON.stringify(out));
})().catch(e => { process.stderr.write(String(e.stack)); process.exit(1); });
"""

# Every call the console makes that changes something, each through the page's own function or button handler, as
# the owner's click runs it; then the init of every fetch the page made.
EVERY_POST = r"""
(async () => {
  const settle = async () => { for (let i = 0; i < 50; i++) await new Promise(r => setTimeout(r, 0)); };
  await settle();
  await mintLink(cfg(), {label: "Ann"});
  await removeWorkspace(cfg(), {id: "p1", label: "Ann"});
  await forgetPerson(cfg(), {id: "p1", label: "Ann"});
  await saveSettings();
  await $("b-pretention").onclick();
  await release("studio");
  $("delconfirm").value = "delete the saved copy";
  await $("b-delete").onclick();
  process.stdout.write(JSON.stringify(inits));
})().catch(e => { process.stderr.write(String(e.stack)); process.exit(1); });
"""

ANN = {"id": "p1", "label": "Ann", "created": 1}


def _run(routes, act=None, link_for="p1", probe=PROBE, login=None):
    login = login or [{"code": "c1", "person": {"id": link_for}, "expires_s": 600}]
    routes = dict(routes, **{"/_kg/api/login-code": login})
    js = (f"const ROUTES = {json.dumps(routes)}, REPLY = {{}}, ACT = {json.dumps(act)};\n"
          + HARNESS + SERVED + _script() + probe)
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout)


def _people(usage):
    ws = {"person": "p1", "usage_bytes": usage, "last_activity": 1.7e9} if usage is not None else None
    return {"people": [dict(ANN, workspace=ws)], "retention": {"ttl_hours": 24, "max_mib": 2048}}


SELFHOST = {"children": {"serve": {"up": True, "starts": 1}, "viewer": {"up": True, "starts": 1}}}


@needs_node
def test_a_self_hosted_door_shows_its_own_mcp_address_and_no_modal_cards():
    got = _run({"/_kg/api/status": [SELFHOST], "/_kg/api/people": [_people(34 << 20)]})
    assert got["mcp"] == "https://x/mcp"
    assert got["hidden"] == {"settings": True, "state": True, "done": True, "mcp": False, "people": False}
    assert got["rows"] == [["p1", "Ann", got["rows"][0][2], "34.0 MiB"]]


@needs_node
def test_a_modal_deployment_still_shows_its_settings_and_status():
    st = {"settings": {"warm_minutes": 5, "kbox_router_idle_min": 5}, "settings_rev": 1,
          "container": {"web_function": "Web", "boot": {}}, "volume": {}}
    got = _run({"/_kg/api/status": [st], "/_kg/api/people": [_people(None)]})
    assert got["mcp"] == "https://x/mcp"
    assert got["hidden"] == {"settings": False, "state": False, "done": False, "mcp": False, "people": False}
    assert got["title_rows"] > 0


@needs_node
def test_remove_workspace_says_so_first_then_reloads_the_table_and_keeps_the_link():
    # removing a workspace revokes no code, so the link on show, even their own, still works
    got = _run({"/_kg/api/status": [SELFHOST], "/_kg/api/people": [_people(34 << 20), _people(None)],
                "/_kg/api/person-remove-workspace": [{"ok": True, "removed": "p1"}]}, act="remove")
    assert got["rows"][0][3] == "34.0 MiB"
    remove = [s for s in got["seen"] if s["path"] == "/_kg/api/person-remove-workspace"]
    assert remove == [{"path": "/_kg/api/person-remove-workspace",
                       "people_msg": "Removing the workspace of p1 (Ann)…"}]
    assert [s["path"] for s in got["seen"]][-1] == "/_kg/api/people"
    assert got["after"] == {"rows": [["p1", "Ann", "No workspace", "—"]],
                            "msg": "Removed the workspace of p1.", "link_hidden": False}


@needs_node
@pytest.mark.parametrize("link_for, hidden", [("p1", True), ("p2", False)])
def test_forget_says_so_first_and_hides_only_the_link_it_ends(link_for, hidden):
    got = _run({"/_kg/api/status": [SELFHOST], "/_kg/api/people": [_people(34 << 20), {"people": []}],
                "/_kg/api/person-forget": [{"ok": True, "workspace": {"ok": True}}]}, act="forget",
               link_for=link_for)
    forget = [s for s in got["seen"] if s["path"] == "/_kg/api/person-forget"]
    assert forget == [{"path": "/_kg/api/person-forget", "people_msg": "Forgetting p1 (Ann)…"}]
    assert got["after"] == {"rows": [], "msg": "Forgot p1; they are signed out.", "link_hidden": hidden}


@needs_node
def test_a_refused_forget_keeps_their_link():
    routes = {"/_kg/api/status": [SELFHOST], "/_kg/api/people": [_people(34 << 20)],
              "/_kg/api/person-forget": [{"ok": False, "error": "agents a1 are owned by guest-p1"}]}
    got = _run(routes, act="forget")
    assert got["after"]["link_hidden"] is False
    assert got["after"]["msg"].startswith("Not forgotten: ")


@needs_node
def test_every_call_of_the_served_console_keeps_its_origin_under_no_referrer():
    """The door serves the console with Referrer-Policy: no-referrer, and refuses a POST whose Origin is not its own.
    Under that policy a fetch in any mode but "cors" sends "Origin: null" from Firefox and Safari (the Fetch spec's
    "append a request Origin header"), so every call the served page makes, each change above all, goes in cors mode,
    with the session cookie and the console's CSRF token. Each also sets the same-origin referrer policy, which keeps
    the Origin in any mode, as the door's other pages do."""
    status = {"settings": {"warm_minutes": 5, "nonpreemptible": False, "persist_mode": "essentials",
                           "persist_cap_mb": 1024, "kbox_router_idle_min": 5}, "settings_rev": 1,
              "container": {"web_function": "Web", "boot": {}}, "volume": {}}
    inits = _run({"/_kg/api/status": [status], "/_kg/api/people": [_people(34 << 20)],
                  "/_kg/api/person-remove-workspace": [{"ok": True, "removed": "p1"}],
                  "/_kg/api/person-forget": [{"ok": True, "workspace": {"ok": True}}],
                  "/_kg/api/settings": [status], "/_kg/api/person-retention": [{"ok": True}],
                  "/_kg/api/release": [{"ok": True}], "/_kg/api/delete-saved": [dict(status, deleted_files=2)]},
                 probe=EVERY_POST)
    changes = [i["path"] for i in inits if i["method"] != "GET"]
    assert changes == ["/_kg/api/login-code", "/_kg/api/person-remove-workspace", "/_kg/api/person-forget",
                       "/_kg/api/settings", "/_kg/api/person-retention", "/_kg/api/release",
                       "/_kg/api/delete-saved"]
    assert {i["method"] for i in inits} == {"GET", "POST"}
    lost = [i for i in inits if (i["mode"], i["referrer"], i["credentials"], i["csrf"])
            != ("cors", "same-origin", "same-origin", "ab12")]
    assert lost == [], "these calls would carry Origin: null from Firefox and Safari, or no session"


# Two links in a row through the page's own mintLink, then where the link box stands and what the card says.
TWO_LINKS = r"""
(async () => {
  const settle = async () => { for (let i = 0; i < 50; i++) await new Promise(r => setTimeout(r, 0)); };
  await settle();
  await mintLink({served: true}, {label: "Alice"});
  const first = {link: $("plink").textContent, hidden: $("plink").hidden};
  await mintLink({served: true}, {label: "Bob"});
  process.stdout.write(JSON.stringify({first, link: $("plink").textContent, hidden: $("plink").hidden,
    person: $("plink").dataset.person || null, msg: $("m-people").textContent,
    posts: seen.filter(s => s.path === "/_kg/api/login-code").length}));
})().catch(e => { process.stderr.write(String(e.stack)); process.exit(1); });
"""


@needs_node
def test_a_lost_answer_to_a_new_person_link_is_not_sent_again():
    """Each login-code POST with a label makes a new person, so a request whose answer is lost (the door may have
    made Bob already) is not retried: one click sends one POST, and the card says to reload before trying again."""
    alice = {"code": "c1", "person": {"id": "p1", "label": "Alice"}, "expires_s": 600}
    bob = {"code": "c2", "person": {"id": "p2", "label": "Bob"}, "expires_s": 600}
    got = _run({"/_kg/api/status": [SELFHOST], "/_kg/api/people": [_people(34 << 20)]}, probe=TWO_LINKS,
               login=[alice, {"lost": "Failed to fetch"}, bob])
    assert got["posts"] == 2, "the second click's POST went out more than once"
    assert got["msg"].startswith("No link: ") and "reload" in got["msg"]


@needs_node
def test_a_failed_link_hides_the_link_made_before_it():
    """After Alice's link, a refused request for Bob must not leave Alice's link on show, where it would pass for
    Bob's and sign him into Alice's workspace."""
    alice = {"code": "c1", "person": {"id": "p1", "label": "Alice"}, "expires_s": 600}
    got = _run({"/_kg/api/status": [SELFHOST], "/_kg/api/people": [_people(34 << 20)]}, probe=TWO_LINKS,
               login=[alice, {"ok": False, "error": "too many people"}])
    assert got["first"] == {"link": "https://x/_kg/login#code=c1", "hidden": False}
    assert got["msg"] == "No link: too many people"
    assert (got["hidden"], got["link"], got["person"]) == (True, "", None)


ISOLATION_PROBE = PROBE.replace('["settings", "state", "done", "mcp", "people"]', '["people", "pisolation"]')


@needs_node
@pytest.mark.parametrize("isolation, shown", [("off", True), ("required", False), (None, False)])
def test_the_people_card_warns_when_person_isolation_is_off(isolation, shown):
    people = dict(_people(34 << 20), **({"person_isolation": isolation} if isolation else {}))
    got = _run({"/_kg/api/status": [SELFHOST], "/_kg/api/people": [people]}, probe=ISOLATION_PROBE)
    assert got["hidden"] == {"people": False, "pisolation": not shown}
