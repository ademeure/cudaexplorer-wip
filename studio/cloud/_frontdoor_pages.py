"""Standalone HTML templates, headers, and page renderers for frontdoor.py."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from urllib.parse import quote

import door_room

HERE = Path(__file__).resolve().parent
CHALLENGE_JS = (HERE / "door_challenge.js").read_bytes()

# What the join page sends in CLAIM_PAIR_HEADER while it holds no pairing value: a fixed marker that no pairing value
# can be (each is 32 random URL-safe characters). Apple's network stack may drop a header whose value is empty, and
# the door arms a claim only for an ask whose header has a value (Door._claim_ask).
CLAIM_NO_PAIR = "none"
LINE_LOST = "Lost touch with the studio. Trying again… Your place is kept for {keep} minutes."
#: what a visitor with no invite reads on a public preview whose sign-up needs one (REGISTRATIONS "invite"): the join
#: page, and the preview's prompts (kernelscope webui/preview.js NOT_PUBLIC, the same words)
NOT_PUBLIC = ("Registration is not publicly available right now. To get an account, ask the studio's owner for an "
              "invite.")
#: what the join page and the sign-in page say when a browser's sign-up made its account from another network than
#: the one it asks from now (Door._claim_ask and _login's made_elsewhere)
MADE_ELSEWHERE = ("Your account was made, but this browser cannot be signed in to it from the network it is on now. "
                  "Log in with your username and password.")
#: what the join page and the sign-in page say when a browser's sign-up is no longer under way and did not sign it
#: in: the account may have been made all the same, when what would have signed this browser in was lost
NOT_FINISHED = "Your sign-up may not have finished. Log in with the username and password you chose, or try again."
CONSOLE_CSP_STATIC = "connect-src https://*.modal.run;"
CONSOLE_CSP_SERVED = "connect-src 'self';"
CONSOLE_HEADERS = (
    ("Content-Security-Policy",
     "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
     "connect-src 'self'; img-src data:; form-action 'none'; base-uri 'none'; "
     "frame-ancestors 'none'"),
    ("Referrer-Policy", "no-referrer"),
    ("X-Frame-Options", "DENY"))


LOGIN_TITLE = "CUDA Explorer on Modal"
LOGIN_HINT = ('Run <code>uv run deploy.py open</code> where you installed it, and open the sign-in link it prints. '
              'Add <code>--env</code> if you installed with one. Or paste the owner token, '
              'which <code>uv run deploy.py info --copy-owner</code> copies.')

# The door's light look, shared by the sign-in, join and account pages and matching the studio's light theme: the
# page is the studio's slate frame, the form a white card under an indigo cap, and the actions the studio's indigo.
# Only under prefers-color-scheme: light, so the dark pages are unchanged; a join page framed inside the studio
# (.framed) keeps its bare look whole: every rule but the card's sits under :where(:root:not(.framed)), which adds no
# specificity, so the pages' own rules (button.s, input:focus) still win where they did. Contrast on the white card:
# inputs' border 3.0:1, indigo button 6.3:1, links 7.9:1.
LIGHT_PAGE_CSS = """
@media(prefers-color-scheme:light){:where(:root:not(.framed)) body{background:linear-gradient(180deg,#eef2f7,#d9e0ea);
color:#1a2230}
body>form,:root:not(.framed) body>main{box-sizing:border-box;padding:26px 28px 20px;
background:linear-gradient(#4f46e5,#4f46e5) top/100% 3px no-repeat,#fff;border:1px solid #c4ccd8;border-radius:12px;
box-shadow:0 18px 40px -20px rgba(30,41,59,.45)}
body>form>h2:first-child,:root:not(.framed) body>main>h2:first-child{margin-top:0}
:where(:root:not(.framed)) input{border-color:#8a96a8}
:where(:root:not(.framed)) input:focus{outline:2px solid #4f46e5;outline-offset:1px;border-color:#4f46e5}
:where(:root:not(.framed)) button{background:#4f46e5}:where(:root:not(.framed)) button.s{border-color:#8a96a8}
:where(:root:not(.framed)) a{color:#4338ca}}"""

LOGIN_HTML = """<!doctype html><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Login</title>
<style>body{font:15px system-ui;margin:0;display:grid;place-items:center;min-height:100vh;background:#f6f7f9;color:#111}
@media(prefers-color-scheme:dark){body{background:#111418;color:#e6e6e6}input{background:#1b1f24;color:#e6e6e6;border-color:#333}}
form{max-width:420px;width:calc(100% - 32px)}input{width:100%;box-sizing:border-box;padding:10px;font:inherit;border:1px solid #bbb;border-radius:6px}
button{margin-top:12px;padding:10px 16px;font:inherit;border-radius:6px;border:0;background:#2b6cb0;color:#fff}p.e{color:#c53030}p.h{font-size:13px;opacity:.75;line-height:1.45}code{font:12px ui-monospace,monospace}p.g{font-weight:600;line-height:1.45}""" + LIGHT_PAGE_CSS + """</style>
<p id=c role=status hidden>Signing you in…</p>
<form id=f><h2>@TITLE@</h2><p class=g id=g hidden></p>@FORM@
<button id=s>Login</button><p id=w role=status hidden></p><p class=e id=e role=alert></p>@AFTER@</form>
<script>
const next=new URLSearchParams(location.search).get('next')||'/';
// where the studio page's "Log out and delete everything of mine" and the account page's delete land (kernelscope
// webui/signout.js, ACCOUNT_HTML): that tab leaves a one-shot mark in its session storage, the outcome and the time
// it was written ("done:<ms>"). "done": the door said it deleted everything. "later": the door accepted the delete
// and finishes it at a later pass (door_erase.py, which retries until a pass gets through, the account itself
// included when a step before it failed). "lost": the answer was lost, the door then said nobody is signed in here,
// and a log out's own answer cleared the browser, which shows the sign-out but not the delete. Only the mark shows
// the line, never a link; it is read once, and only for two minutes after it was written, so a mark this page never
// read cannot speak up later.
let gone=null;try{gone=sessionStorage.getItem('kg-account-deleted');sessionStorage.removeItem('kg-account-deleted')}
catch(e){}
const mark=/^(done|later|lost):(\\d+)$/.exec(gone||'');
const SAID={done:'Your account and your workspace are deleted, and this browser is logged out and cleared.',
 later:'Your delete was accepted, and this browser is logged out and cleared. The deletion is still under way, so '+
  'your account or the files in your workspace may stay for a while.',
 lost:'The answer to your delete was lost, and this browser is no longer signed in, so the delete may have gone '+
  'through. This browser is logged out and cleared. If your username and password still sign you in, your account '+
  'was not deleted.'};
if(mark&&Math.abs(Date.now()-Number(mark[2]))<120000){const g=document.getElementById('g');g.hidden=false;
 g.textContent=SAID[mark[1]]}
// behind a gateway that mounts the door under a path, `next` is the door's own path, so the mount goes first
// (leading slashes collapse to one, so a path like //evil.com never becomes an off-site redirect)
const one=s=>'/'+s.replace(/^\\/+/,''),at=location.pathname.lastIndexOf('/_kg/login');
const base=at>0?one(location.pathname.slice(0,at)).replace(/\\/+$/,''):'';
// a sign-in link's fragment is exactly #code=<code>; any other fragment (a page's own, such as its KernelBox
// link, which holds a code of its own) is never read here and goes on to the page after sign-in
const m=location.hash.match(/^#code=([^&#]+)$/),keep=m?'':location.hash;
let safe=base+'/'+keep;try{const u=new URL(next,location.origin);if(u.origin===location.origin)safe=(base+one(u.pathname)).replace(/^\\/+/,'/')+u.search+(u.hash||keep)}catch(e){}
// go() says true when signed in, false when refused, and null when the studio did not answer: no answer
// at all, or a 5xx with no error of the door's, which is the gateway in front of it that could not reach
// the door (down or restarting) or a door that failed. Then the page says to try again, and the form keeps
// what was typed.
const tell=t=>{document.getElementById('e').textContent=t};
const status=t=>{const w=document.getElementById('w');w.textContent=t;w.hidden=!t};
// the form's fields, whichever the page shows, and its button
const lock=on=>{for(const id of ['u','p','t','s']){const el=document.getElementById(id);if(el)el.disabled=on}};
let owed=false,submitted=false;
async function go(body){let r=null,j={};
 const headers={'Content-Type':'application/json'};
 const captcha=owed&&'password' in body;
 submitted=true;owed=false;
 if(captcha){
  try{
   const pass=await window.NVLinkCaptcha(base+'/_kg/challenge');
   if(!pass)return null;
   headers['X-KG-Pass']=pass
  }catch(e){tell('The captcha is unavailable, so we’ll try logging in without it.')}}
 try{r=await fetch('/_kg/login',{method:'POST',headers,referrerPolicy:'same-origin',
  body:JSON.stringify(body)})}catch(e){}
 if(r&&r.ok){location.replace(safe);return true}
 if(r)try{j=await r.json()||{}}catch(e){}
 if(!r||r.status>=500&&!j.error){tell('The studio did not answer. Try again in a minute.');return null}
 if('password' in body&&r.headers?.get('X-KG-Challenge')==='required')owed=true;
 if('password' in body&&j.code==='challenge_required'){
  owed=true;
  // A late requirement gets one captcha, even if its route is down.
  if(!captcha)return go(body);
  if(!headers['X-KG-Pass']){tell('Login needs the captcha, which is unavailable right now.');return null}}
 tell(j.error||(r.status===429?'Too many failed logins. Try again in a few minutes.':'Login failed.'));
 return false}
// One ask of the door whether this browser is signed in: its answer, or null when none came within ASK_WAIT, its body
// included, or the answer did not read as one, so a stalled ask ends like an unanswered one. It sends
// the pairing value of the sign-up claim that the join page keeps in this origin's storage (frontdoor.py
// CLAIM_PAIR_HEADER), without which the door signs nobody in by the claim.
const ASK_WAIT=10000;
const signedIn=()=>{const stop=new AbortController(),t=setTimeout(()=>stop.abort(),ASK_WAIT);let p='';
 try{p=localStorage.getItem('kg-signup-pair')||''}catch(e){}
 return fetch('/_kg/login?signed-in',{headers:Object.assign({Accept:'application/json'},p?{'X-KG-Claim-Pair':p}:{}),
  signal:stop.signal})
  .then(r=>{if(!submitted)owed=r.headers?.get('X-KG-Challenge')==='required';
   return r.json().then(j=>r.ok?j:j&&typeof j.error==='string'?{signed_in:false,error:j.error}:null)})
  .then(j=>j&&typeof j.signed_in==='boolean'?j:null,()=>null).finally(()=>clearTimeout(t))};
const MADE_ELSEWHERE=@MADE_ELSEWHERE@,NOT_FINISHED=@NOT_FINISHED@;
// a sign-in link needs no form, so the page shows one only when the link signs nobody in
if(m){const f=document.getElementById('f'),c=document.getElementById('c');f.hidden=true;c.hidden=false;
 history.replaceState(null,'',location.pathname+location.search);
 go({code:decodeURIComponent(m[1])}).then(ok=>{if(!ok){f.hidden=false;c.hidden=true}})}
// A link from another site brings no Strict owner cookie, so a browser that is still signed in lands here too: ask
// the door (this request is same-site, so it carries the cookie) and go straight on. Once a minute at most, so a
// browser whose cookie the page still does not get sees this form rather than a loop, and never where the page
// cannot keep the time of its last hop (no session storage), for the same reason.
// A browser that left its sign-up while the door was still making the account, and came back here, is told so, with
// the form locked, and asks again every two seconds, five minutes at most: the answer that the account is made signs
// it in by its claim. An ask that gets no answer is asked again while the studio has been silent less than a minute.
// A browser whose sign-up signs it in to nothing for a reason is told the reason and asks no more (frontdoor.py
// Door._redeem_claim): its account is suspended or gone, or was made from another network than this one, so the
// person signs in here with their password.
else (function ask(until,waiting,heard){signedIn().then(j=>{
 if(j)heard=Date.now();
 if(j&&(j.error||j.made_elsewhere)){lock(false);status('');tell(j.error||MADE_ELSEWHERE);return}
 waiting=waiting||!!(j&&j.signing_up);
 if((j?j.signing_up:Date.now()-heard<60000)&&Date.now()<until){if(waiting){status('Creating your account…');lock(true)}
  return setTimeout(()=>ask(until,waiting,heard),2000)}
 if(waiting)lock(false);
 status(!j?(waiting?'The studio did not answer. Reload this page in a minute.':''):j.signing_up?
  'Making your account takes long. Reload this page in a few minutes.':waiting&&!j.signed_in?NOT_FINISHED:'');
 if(!j||!j.signed_in)return;let again=false;
 try{localStorage.removeItem('kg-signup-pair')}catch(e){}
 try{again=Date.now()-Number(sessionStorage.getItem('kg-signed-in-hop')||0)<60000;sessionStorage.setItem('kg-signed-in-hop',String(Date.now()))}catch(e){again=true}
 if(!again)location.replace(safe)}).catch(()=>{lock(false);status('')})})(Date.now()+300000,false,Date.now());
document.getElementById('f').onsubmit=e=>{e.preventDefault();@SUBMIT@};
</script>""".replace("@MADE_ELSEWHERE@", json.dumps(MADE_ELSEWHERE)).replace("@NOT_FINISHED@", json.dumps(NOT_FINISHED))

_TOKEN_FORM = """<p>Paste this deployment's owner token.</p>
<p class=h>@HINT@</p>
<input id=t type=password autocomplete=current-password placeholder="owner token">"""
_TOKEN_SUBMIT = """const v=document.getElementById('t').value.trim();
 if(!v){document.getElementById('e').textContent='The owner token box is empty: paste the owner token.';return}go({token:v})"""
# The sign-in page of a door that keeps logins (door_logins.py): a username and a password, for a person and for
# the owner alike. The password leaves the page only in the body of its own same-origin POST.
_NAME_FORM = """<input id=u type=text autocomplete=username autocapitalize=none spellcheck=false maxlength=32 placeholder="Username">
<input id=p type=password autocomplete=current-password maxlength=1024 placeholder="Password" style="margin-top:10px">"""
_NAME_SUBMIT = """const u=document.getElementById('u').value.trim(),p=document.getElementById('p').value;
 if(!u||!p){document.getElementById('e').textContent='Type your username and your password.';return}
 lock(true);tell('');
 go({username:u,password:p}).then(ok=>{if(ok===false)document.getElementById('p').value=''})
  .finally(()=>{lock(false);document.getElementById('p').focus()})"""



# The invite link's page. The code rides in the fragment, so no server, log or Referer sees it; the page takes
# it out of the address bar and history before it posts it, then goes on to the studio. Behind a gateway that
# mounts the door under a path, the mount is what comes before /_kg/join. The post's own referrer policy is
# same-origin, so it keeps its Origin in any mode: under the page's no-referrer, a browser that follows the Fetch spec
# (Firefox, Safari) sends Origin: null on a POST outside cors mode, which _join refuses. Its Referer is this page with
# the code already gone.
# A door with a preview says which in <main data-preview> ("link" or "public", _join): on a "link" door a sign-up
# invite's page offers "Look around first", which posts {"code", "preview": true} (_join_preview), and on a "public"
# door the page opened without an invite offers the sign-up form with no code (_signup_open), unless its sign-up
# needs an invite (<main data-invite-only="1">, Door.registration "invite"): then the page says NOT_PUBLIC, with the
# owner's line on how to ask for an invite (data-contact, escaped, shown as text). On a door that keeps
# passwords (<main data-sign-in="1">), the page offers whoever already has an account the door's own sign-in page,
# above its form and under any refusal (a used, expired or withdrawn invite), so a wrong or reused link still lets
# them in. That is a plain link to the sign-in page, whose POST /_kg/login has its own limits and never sees the
# invite, so a sign-in spends no invite and the page says nothing about who has an account. The preview's Register
# opens this page with no fragment, so the page keeps a sign-up invite in its tab's sessionStorage, on this origin
# only, and takes it from there when the address has none; the code never goes into a URL, a cookie or the page.
# While a sign-up runs, which takes many seconds on a loaded studio (the password's hash), the page says "Creating your
# account…" and every control is disabled, so nothing leaves it. Before it posts, it asks the door where this
# browser's sign-up stands (Door._join's JSON GET), which also gives it the claim that signs it in if it leaves anyway
# (CLAIM_COOKIE), and the claim's pairing value, which the page keeps in localStorage and sends with every ask and
# post (CLAIM_PAIR_HEADER). A post that gets no answer, or no answer within POST_WAIT_MS, asks again: a sign-up the
# door still has under way is waited for, and one that made the account signs the browser in; else the page says the
# studio did not answer and gives the form back. The browser's tabs take turns at their asks and posts (Web Locks,
# ``one``).
# In the studio, a visitor who holds an invite signs up in the Welcome dialog, which shows this page in a frame of the
# studio's own origin (kernelscope webui/welcome.js signUpBlock; JOIN_HEADERS let only that origin frame it). Framed,
# the page drops its heading, its own look and its long small print, keeping in one short line (.fo) what a person
# must know before signing up (no password recovery and the 72-hour deletion, and no "owner can see", which
# the Welcome leaves out too),
# sizes the frame to itself, opens the sign-in page and, once the account is made, the studio in the whole tab, and
# takes no focus of its own. A framed page reads no code from its own address, only the one the tab kept, because no
# frame the studio makes carries one (an injected frame of a link could otherwise plant its code).
JOIN_HTML = """<!doctype html><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Join</title>
<style>body{font:15px system-ui;margin:0;display:grid;place-items:center;min-height:100vh;background:#f6f7f9;color:#111}
@media(prefers-color-scheme:dark){body{background:#111418;color:#e6e6e6}input{background:#1b1f24;color:#e6e6e6;border-color:#333}button.s{border-color:#444}a{color:#7ab3ef}}
main{max-width:420px;width:calc(100% - 32px)}input{width:100%;box-sizing:border-box;padding:10px;margin-top:10px;font:inherit;border:1px solid #bbb;border-radius:6px}
button{margin-top:12px;padding:10px 16px;font:inherit;border-radius:6px;border:0;background:#2b6cb0;color:#fff}p.e{color:#c53030}p.h{font-size:13px;opacity:.75;line-height:1.45}
button.s{background:none;color:inherit;border:1px solid #bbb;margin-left:8px}button:disabled,input:disabled{opacity:.55}p#w{font-weight:600}
.fo{display:none}.framed body{display:block;min-height:0;font-size:13px;background:none}.framed main{max-width:none;width:auto;padding:1px 0}
.framed #h,.framed #l,.framed .h:not(#k){display:none}.framed p{margin:6px 0}.framed .fo{display:block;font-size:12px;opacity:.8;line-height:1.4}
.framed input{padding:7px 9px;margin-top:6px}.framed button{margin-top:8px;padding:7px 14px}""" + LIGHT_PAGE_CSS + """</style>
<main data-preview="@PREVIEW@" data-sign-in="@SIGN_IN@" data-invite-only="@INVITE_ONLY@" data-contact="@CONTACT@"
 data-invite-opens="@INVITE_OPENS@">
<h2 id=h>Joining</h2><p id=m>Logging you in.</p><p id=ct hidden></p>
<p id=si hidden>Already have an account? <a id=sl href="#">Login</a></p>
<form id=f hidden><input id=u type=text autocomplete=username autocapitalize=none spellcheck=false maxlength=32 placeholder="Username"
 title="3 to 32 letters, digits, - or _">
<input id=p type=password autocomplete=new-password maxlength=1024 placeholder="Password, 10 characters or more"
 title="There is no email and no way to recover a lost password: a new invite makes a new account.">
<input id=q type=password autocomplete=new-password maxlength=1024 placeholder="The password again">
<button id=b>Create my account</button><button type=button class=s id=l hidden>Look around first</button>
<p id=w role=status hidden>Creating your account…</p><p class=e id=e role=alert></p>
<p class=h id=k hidden>This browser keeps no data for this site, so if you leave this page before your account is
made, log in with your username and password.</p>
<p class=fo>Keep the password safe: there is no way to recover it. If the studio gives you a workspace, it is deleted
after 72 hours unused, unless the owner set another time.</p>
<p class=h>A username is 3 to 32 letters, digits, - or _. Keep the password safe: there is no email and no way to
recover it. If you lose it, you need a new invite, which makes a new account.</p>
<p class=h>This is a CUDA Explorer studio, where you build CUDA kernels in the browser, read the SASS they compile to,
and run them where the studio has a GPU. Where it gives each person a workspace of their own, the other people
invited cannot see yours, and a workspace left unused for a set time, 72 hours unless the owner changed it, is
deleted with everything in it. The Welcome dialog there says how long yours is kept.</p></form></main>
<script>
const at=location.pathname.lastIndexOf('/_kg/join'),base=at>0?location.pathname.slice(0,at):'';
const preview=document.querySelector('main').dataset.preview;
const code=location.hash.slice(1);
history.replaceState(null,'',location.pathname);
const $=i=>document.getElementById(i);
// In the studio's Welcome (JOIN_HEADERS let only a page of this origin frame this one, so its frame element shows): the
// frame follows this page's height, and the sign-in page and the studio open in the whole tab.
let framed=false;try{framed=window.top!==window&&!!frameElement}catch(e){}
const tab=framed?top:window;
if(framed){document.documentElement.classList.add('framed');$('sl').target='_top';
 const fit=()=>{frameElement.style.height=Math.ceil(document.querySelector('main').getBoundingClientRect().bottom)+'px'};
 new ResizeObserver(fit).observe(document.querySelector('main'));fit()}
// The way to the door's sign-in page for someone who already has an account, shown with the form and with a refusal
// on a door that keeps passwords; it carries no invite, so a sign-in there spends none.
const signIn=document.querySelector('main').dataset.signIn==='1';
$('sl').href=base+'/_kg/login?next='+encodeURIComponent('/lineinfo/');
const offer=()=>{$('si').hidden=!signIn};
const say=t=>{$('h').textContent='Not signed in';$('m').textContent=t;$('f').hidden=true;offer();
 const line=t===NOT_PUBLIC?contact:'';$('ct').textContent=line;$('ct').hidden=!line};
// A sign-up invite: its short code (i and 26 characters, Tokens.signup_alias), or a long code whose third field is u
// and a number.
const signup=c=>/^i[A-Za-z0-9_-]{26}$/.test(c)||/^u[0-9]+$/.test(c.split('.')[2]||'');
const kept={get(){try{return sessionStorage.getItem('kg_invite')||''}catch(e){return ''}},
 set(v){try{v?sessionStorage.setItem('kg_invite',v):sessionStorage.removeItem('kg_invite')}catch(e){}}};
// A framed page takes no code from its own address: the studio's frame carries none.
let c='';try{c=framed?'':decodeURIComponent(code)}catch(e){}
// A sign-up invite that came in this page's address, as opening its link does, rather than one the tab kept: on a door
// whose invites land on the preview (data-invite-opens "preview"), the page takes it there (look). One the tab kept,
// as when the studio's Welcome frames this page or Register opens it, gets the form.
const linked=signup(c);
if(signup(c))kept.set(c);else if(!c)c=kept.get();
// What the studio says of the tab's invite (preview.js invite): the door's word on it, {state, left, uses, by, public},
// never the code, kept beside the code in this tab alone. A new word opens the studio's Welcome again (welcome.js invited).
const note={set(v){try{v?sessionStorage.setItem('kg_invite_note',JSON.stringify(v)):sessionStorage.removeItem('kg_invite_note');
 sessionStorage.removeItem('kg_invite_shown')}catch(e){}}};
// How long a post may go unanswered before the page asks the door about it, and how long it waits for a sign-up the
// door still has under way. The password's hash alone took over 20 s on a loaded studio.
const POST_WAIT=60000,SIGNUP_WAIT=300000,NOT_HEARD='The studio did not answer. Try again in a minute.';
// A public preview whose sign-up needs an invite (Door.registration "invite"): a tab with no invite is told so,
// whatever way it ends with none, and say shows the owner's line on how to ask for one under those words, as text.
const inviteOnly=document.querySelector('main').dataset.inviteOnly==='1';
const contact=document.querySelector('main').dataset.contact||'';
const MADE_ELSEWHERE=@MADE_ELSEWHERE@,NOT_PUBLIC=@NOT_PUBLIC@;
const NOT_FINISHED=@NOT_FINISHED@,NO_INVITE=inviteOnly?NOT_PUBLIC:'To register, open your invite link again.';
// One request to the door's join path, as {r, j}, j null when the body did not read as JSON; it fails when no answer
// came within ``ms``, its body included.
function ask(opts,ms){const stop=new AbortController(),t=setTimeout(()=>stop.abort(),ms);
 return fetch(base+'/_kg/join',Object.assign({signal:stop.signal},opts))
  .then(async r=>{let j=null;try{j=await r.json()}catch(e){}return{r,j}}).finally(()=>clearTimeout(t))}
// The pairing value of this browser's claim (frontdoor.py CLAIM_PAIR_HEADER), which the door gives with each new claim.
// The page keeps it in this origin's localStorage, which a page on another port of this host name can neither read nor
// write, and sends it with every ask and post, read again each time, so the browser's tabs share it. Where the browser
// keeps no data for the site, the page keeps it in memory, for as long as the page lives, and says so (#k).
const pair={held:'',blocked:false,
 get(){if(!this.blocked)try{return localStorage.getItem('kg-signup-pair')||''}catch(e){this.blocked=true}
  return this.held},
 set(v){this.held=v;try{v?localStorage.setItem('kg-signup-pair',v):localStorage.removeItem('kg-signup-pair')}
  catch(e){this.blocked=true}}};
// The header goes with every request, because the door arms a claim only for an ask whose header has a value, which a
// page of another site cannot send (Door._claim_ask). While the page holds no value it sends
// NO_PAIR, never an empty one, which Safari may drop (frontdoor.py CLAIM_NO_PAIR).
const NO_PAIR=@NO_PAIR@;
const paired=h=>Object.assign({'X-KG-Claim-Pair':pair.get()||NO_PAIR},h);
const post=(body,ms)=>ask({method:'POST',referrerPolicy:'same-origin',
 headers:paired({'Content-Type':'application/json'}),body:JSON.stringify(body)},ms||POST_WAIT);
// Two tabs of one browser share its one claim cookie. Each ask, and each post together with the ask before it, holds
// the browser's sign-up lock (Web Locks), so no tab's ask gives a new claim while another tab's post with the claim it
// holds is on its way. A browser without Web Locks runs them unserialized, as before, and so does one
// whose lock request is refused (Chrome's SecurityError where site data is blocked). A tab
// waits its turn at most LOCK_WAIT, longer than any holder's ask and post take (15 s and POST_WAIT): past it, as behind
// a tab frozen while it holds the lock, it says the studio did not answer rather than leave every control disabled,
// and never goes on unlocked, which would let the tabs' claims cross.
const LOCK_WAIT=90000;
function one(f){if(!(typeof navigator!=='undefined'&&navigator.locks&&navigator.locks.request))return f();
 const stop=new AbortController(),t=setTimeout(()=>stop.abort(),LOCK_WAIT);let ran=false;
 return navigator.locks.request('kg-signup-claim',{signal:stop.signal},()=>{ran=true;clearTimeout(t);return f()})
  .catch(e=>{if(ran||stop.signal.aborted)throw e;return f()}).finally(()=>clearTimeout(t))}
// Where this browser's sign-up stands, {signed_in, signing_up, made_elsewhere}, with the claim for the sign-up about
// to be posted (Door._claim_ask), whose pairing value it keeps when the door gives a new claim; {error} when the door
// answered with a reason instead; and null when the studio did not answer, or its answer did not read as one (a body
// cut short is no answer).
const asked=()=>ask({headers:paired({Accept:'application/json'}),cache:'no-store'},15000)
 .then(({r,j})=>!j?null:r.ok?(typeof j.signed_in==='boolean'&&['undefined','boolean'].includes(typeof j.signing_up)?
   (typeof j.pair==='string'&&pair.set(j.pair),j):null)
  :typeof j.error==='string'?{error:j.error}:null,()=>null);
const state=()=>one(asked);
const enter=j=>tab.location.replace(base+(j.next||'/lineinfo/'));
// signed in: the claim is spent, and its pairing value with it
const entered=j=>{pair.set('');enter(j)};
const down=()=>say('The studio did not answer. Try the link again in a minute.');
// A 5xx with no error of the door's is the gateway in front of it, which could not reach the door (down or
// restarting, or past its own wait), or a door that failed.
const unheard=(r,j)=>r.status>=500&&!(j&&j.error);
// While a request runs, every control is disabled, so nothing leaves the page, and ``words`` say what runs.
function busy(words){for(const i of ['u','p','q','b','l'])$(i).disabled=!!words;
 $('w').textContent=words||'';$('w').hidden=!words;if(words)$('e').textContent=''}
const failed=t=>{busy('');$('e').textContent=t};
// A sign-up the door refused for its limit on sign-ups a minute (frontdoor.py SIGN_UP_AGAIN), which it names with
// ``again_s``: the form sends itself again once a wait between half and all of that has passed, so the people it
// refused together do not all send again at once, and counts the wait down in steps of 5 s. It does so at most
// RESENDS times a page, so that its posts spend at most half of the ten failed joins in ten minutes a gateway in
// front allows an address it counts, which counts the door's refusals too (proxy.py
// _JOIN_FAIL_LIMIT); after that the form comes back with the door's words, as for any other refusal.
const RESENDS=4;let resent=0;
function later(b){resent++;const at=Date.now()+1000*b.again_s*(0.5+Math.random()/2);
 (function tick(){const left=at-Date.now();
  if(left<=0){busy('');return $('f').requestSubmit()}
  busy(b.again.replace('{s}',5*Math.ceil(left/5000)));setTimeout(tick,1000)})()}
// A sign-up whose post ended with no answer from the door, or that the door still has under way: the page asks every
// 2 s until the browser is signed in (the door's claim of its finished sign-up), the door says nothing of this
// browser's is under way any more or gives a reason, or ``until`` passes. An ask that gets no answer is asked again,
// for as long as the studio has been silent less than POST_WAIT. A wait that ends with no account gives the form back
// with its words, except in a tab with no invite (``noInvite``, form(null)), which has nothing to post: its words
// take the form's place, and a sign-up that did not finish there says to open the invite link,
// or on a door whose sign-up needs an invite says NOT_PUBLIC with the owner's line.
function wait(until,heard,noInvite){busy('Creating your account…');heard=heard||Date.now();
 const end=t=>{if(!noInvite)return failed(t);busy('');say(t)};
 state().then(j=>{if(j&&j.signed_in)return entered({});
  if(j&&j.made_elsewhere)return say(MADE_ELSEWHERE);
  if(j)heard=Date.now();
  if((j?j.signing_up:Date.now()-heard<POST_WAIT)&&Date.now()<until)
   return setTimeout(()=>wait(until,heard,noInvite),2000);
  end(!j?NOT_HEARD:j.error||(j.signing_up?'Making your account takes long. Reload this page in a few minutes.'
   :noInvite?NO_INVITE:NOT_FINISHED))}).catch(()=>end(NOT_HEARD))}
// The sign-up form, which posts a username and a password with what ``more`` adds (the invite's code, if any).
// The form opens once the door has said where this browser's sign-up stands, asked again every 2 s for a minute at
// most, so a sign-up still under way is never posted again while the studio does not answer. With ``more`` null this
// tab has no invite: the page only waits for a sign-up of this browser's that is under way, or signs in one whose
// account was made, and tells everyone else to open their invite link again, or on a door whose sign-up needs an
// invite that registration is not public (NO_INVITE).
function form(more){
 const opened=Date.now();$('m').textContent='Asking the studio…';
 (function look(){state().then(j=>{
  if(!j&&Date.now()-opened<POST_WAIT){busy('Asking the studio…');return setTimeout(look,2000)}
  if(j&&j.signed_in)return entered({});
  if(j&&j.made_elsewhere)return say(MADE_ELSEWHERE);
  if(!more&&!(j&&j.signing_up))return say(j?j.error||NO_INVITE:NOT_HEARD);
  $('h').textContent='Create your account';$('m').textContent='Choose a username and a password. You log in with them from then on.';$('f').hidden=false;offer();
  $('k').hidden=!pair.blocked;
  if(!j||j.error)return failed(j?j.error:NOT_HEARD);
  if(j.signing_up)return wait(Date.now()+SIGNUP_WAIT,0,!more);
  busy('');if(!framed)$('u').focus()}).catch(()=>{if(!more)return say(NOT_HEARD);
  $('f').hidden=false;offer();failed(NOT_HEARD)})})();
 $('f').onsubmit=e=>{e.preventDefault();if($('b').disabled)return;if(!more)return say(NO_INVITE);
  const u=$('u').value.trim(),p=$('p').value;
  if(p!==$('q').value){$('e').textContent='The two passwords differ.';return}
  const until=Date.now()+SIGNUP_WAIT;busy('Creating your account…');
  // no post without the door's answer to this ask, which arms the claim that keeps the sign-up from being lost; the
  // ask and the post hold the lock together (one), and ``a`` is the post's {r, j}, null for none, undefined for no post
  const send=again=>one(()=>asked().then(j=>!j||j.error||j.signed_in||j.signing_up||j.made_elsewhere?{j}:
   post(Object.assign({},more,{username:u,password:p})).then(a=>({a}),()=>({a:null})))).then(({j,a})=>{
   if(a===undefined){if(!j||j.error)return failed(j?j.error:NOT_HEARD);
    return j.signed_in?entered({}):j.signing_up?wait(until):say(MADE_ELSEWHERE)}
   if(!a)return wait(until);
   const r=a.r,b=a.j||{};
   if(r.ok){kept.set('');entered(b);return}
   if(unheard(r,a.j)||b.code==='signup_pending')return wait(until);
   // the browser's cookie held no claim that pairs with this page's pairing value, because something changed it
   // after the ask (frontdoor.py Door._claim_begin): no account was made, so the page asks again and posts once more
   if(b.code==='claim_lost'&&!again)return send(true);
   // a 429 is the gateway's limit on failed tries from one address: the invite is as it was, so the form stays
   if(b.code==='signup_limited'&&b.again_s>0&&typeof b.again==='string'&&resent<RESENDS)return later(b);
   if(b.retry||r.status===429)failed(b.error||(r.status===429?
    'Too many tries. Wait a few minutes, then try again.':'That did not work. Try again.'));
   else{kept.set('');say(b.error||'This invite did not work. Ask for a new link.')}});
  return send(false).catch(()=>failed(NOT_HEARD))};
}
// The preview with this invite's word: the door says whether the invite still holds and how many places it has left,
// and spends nothing (Door._join_preview). The tab keeps that word for the studio's Welcome, and a used, expired or
// withdrawn invite is dropped from the tab, so the Welcome says so plainly and the preview still opens. A refusal (a
// "link" door shows its preview to holders of a good invite alone) is said here, on the form or in place of it.
function look(first){busy('Opening the preview…');
 post({code:c,preview:true}).then(({r,j})=>{
  if(r.ok){const inv=(j||{}).invite;note.set(inv||null);if(inv&&inv.state!=='ok')kept.set('');enter(j||{});return}
  const t=unheard(r,j)?NOT_HEARD:(j||{}).error||'That did not work. Try again.';
  if(first)say(t);else failed(t)},()=>first?say(NOT_HEARD):failed(NOT_HEARD))}
const lands=document.querySelector('main').dataset.inviteOpens==='preview';
// A sign-up invite asks for a username and a password, with a look around first on a door with a preview.
function signupForm(){form({code:c});if(preview==='link'){$('l').hidden=false;$('l').onclick=()=>look(false)}}
// One from its link lands on the preview instead, where the door lands invites there, but only where the tab kept the
// code, since the Welcome's sign-up form finds it there: a browser that keeps no data for this site gets the form,
// which holds the code in memory. And only once the door has said this browser has no sign-up of its own under way or
// made, as one whose tab closed during a sign-up has: that one gets the form, which waits for it or signs it
// in. So does a browser whose ask got no answer, since the form asks again, or a reason, which
// the form says in its own words. Any other code, such as an older door's one-click invite, is
// posted as it is, and the page says the door's refusal: no invite signs in a person who exists.
if(signup(c)&&linked&&lands&&preview&&kept.get()===c){$('h').textContent="You've been invited";
 $('m').textContent='Opening the preview…';
 state().then(j=>!j||j.error||j.signed_in||j.signing_up||j.made_elsewhere?signupForm():look(true),signupForm)}
else if(signup(c))signupForm();
else if(!c&&preview==='public'&&!inviteOnly)form({});
// No invite in this tab, as when the preview's Register opens in a new tab or the browser restarted (sessionStorage is
// per tab): a browser that holds a sign-up's pairing value asks the door first, which signs it in when its account was
// made, and the invite is needed only to start a new sign-up.
else if(!c&&pair.get())form(null);
else if(!c)say(NO_INVITE);
else post({code:c}).then(({r,j})=>{if(r.ok){enter(j||{});return}
 if(unheard(r,j))down();else say((j||{}).error||'This invite did not work. Ask for a new link.')},down);
</script>""".replace("@MADE_ELSEWHERE@", json.dumps(MADE_ELSEWHERE)).replace(
    "@NOT_FINISHED@", json.dumps(NOT_FINISHED)).replace("@NO_PAIR@", json.dumps(CLAIM_NO_PAIR)).replace(
    "@NOT_PUBLIC@", json.dumps(NOT_PUBLIC))

# Where a signed-in person who has no login, or the owner, sets a username and a password. The page asks the door
# who it is (GET ACCOUNT?state) and shows the form only to someone who may set one.
ACCOUNT_HTML = """<!doctype html><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Your account</title>
<style>body{font:15px system-ui;margin:0;display:grid;place-items:center;min-height:100vh;background:#f6f7f9;color:#111}
@media(prefers-color-scheme:dark){body{background:#111418;color:#e6e6e6}input{background:#1b1f24;color:#e6e6e6;border-color:#333}a{color:#7ab3ef}button.s{color:#e6e6e6;border-color:#444}}
main{max-width:420px;width:calc(100% - 32px)}input{width:100%;box-sizing:border-box;padding:10px;margin-top:10px;font:inherit;border:1px solid #bbb;border-radius:6px}
button{margin-top:12px;padding:10px 16px;font:inherit;border-radius:6px;border:0;background:#2b6cb0;color:#fff}p.e{color:#c53030}p.h{font-size:13px;opacity:.75;line-height:1.45}
button.s{background:none;color:inherit;border:1px solid #bbb;padding:6px 12px;margin:0 6px 0 0}button.d{background:#c53030}button.g{background:#2f855a}
h3{margin:24px 0 4px;font-size:16px}ul{padding-left:18px}li{margin:6px 0}li button.s{margin-left:8px}""" + LIGHT_PAGE_CSS + """</style>
<main><h2>Your account</h2><p id=m>Reading.</p>
<form id=f hidden><input id=c type=password autocomplete=current-password maxlength=1024 placeholder="Your password now" hidden>
<input id=o type=password autocomplete=off maxlength=2048 placeholder="Link from uv run deploy.py open" title="Your first login asks for proof that you are the owner, which no page's script holds: run uv run deploy.py open on the studio's machine and paste the new link it prints, or paste the owner token." hidden>
<input id=u type=text autocomplete=username autocapitalize=none spellcheck=false maxlength=32 placeholder="Username">
<input id=p type=password autocomplete=new-password maxlength=1024 placeholder="Password, 10 characters or more">
<input id=q type=password autocomplete=new-password maxlength=1024 placeholder="The password again">
<button id=b>Set my login</button><p class=e id=e></p>
<p class=h>A username is 3 to 32 letters, digits, - or _. There is no email and no way to recover a lost password.</p></form>
<div id=x hidden><p><button type=button class=s id=xr>Reset my data</button><button type=button class=s id=xd>Delete my account</button></p>
<form id=xf hidden><p id=xs></p><input id=xp type=password autocomplete=current-password maxlength=1024 placeholder="Your password">
<button id=xb class=d></button> <button type=button class=s id=xc>Cancel</button><p class=e id=xe></p></form></div>
<div id=iv hidden><h3>Invite someone</h3><p id=ivn></p><p><button type=button id=ivb>Make an invite link</button></p>
<div id=ivo hidden><input id=ivl readonly aria-label="Invite link"><p><button type=button class=s id=ivc>Copy</button></p>
<p class=h id=ivs></p></div><ul id=ivw></ul><p class=e id=ive></p></div>
<p><a id=k href="#">Back to the studio</a></p></main>
<script>
const at=location.pathname.lastIndexOf('/_kg/account'),base=at>0?location.pathname.slice(0,at):'';
const $=i=>document.getElementById(i);
const SAY={reset:['Every kernel, version, run and file of yours is deleted. Your username and password stay.','Reset my data'],
 delete:['This deletes your account, with its username and password, and every kernel, version, run, build and file in your workspace, and logs you out in every browser. You cannot undo this; only the studio\\'s owner can bring your account and your login back, not your files, by restoring a copy of its account records. For a while the studio still holds those copies, for about 49 hours while it runs and longer while it is stopped; log lines that name you by a number, never by your username, for 15 days at most while it runs and longer while it is stopped; and, where it keeps backups of its settings, an agent token of yours, revoked, for 14 days at most while it runs and longer while it is stopped. Copies that the studio\\'s owner makes by hand may still hold your account and your files until the owner removes them.','Delete my account']};
// A temporary account (frontdoor.py Door._temporary) has no password: the page says when it goes, keeps it with a
// username and a password (on an invite-only door it says it cannot: Door._account), and deletes it with the typed
// word "delete" in place of a password (Door._erase_own).
const TEMP={say:"This is a temporary account. It is deleted with everything in it 1 hour after your last action, or 2 hours while a tab of it stays open.",
 keep:" To make it permanent, choose a username and a password below, and then log in with them in any browser.",
 invite:" Accounts here are by invite, so it cannot be kept.",
 delete:["This deletes your temporary account and every kernel, version, run, build and file in it, at once and for good. Log lines that name it by a number stay for 15 days at most while the studio runs, and copies of the studio's account records hold that number for about 49 hours.",'Delete my account'],
 word:'Type delete to confirm'};
// the person ?state showed: an erase, a login set and an invite name them, so a page left open after someone else signed
// in here erases nobody, sets nobody's login and makes nobody's invite (Door._account's 409).
// pending: an erase is on its way, and until its answer no choice changes what it was. temp: the account is temporary
let mode='',shown='',pending=false,temp=false;
$('k').href=base+'/lineinfo/';
function show(j){
 if(j.person)shown=j.person;
 if(!j.who){$('m').textContent='You are not logged in.';$('f').hidden=$('x').hidden=true;$('k').href=base+'/_kg/login';$('k').textContent='Login';return}
 temp=j.temporary===true;
 const me=j.who==='owner'?"the studio's owner":'yourself';
 $('m').textContent=temp?TEMP.say+(j.can_set?TEMP.keep:TEMP.invite):j.username?'You log in as '+j.username+' with your password, in any browser.'+(j.can_set?' To change them, type your password now and the new ones below.':' It cannot be changed.')
  :'You are logged in as '+me+'. Set a username and a password to log in from any browser.';
 $('b').textContent=temp?'Make my account permanent':'Set my login';$('b').className=temp?'g':'';
 $('f').hidden=!j.can_set;
 // an owner who has a login changes it with the password it replaces (Door._account's password_now), and sets the
 // first one with a new owner sign-in link or the owner token (its owner_proof)
 $('c').hidden=!(j.who==='owner'&&j.username);
 $('o').hidden=!(j.who==='owner'&&!j.username);
 $('x').hidden=!((j.username||temp)&&(j.erase||[]).length);
 $('xr').hidden=!(j.erase||[]).includes('reset');
 presence(j.presence_s);
 showInvites(j.invites)}
// An open tab of a temporary account tells the door every presence_s seconds that it is open, visible or hidden, so the
// account goes 2 hours after its last action rather than 1 (frontdoor.py Door._presence). It names the person ?state
// showed, so a tab left from an account this browser has since left keeps nobody else's alive. The door's 401, 403 or
// 409 says this tab has no temporary account to keep any more, and its 404 that it takes no ping (a door rolled back
// to before it), and the tab stops.
let ping=null;
function presence(every){
 if(!temp||!(every>0)){clearInterval(ping);ping=null;return}
 if(ping)return;
 ping=setInterval(()=>fetch(base+'/_kg/presence',{method:'POST',referrerPolicy:'same-origin',cache:'no-store',
   headers:{'Content-Type':'application/json'},body:JSON.stringify({person:shown})})
  .then(r=>{if([401,403,404,409].includes(r.status)){clearInterval(ping);ping=null}},()=>{}),every*1000)}
function ask(m){if(pending)return;mode=m;const say=temp?TEMP[m]:SAY[m];$('xs').textContent=say[0];$('xb').textContent=say[1];$('xe').textContent='';
 const w=$('xp');w.value='';w.type=temp?'text':'password';w.autocomplete=temp?'off':'current-password';w.placeholder=temp?TEMP.word:'Your password';
 $('xf').hidden=false;w.focus()}
$('xr').onclick=()=>ask('reset');$('xd').onclick=()=>ask('delete');
$('xc').onclick=()=>{if(pending)return;$('xf').hidden=true;$('xp').value=''};
const hold=on=>{pending=on;for(const b of ['xb','xr','xd','xc'])$(b).disabled=on};
// a fetch that gives up after 15 s, so a recovery never hangs
const soon=()=>window.AbortSignal&&AbortSignal.timeout?AbortSignal.timeout(15000):undefined;
// The account's state. A read that fails is asked again a minute later, the door's ping interval
// (door_temporary.PRESENCE_EVERY_S), which the page has not read yet, until one succeeds, so a temporary account's
// only open tab starts its ping after a brief failure too. The 60000 is a copy, needed
// only until a read succeeds: door_temporary.py is the one source, and the ping takes presence_s from the state.
// The status decides first: a lost answer, a gateway's 429, a 5xx, or a good answer that is no JSON is asked again;
// any other answer, a 401, 403, 404 or 409 whatever its body (no JSON, or JSON that is no object, such as null, is
// read as {}), is shown as it was, with no ask after it.
function load(){fetch(base+'/_kg/account?state',{headers:{Accept:'application/json'}})
 .then(r=>{if(r.status===429||r.status>=500)throw new Error(String(r.status));
  return r.ok?r.json():r.json().then(j=>j&&typeof j==='object'?j:{},()=>({}))})
 .then(show)
 .catch(()=>{$('m').textContent='The studio did not answer. Trying again in a minute.';setTimeout(load,60000)})}
load();
// an answer and its JSON, which is an object whatever came (a proxy may send null, a number or no JSON at all)
async function read(r){let j=null;try{j=await r.json()}catch(e){}return [r,j&&typeof j==='object'?j:{}]}
function post(body,more){return fetch(base+'/_kg/account',Object.assign({method:'POST',referrerPolicy:'same-origin',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)},more)).then(read)}
// a fresh random value for one erase or log out (LOGOUT_NONCE), which only the door's yes to that request echoes
const newNonce=()=>Array.from(crypto.getRandomValues(new Uint8Array(16)),b=>b.toString(16).padStart(2,'0')).join('');
$('f').onsubmit=e=>{e.preventDefault();const u=$('u').value.trim(),p=$('p').value;
 if(p!==$('q').value){$('e').textContent='The two passwords differ.';return}
 $('b').disabled=true;$('e').textContent='';
 const body={username:u,password:p,person:shown};if(!$('c').hidden)body.password_now=$('c').value;
 // a pasted owner link (http or https) sends only its code, the part after code=; anything else goes as typed
 if(!$('o').hidden){const v=$('o').value.trim(),m=/^https?:\\/\\/\\S*[#?&]code=([^&#\\s]+)$/.exec(v);body.owner_proof=m?m[1]:v}
 const clear=()=>{$('b').disabled=false;$('c').value=$('o').value=$('p').value=$('q').value=''};
 post(body).then(([r,j])=>{clear();
   if(r.ok)show(j);else $('e').textContent=j.error||'That did not work. Try again.'})
  .catch(()=>{clear();$('e').textContent='The studio did not answer. Try again in a minute.'})};
function erased(m,done){$('xf').hidden=$('x').hidden=true;
 // "done" false: the door accepted it and finishes at a later pass (door_erase.py), the account itself too when a
 // step before it failed, so this says no more than that
 if(m==='delete'){$('f').hidden=true;$('k').href=base+'/_kg/login';$('k').textContent='Login';
  $('m').textContent=done?'Your account and your workspace are deleted, and you are logged out.'
   :'Your delete was accepted, and you are logged out. The deletion is still under way, so your account or the files in your workspace may stay for a while.'}
 else $('m').textContent=done?'Your data is deleted.':'Your reset was accepted. The deletion is still under way, so some of your files may stay for a while.'}
// What the page clears of the site's before it leaves after a lost answer, as the studio page's seal() does, in a
// browser that does not act on the log out's Clear-Site-Data: storage, databases and caches, a second at most.
function clearHere(){
 try{localStorage.clear();sessionStorage.clear()}catch(e){}
 const all=[];
 try{if(indexedDB.databases)all.push(indexedDB.databases().then(ds=>Promise.all(ds.map(d=>new Promise(done=>{
  const q=indexedDB.deleteDatabase(d.name);q.onsuccess=q.onerror=q.onblocked=()=>done()})))))}catch(e){}
 try{if(window.caches)all.push(caches.keys().then(ks=>Promise.all(ks.map(k=>caches.delete(k)))))}catch(e){}
 return Promise.race([Promise.all(all).catch(()=>{}),new Promise(done=>setTimeout(done,1000))])}
// "who is signed in here": someone else may have signed in in this browser while the delete was out
const UNCLEAR={delete:"The studio's answer did not say what happened, so your account may or may not be deleted. Reload this page to see who is signed in here.",
 reset:"The studio's answer did not say what happened, so your data may or may not be deleted. Open the studio to see whether your kernels and files are still there.",
 uncleared:"The studio's answer did not say what happened, so your account may or may not be deleted, and the studio did not confirm that this browser was cleared. Reload this page to see who is signed in here.",
 other:'Someone else is signed in in this browser now, so this page cannot tell whether your account was deleted.'};
// The erase reads its answer as the studio page's delete does (kernelscope webui/signout.js deleteAll), and says
// what to show, or '' once the page is leaving. Only the door's yes for this erase is one: with no cache and no
// redirect, and echoing this erase's nonce, so a recorded yes to an earlier erase that a proxy or a cache replays is
// not, and it is then read as a lost answer. Only the door's marked refusal
// ("refused": "erase") is a refusal, after which nothing was erased. Anything else (no answer, a proxy's page
// or its JSON error, which may come after the door went on and erased) says nothing either way. A delete signs its
// person out everywhere at once, so the door's word on whether anyone is still signed in here settles it. When
// nobody is, a log out naming the page's person brings the cookie expiry and the clearing the lost answer would
// have; only its own yes for this request (marked "cleared", with this request's nonce, Door._logout) shows it
// did, and then the page clears what it can
// too and the sign-in page says the delete may have gone through. Its 409 says someone else signed in meanwhile,
// and any other answer shows nothing, so the page clears nothing and claims nothing about this browser.
async function erase(m){
 let r=null,j={};const asked=newNonce();
 const proof=temp?{confirm:$('xp').value.trim().toLowerCase()}:{password:$('xp').value};
 try{[r,j]=await post(Object.assign({erase:m,person:shown,nonce:asked},proof),{cache:'no-store',redirect:'error'})}
 catch(err){r=null}
 $('xp').value='';
 if(r&&r.ok&&!r.redirected&&j.ok===true&&j.erase===m&&j.nonce===asked){erased(m,j.done);return ''}
 if(r&&j.refused==='erase'&&typeof j.error==='string'&&j.error)return j.error;
 if(m!=='delete')return UNCLEAR.reset;
 const k=await fetch(base+'/_kg/login?signed-in',{cache:'no-store',redirect:'error',signal:soon()})
  .then(a=>a.ok&&!a.redirected?a.json():null).catch(()=>null);
 // a suspended person's cookie (Door._login): the door erases nothing of theirs, so the page says why
 if(k&&k.code==='suspended'&&typeof k.error==='string')return k.error;
 if(!k||k.signed_in!==false)return UNCLEAR.delete;
 // a fresh random value the door's yes echoes (LOGOUT_NONCE), so a replayed yes to an earlier log out is not this one's
 const nonce=newNonce();
 // with the pairing value of a sign-up claim this browser holds (CLAIM_PAIR_HEADER), as the studio page's log out sends
 // it (signout.js claimPair): without it the door keeps a claim that another tab's sign-up bound meanwhile, which
 // could then sign this browser in after the page said it was logged out
 let p='';try{p=localStorage.getItem('kg-signup-pair')||''}catch(err){}
 const [a,o]=await fetch(base+'/_kg/logout',{method:'POST',cache:'no-store',redirect:'error',referrerPolicy:'same-origin',
  headers:Object.assign({'Content-Type':'application/json'},p?{'X-KG-Claim-Pair':p}:{}),
  body:JSON.stringify({person:shown,nonce}),signal:soon()}).then(read).catch(()=>[null,{}]);
 if(a&&a.status===409&&o.refused==='logout')return UNCLEAR.other;
 if(!(a&&a.ok&&!a.redirected&&o.ok===true&&o.cleared===true&&o.nonce===nonce))return UNCLEAR.uncleared;
 await clearHere();
 try{sessionStorage.setItem('kg-account-deleted','lost:'+Date.now())}catch(err){}
 leaving=true;location.replace(base+'/_kg/login');
 return ''}
// The choice sent is the one read, whatever is clicked meanwhile, and the controls come back whatever happened,
// unless the page is leaving.
let leaving=false;
$('xf').onsubmit=async e=>{e.preventDefault();if(pending)return;const m=mode;hold(true);$('xe').textContent='';
 let said;
 try{said=await erase(m)}catch(err){said=UNCLEAR[m]}
 if(leaving)return;
 hold(false);
 if(said)$('xe').textContent=said};
// A person's own invites (Door._person_invite), where the studio lets people invite: how many more they may make, one
// button that makes a link, shown here once to copy (the door keeps no copy of it), and the links still waiting, each
// with Withdraw, which gives its place back.
function showInvites(v){$('iv').hidden=!v;if(!v)return;
 $('ivn').textContent=(v.left?'You can invite '+v.left+' more '+(v.left===1?'person':'people')+'.':'You have no invites left.')
  +(v.used?' '+v.used+(v.used===1?' person':' people')+' signed up with your invites.':'');
 $('ivb').hidden=!v.left;
 const w=$('ivw');w.textContent='';
 for(const o of v.open||[]){const li=document.createElement('li'),b=document.createElement('button');
  li.textContent='A link waiting for its sign-up, until '+new Date(o.expires*1000).toLocaleString();
  b.type='button';b.className='s';b.textContent='Withdraw';b.onclick=()=>inviteAct({invite:'withdraw',id:o.id},b);
  li.append(b);w.append(li)}}
async function inviteAct(body,btn){btn.disabled=true;$('ive').textContent='';
 let r=null,j={};try{[r,j]=await post(Object.assign({},body,{person:shown}))}catch(err){r=null}
 btn.disabled=false;
 if(!r||!r.ok){$('ive').textContent=j.error||'The studio did not answer. Try again in a minute.';return null}
 // the link on show goes with its withdrawal, so no withdrawn link is left to copy
 if(body.invite==='withdraw'&&body.id===shownId){$('ivo').hidden=true;$('ivl').value='';shownId=''}
 showInvites(j.invites);return j}
let shownId='';
$('ivb').onclick=async()=>{const j=await inviteAct({invite:'make'},$('ivb'));if(!j||typeof j.code!=='string')return;
 shownId=j.id||'';$('ivl').value=location.origin+base+(j.join||'/_kg/join')+'#'+(j.share_code||j.code);$('ivo').hidden=false;$('ivl').select();
 $('ivs').textContent='Send this link to one person: it makes one account, within 7 days. This page shows it only now, so copy it before you leave.'};
$('ivc').onclick=async()=>{try{await navigator.clipboard.writeText($('ivl').value);
 if(!$('ivs').textContent.startsWith('Copied.'))$('ivs').textContent='Copied. '+$('ivs').textContent}catch(err){$('ivl').select()}};
</script>"""

# The headers of the door's own small pages: their scripts and styles are inline, and they talk only to the door.
PAGE_HEADERS = (("Content-Security-Policy",
                 "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                 "connect-src 'self'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'"),
                ("Referrer-Policy", "no-referrer"))
# The join page's: the same, except that a page of the studio's own origin may frame it, as the Welcome dialog does for
# a visitor who signs up there (JOIN_HTML). No page of another origin may, so no other site can dress it up as its own.
JOIN_HEADERS = tuple((k, v.replace("frame-ancestors 'none'", "frame-ancestors 'self'")) for k, v in PAGE_HEADERS)

# LINE's page, for a person without a seat on a door that shows no demo: it asks LINE how the line moves, as often as
# the answer says, shows the door's words and its one button, and opens the workspace once they hold a seat. An ask
# that fails keeps what it showed, says so, and asks again after 5, 10 and 20 s, then every minute. A temporary
# account's tab also tells the door it is open (presence), as the studio's tabs do.
LINE_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light dark">
<title>CUDA Explorer</title><style>
:root{--bg:#f6f7f9;--fg:#16191d;--muted:#59616d;--card:#fff;--line:#d8dce2;--go:#1f6feb}
@media (prefers-color-scheme:dark){:root{--bg:#111418;--fg:#e6e8eb;--muted:#9aa3ad;--card:#1a1e24;--line:#2e343c;
--go:#4493f8}}
@media (prefers-color-scheme:light){:root{--bg:#dfe5ee;--fg:#1a2230;--line:#c4ccd8;--go:#4f46e5}}
body{margin:0;min-height:100vh;display:grid;place-items:center;background:var(--bg);color:var(--fg);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{box-sizing:border-box;width:calc(100% - 32px);max-width:460px;padding:24px;border:1px solid var(--line);
border-radius:10px;background:var(--card)}
h1{font-size:19px;margin:0 0 8px}p{margin:0 0 16px}.h{font-size:13px;color:var(--muted);margin:0}
button{font:inherit;padding:8px 16px;border:0;border-radius:6px;background:var(--go);color:#fff;cursor:pointer}
</style></head><body><main><h1 id="t"></h1><p id="x"></p><p><button id="b" type="button" hidden></button></p>
<p class="h" id="l" role="status"></p></main><script>
const LOST=@LOST@,$=id=>document.getElementById(id),at=location.pathname.lastIndexOf('/_kg/line');
const base=at>0?location.pathname.slice(0,at):'',home=base+'/lineinfo/';
let last=null,timer=0,fails=0;
function show(j){last=j;$('t').textContent=j.title||'';$('x').textContent=j.text||'';$('l').textContent='';
 document.title=(j.state==='turn'&&j.tab||'')+'CUDA Explorer';
 const b=$('b');b.hidden=!j.button;b.textContent=j.button||'';b.dataset.press=j.press||''}
// The door or gateway marks a 401 when the root offers a public preview. Otherwise sign in to return to the IDE.
// a press's referrer policy is same-origin, so it keeps its Origin in any mode: under the page's no-referrer, a POST
// outside cors mode carries Origin: null, which the door refuses
async function ask(press){
 const r=await fetch(base+'/_kg/line',press?{method:'POST',referrerPolicy:'same-origin',headers:{'Content-Type':
  'application/json',Accept:'application/json'},body:JSON.stringify({[press]:true})}:{headers:{Accept:'application/json'}});
 if(r.status===401||r.headers.get('X-Gw-Backend-Status')==='401'){
  location.href=r.headers.get('X-KG-Preview')==='1'?base+'/':base+'/_kg/login?next='+encodeURIComponent('/lineinfo/');
  return null}
 const j=await r.json();
 // a suspended account: the door's sentence, and nothing more to ask (as line.js)
 if(r.status===403&&j&&j.code==='suspended')return{state:'suspended',text:String(j.error||'')};
 if(!r.ok||!j.ok)throw new Error(String(r.status));return j}
// one ask at a time is due: an ask that ends sets the next one and drops any other set before it; a hidden tab asks
// once a minute, inside the two minutes a place is kept (door_room.LINE_KEEP_S), and at once when it is shown again
const next=s=>{clearTimeout(timer);timer=setTimeout(poll,1000*(document.hidden?Math.max(60,s):s))};
// An open tab of a temporary account tells the door every presence_s seconds that it is open, visible or hidden, as
// the studio's tabs do (frontdoor.py Door._presence), for the person the door served this page to (PERSON, which
// Door._line writes in), and only while the line's answer names that same person, so a tab left from an account this
// browser has since left keeps nobody else's alive. The door's 401, 403, 404 or 409 says
// there is no temporary account here to keep, or no door that takes a ping (one rolled back to before it), and the
// tab stops for good.
const PERSON='@PERSON@';
let ping=0,stopped=false;
function presence(j){
 if(j.person!==PERSON||!(j.presence_s>0)){clearInterval(ping);ping=0;return}
 if(ping||stopped)return;
 ping=setInterval(()=>fetch(base+'/_kg/presence',{method:'POST',referrerPolicy:'same-origin',cache:'no-store',
   headers:{'Content-Type':'application/json'},body:JSON.stringify({person:PERSON})})
  .then(r=>{if([401,403,404,409].includes(r.status)){clearInterval(ping);ping=0;stopped=true}},()=>{}),
  j.presence_s*1000)}
// seated: the workspace, but from a hidden tab only once it is shown, as its load counts as the person's doing
async function poll(press){
 try{const j=await ask(press);if(!j)return;fails=0;presence(j);
  if(j.state==='seated'){if(document.hidden)next(60);else location.href=home;return}
  show(j);if(j.state!=='suspended')next(j.again_s||20)}
 catch(e){fails++;$('l').textContent=last&&last.lost||LOST;next([5,10,20][fails-1]||60)}}
$('b').onclick=()=>{const b=$('b');if(b.dataset.press){b.disabled=true;poll(b.dataset.press).finally(()=>{b.disabled=false})}};
document.addEventListener('visibilitychange',()=>{if(!document.hidden)poll()});
poll();
</script></body></html>
""".replace("@LOST@", json.dumps(LINE_LOST.format(keep=door_room.LINE_KEEP_S // 60))).encode()


def login_page(title: str = LOGIN_TITLE, hint: str = LOGIN_HINT) -> bytes:
    """The sign-in page that takes the owner token; ``hint`` is HTML (where the owner token is kept)."""
    return (LOGIN_HTML.replace("@FORM@", _TOKEN_FORM).replace("@AFTER@", "").replace("@SUBMIT@", _TOKEN_SUBMIT)
            .replace("@TITLE@", title).replace("@HINT@", hint).encode())


def signin_page(extra: str = "", *, login_words: dict) -> bytes:
    """The sign-in page of a door that keeps logins: a username and a password, under the heading and above the text
    of the login page in FIRST_WORDS. ``extra`` is HTML after the form's words (a supervisor's mark of which door
    answers)."""
    words = login_words
    # the text is HTML first_words.html made with all of the file escaped; its paragraphs read as the form's hint
    after = words["html"].replace("<p>", "<p class=h>")
    # every marker in one pass, so no marker the owner's words hold is filled after them: a title's quotes in a
    # link's href made an attribute
    fill = {"@FORM@": _NAME_FORM, "@AFTER@": after + extra, "@SUBMIT@": _NAME_SUBMIT,
            "@TITLE@": html.escape(words["title"], quote=True)}
    page = re.sub("|".join(fill), lambda m: fill[m.group(0)], LOGIN_HTML).encode()
    return page + b"<script>" + CHALLENGE_JS + b"</script>"


_CONSOLE_SRC = None


def console_page(csrf: str) -> bytes:
    global _CONSOLE_SRC
    if _CONSOLE_SRC is None:
        src = (HERE / "console.html").read_text()
        head = '<meta charset="utf-8">\n'
        if src.count(CONSOLE_CSP_STATIC) != 1 or src.count(head) != 1:
            raise RuntimeError("console.html changed shape: frontdoor.console_page "
                               "cannot narrow its CSP")
        _CONSOLE_SRC = src.replace(CONSOLE_CSP_STATIC, CONSOLE_CSP_SERVED)
    if csrf and not all(c in "0123456789abcdef" for c in csrf):
        raise ValueError("a CSRF token is hex")
    return _CONSOLE_SRC.replace('<meta charset="utf-8">\n', '<meta charset="utf-8">\n'
                                f'<meta name="kg-csrf" content="{csrf}">\n', 1).encode()


def _q(s: str) -> str:
    return quote(s, safe="")
