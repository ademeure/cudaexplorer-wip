// The captcha: click the one unplugged cable in the door's picture of a server rack (door_challenge.py).
// The page never learns where the cable is. It shows the picture and sends back where the visitor clicked.
// The door inlines this on the sign-in page. Welcome loads it only when a visitor asks for an account.
window.NVLinkCaptcha = function (url) {
  const dialog = document.createElement("dialog");
  dialog.className = "nvlink";
  dialog.setAttribute("aria-labelledby", "nvlinkTitle");
  dialog.setAttribute("aria-describedby", "nvlinkHow");
  dialog.innerHTML = `
    <style>
      dialog.nvlink{box-sizing:border-box;width:min(540px,96vw);max-width:none;max-height:98vh;overflow:auto;
        padding:16px 12px 12px;border:1px solid #485571;border-radius:18px;background:#162035;color:#f7f9ff;
        font:15px/1.45 system-ui;text-align:center;box-shadow:0 20px 60px #08112366}
      .nvlink::backdrop{background:radial-gradient(#223151,#0a1223)}
      .nvlink h2{margin:0;color:inherit;font:bold 24px system-ui;letter-spacing:-.6px}
      .nvlink p{margin:6px 0 12px;color:inherit}
      .nvlink .rack{position:relative;display:grid;place-items:center;margin:0 auto;border-radius:12px;
        overflow:hidden;background:#0a1223;width:min(100%,max(320px,calc((98vh - 160px) * .75)))}
      .nvlink .rack>*{grid-area:1/1}
      .nvlink canvas{display:block;width:100%;cursor:crosshair;touch-action:manipulation}
      .nvlink .closed canvas{opacity:.16;cursor:default}
      .nvlink .note{margin:0;padding:0 20px;font-size:17px;text-wrap:balance}
      .nvlink .note span{display:block;margin:12px 0}
      .nvlink .note span:first-child{font-size:24px;font-weight:bold}
      .nvlink .bar{align-self:end;justify-self:start;width:100%;height:5px;background:#ffd76e;transform-origin:left;
        animation:nvlink-wait linear both}
      @keyframes nvlink-wait{to{transform:scaleX(0)}}
      .nvlink [hidden]{display:none}
      .nvlink button{margin:10px 0 0;padding:6px 10px;border:0;background:none;color:#cedaff;font:14px system-ui;
        text-decoration:underline;cursor:pointer}
      .nvlink :focus-visible{outline:3px solid #ffd76e;outline-offset:-3px}
    </style>
    <h2 id="nvlinkTitle">Who touched the rack?</h2>
    <p id="nvlinkHow">Click the broken NVLink cable.</p>
    <div class="rack closed">
      <canvas width="720" height="960" tabindex="0" role="application"
        aria-label="A server rack. The arrow keys move a marker and Enter clicks there."></canvas>
      <p class="note" role="status" aria-live="assertive"><span>One moment…</span></p>
      <i class="bar" hidden></i>
    </div>
    <button class="cancel">Cancel</button>`;
  const find = s => dialog.querySelector(s);
  const rack = find(".rack"), canvas = find("canvas"), note = find(".note"), bar = find(".bar");
  const pen = canvas.getContext("2d");
  const WAIT_MS = 45000;   // A stalled request must let the page fall back, but a picture is 600 KB on a slow link.
  const MOST_WAITS = 30;   // So must a door that never has a picture.
  const STEP = 24;         // One arrow key's move, well inside the area that counts as the cable.
  let picture, id = null, marker = null, pass = null, timer, waits = 0;

  function draw() {
    pen.drawImage(picture, 0, 0);
    if (!marker) return;
    for (const [width, colour] of [[10, "#0a1223"], [4, "#ffd76e"]]) {
      pen.lineWidth = width;
      pen.strokeStyle = colour;
      pen.beginPath();
      pen.arc(marker.x, marker.y, 24, 0, 2 * Math.PI);
      pen.stroke();
    }
  }
  function mark(x, y) {
    marker = {x: Math.max(0, Math.min(canvas.width - 1, Math.floor(x))),
              y: Math.max(0, Math.min(canvas.height - 1, Math.floor(y)))};
    draw();
  }
  function tell(text) {
    note.replaceChildren(...text.split("\n").map(line => {
      const span = document.createElement("span");
      span.textContent = line;
      return span;
    }));
    note.hidden = !text;
    bar.hidden = true;
    rack.classList.toggle("closed", !!text);
  }
  function click() {
    const body = {id, ...marker};
    id = null;             // one click for each picture
    post(body);
  }

  // Ask for a picture with {}, or send a click on one.
  async function post(body) {
    try {
      const response = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify(body), redirect: "error", referrerPolicy: "same-origin",
        signal: window.AbortSignal?.timeout?.(WAIT_MS)});
      const reply = await response.json();
      if (!dialog.open) return;
      if (reply.pass) {
        pass = reply.pass;
        dialog.close();
      } else if (reply.image) {
        const bytes = Uint8Array.from(atob(reply.image), c => c.charCodeAt(0));
        picture = await createImageBitmap(new Blob([bytes], {type: "image/png"}));
        if (!dialog.open) return;
        id = reply.id;
        marker = null;
        waits = 0;
        tell("");
        draw();
        canvas.focus();
      } else if (reply.wait && ++waits <= MOST_WAITS) {
        // "wait" means that the door did not look at this request yet. Anything else needs a new picture.
        const again = reply.code === "wait" ? body : {};
        tell(reply.error || "One moment…");
        bar.hidden = reply.code !== "wrong";
        bar.style.animationDuration = reply.wait + "s";
        timer = setTimeout(() => post(again), reply.wait * 1000);
      } else {
        dialog.close("unavailable");
      }
    } catch (e) {
      if (dialog.open) dialog.close("unavailable");
    }
  }

  canvas.onclick = e => {
    if (!id) return;
    const box = canvas.getBoundingClientRect();
    mark((e.clientX - box.left) * canvas.width / box.width, (e.clientY - box.top) * canvas.height / box.height);
    click();
  };
  canvas.onkeydown = e => {
    if (!id || e.altKey || e.ctrlKey || e.metaKey) return;
    const move = {ArrowLeft: [-STEP, 0], ArrowRight: [STEP, 0], ArrowUp: [0, -STEP], ArrowDown: [0, STEP]}[e.key];
    if (move) {
      e.preventDefault();
      if (marker) mark(marker.x + move[0], marker.y + move[1]);
      else mark(canvas.width / 2, canvas.height / 2);
    } else if (marker && e.key === "Enter") {
      e.preventDefault();
      click();
    }
  };
  find(".cancel").onclick = () => dialog.close();
  document.body.append(dialog);
  dialog.showModal();
  post({});
  // A cancelled captcha resolves to null. A missing route rejects so the caller can ask the door once.
  return new Promise((resolve, reject) => {
    dialog.onclose = () => {
      clearTimeout(timer);
      dialog.remove();
      if (dialog.returnValue === "unavailable") reject(new Error("Captcha unavailable"));
      else resolve(pass);
    };
  });
};
