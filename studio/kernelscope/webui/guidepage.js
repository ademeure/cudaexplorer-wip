// guide.html's own script (a file, so the page's CSP runs no inline script).
// A link to #attribution (the header's ⓘ) opens the note it points at.
(function () {
  function openTarget() {
    var id = decodeURIComponent(location.hash.slice(1));
    var t = id && document.getElementById(id);
    if (t && t.tagName === "DETAILS") t.open = true;
  }
  addEventListener("hashchange", openTarget);
  openTarget();
})();
// Wide screens: the contents again, fixed on the left, marking the section in view.
(function () {
  var side = document.querySelector("nav.side");
  var links = document.querySelectorAll("nav.toc a[href^='#']");
  if (!side || !links.length) return;
  var top = document.createElement("a");
  top.className = "top";
  top.href = "#";
  top.textContent = "CUDA Explorer guide";
  var nodes = [top];
  for (var i = 0; i < links.length; i++) {
    var a = document.createElement("a");
    var href = links[i].getAttribute("href");
    if (href != null) a.setAttribute("href", href);
    a.innerHTML = links[i].innerHTML;
    nodes.push(a);
  }
  side.replaceChildren.apply(side, nodes);
  side.hidden = false;
  var items = side.querySelectorAll("a[href^='#']:not(.top)");
  var secs = [];
  for (var j = 0; j < items.length; j++)
    secs.push(document.getElementById(items[j].getAttribute("href").slice(1)));
  var queued = false;
  function mark() {
    queued = false;
    var cur = -1, line = innerHeight * 0.3;
    for (var k = 0; k < secs.length; k++)
      if (secs[k] && secs[k].getBoundingClientRect().top <= line) cur = k;
    for (var m = 0; m < items.length; m++) items[m].classList.toggle("on", m === cur);
  }
  addEventListener("scroll", function () {
    if (!queued) { queued = true; requestAnimationFrame(mark); }
  }, { passive: true });
  mark();
})();
