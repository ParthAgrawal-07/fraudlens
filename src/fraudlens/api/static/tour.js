"use strict";
// A short tour of the dashboard (FL-108): offered once, started again from the commands.

const TOUR = "fraudlens-tour";
const STOPS = [
  ["key-field", "Sign in", "Paste an analyst key here. Without one the page has nothing to show."],
  ["trends-panel", "How risky it has been", "Reviews and blocks per period. Pick a longer window at the top right."],
  ["search-panel", "Find a payment", "Search by transaction, user or decision. Open case, at the end of a row, starts an investigation."],
  ["cases-panel", "Decide", "Write down what you checked, then confirm fraud or mark it legitimate. You get 6 seconds to undo."],
  ["commands", "Do it faster", "Everything here is also a command: press Ctrl+K, or ⌘K on a Mac."],
];

/** Offered once: the page's first script reads this before anything is drawn. */
function tourDone() {
  document.documentElement.dataset.tour = "done";
  stored(TOUR, "done");
}

function startTour() {
  tourDone();
  if (document.getElementById("tour")) return;
  const stops = STOPS.filter(([id]) => !el(id).hidden);
  const before = document.activeElement;
  const box = document.createElement("div");
  box.id = "tour";
  box.setAttribute("role", "dialog");
  box.setAttribute("aria-labelledby", "tour-title");
  box.setAttribute("aria-describedby", "tour-text");
  box.tabIndex = -1;
  const title = text("strong", "");
  title.id = "tour-title";
  const words = text("p", "");
  words.id = "tour-text";
  const count = text("span", "", "small");
  let at = 0;
  let marked = null;

  const end = () => {
    marked?.classList.remove("touring");
    removeEventListener("scroll", place, true);
    removeEventListener("resize", place);
    box.remove();
    (before?.isConnected ? before : el("commands")).focus({preventScroll: true});
  };
  /** Under what it is about, or over it, or in view beside it when neither has room. */
  const place = () => {
    const on = marked.getBoundingClientRect();
    const {width, height} = box.getBoundingClientRect();
    const below = on.bottom + 10;
    const top = below + height < innerHeight ? below : on.top - height - 10 > 0 ? on.top - height - 10 : innerHeight - height - 16;
    box.style.top = top + "px";
    box.style.left = Math.min(Math.max(8, on.left), innerWidth - width - 8) + "px";
  };
  const go = to => {
    if (to === stops.length) { end(); return; }
    at = to;
    const [id, name, about] = stops[at];
    marked?.classList.remove("touring");
    marked = el(id);
    marked.classList.add("touring");
    title.textContent = name;
    words.textContent = about;
    count.textContent = (at + 1) + " of " + stops.length;
    back.hidden = at === 0;
    next.textContent = at === stops.length - 1 ? "Done" : "Next";
    marked.scrollIntoView({block: "center", behavior: "instant"});
    place();
    box.focus({preventScroll: true});
  };
  const back = button("Back", () => go(at - 1), "quiet");
  const next = button("Next", () => go(at + 1), "");
  const foot = document.createElement("div");
  foot.className = "line";
  const moves = document.createElement("div");
  moves.className = "actions";
  moves.append(back, next);
  foot.append(count, moves);
  box.append(title, button("×", end, "link close", "End the tour"), words, foot);
  box.addEventListener("keydown", event => {
    if (event.key === "Escape") end();
    else if (event.key === "ArrowRight") go(at + 1);
    else if (event.key === "ArrowLeft" && at) go(at - 1);
  });
  document.body.append(box);
  addEventListener("scroll", place, true);
  addEventListener("resize", place);
  go(0);
}

el("start-tour").addEventListener("click", startTour);
el("skip-tour").addEventListener("click", () => { tourDone(); el("main").focus({preventScroll: true}); });
addCommands({name: "Take the tour", run: startTour});
