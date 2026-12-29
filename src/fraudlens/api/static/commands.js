"use strict";
// Tips on buttons and the command palette, on both pages (FL-107).

// ---------------------------------------------------------------- tips

/**
 * One tip for the whole page, over whatever has data-tip: after a moment under the pointer, at
 * once with the keyboard. Escape hides it. Touch has no hover, so nothing depends on a tip.
 */
function setUpTips() {
  const tip = document.createElement("div");
  if (!tip.showPopover) return;
  tip.id = "tip";
  tip.setAttribute("role", "tooltip");
  tip.popover = "manual";  // above an open dialog too
  document.body.append(tip);
  let timer = 0;
  let owner = null;

  const hide = () => {
    clearTimeout(timer);
    if (!owner) return;
    owner.removeAttribute("aria-describedby");
    owner = null;
    tip.hidePopover();
  };
  const show = node => {
    if (!node.isConnected || owner === node) return;
    hide();
    owner = node;
    tip.textContent = node.dataset.tip;
    tip.showPopover();
    const at = node.getBoundingClientRect();
    const {width, height} = tip.getBoundingClientRect();
    const left = Math.min(Math.max(8, at.left + at.width / 2 - width / 2), innerWidth - width - 8);
    const top = at.bottom + height + 14 < innerHeight ? at.bottom + 6 : at.top - height - 6;
    tip.style.left = left + "px";
    tip.style.top = top + "px";
    if (!node.hasAttribute("aria-describedby")) node.setAttribute("aria-describedby", "tip");
  };
  const tipped = event => event.target.closest?.("[data-tip]");
  document.addEventListener("pointerover", event => {
    const node = event.pointerType === "touch" ? null : tipped(event);
    if (node === owner) return;
    hide();
    if (node) timer = setTimeout(show, 450, node);
  });
  document.addEventListener("focusin", event => {
    const node = tipped(event);
    if (node?.matches(":focus-visible")) show(node);
  });
  for (const kind of ["focusout", "pointerdown", "scroll"]) document.addEventListener(kind, hide, true);
  document.addEventListener("keydown", event => { if (event.key === "Escape") hide(); });
}

// ---------------------------------------------------------------- command palette

/** What the palette offers: `{name, hint, run, when}`; `when` says if it makes sense now. */
const commands = [];
/** Commands made from what is typed, such as a transaction's number. */
const typedCommands = [];
/** What both pages offer, after their own. */
const alwaysCommands = [
  {name: "Switch between light and dark", run: () => document.getElementById("theme").click()},
];

function addCommands(...more) { commands.push(...more); }

function setUpPalette() {
  const dialog = document.createElement("dialog");
  dialog.id = "palette";
  dialog.setAttribute("aria-label", "Commands");
  const input = document.createElement("input");
  input.id = "palette-input";
  input.type = "text";  // Escape closes the box; in a search field it would only empty it
  input.placeholder = "Type a command";
  input.autocomplete = "off";
  input.spellcheck = false;
  for (const [name, value] of Object.entries({role: "combobox", "aria-expanded": "true",
    "aria-controls": "palette-list", "aria-autocomplete": "list", "aria-label": "Command"})) input.setAttribute(name, value);
  const list = document.createElement("ul");
  list.id = "palette-list";
  list.setAttribute("role", "listbox");
  list.setAttribute("aria-label", "Commands");
  const none = document.createElement("p");
  none.textContent = "No command like that";
  none.setAttribute("role", "status");
  dialog.append(input, list, none);
  document.body.append(dialog);
  let shown = [];
  let at = 0;

  const mark = to => {
    at = shown.length ? (to + shown.length) % shown.length : 0;
    [...list.children].forEach((row, i) => row.setAttribute("aria-selected", String(i === at)));
    const row = list.children[at];
    if (row) { input.setAttribute("aria-activedescendant", row.id); row.scrollIntoView({block: "nearest"}); }
    else input.removeAttribute("aria-activedescendant");
  };
  const run = command => { dialog.close(); command.run(); };
  const draw = () => {
    const typed = input.value.trim();
    const words = typed.toLowerCase().split(/\s+/).filter(Boolean);
    shown = [...typedCommands.map(make => typed && make(typed)).filter(Boolean),
      ...[...commands, ...alwaysCommands].filter(c => (!c.when || c.when()) &&
        words.every(word => (c.name + " " + (c.hint || "")).toLowerCase().includes(word)))];
    list.replaceChildren(...shown.map((command, i) => {
      const row = document.createElement("li");
      row.id = "palette-" + i;
      row.setAttribute("role", "option");
      row.append(command.name);
      if (command.hint) {
        const hint = document.createElement("span");
        hint.textContent = command.hint;
        row.append(" ", hint);
      }
      row.addEventListener("click", () => run(command));
      row.addEventListener("pointermove", () => { if (at !== i) mark(i); });
      return row;
    }));
    none.hidden = shown.length > 0;
    mark(0);
  };
  const open = () => { input.value = ""; draw(); dialog.showModal(); input.focus(); };
  input.addEventListener("input", draw);
  input.addEventListener("keydown", event => {
    if (event.key === "ArrowDown") mark(at + 1);
    else if (event.key === "ArrowUp") mark(at - 1);
    else if (event.key === "Enter" && shown[at]) run(shown[at]);
    else return;
    event.preventDefault();
  });
  // A click beside the box lands on the dialog itself.
  dialog.addEventListener("click", event => { if (event.target === dialog) dialog.close(); });
  addEventListener("keydown", event => {
    if (event.key.toLowerCase() !== "k" || !(event.ctrlKey || event.metaKey) || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (dialog.open) dialog.close();
    else if (!document.querySelector("dialog[open]")) open();
  });
  const button = document.getElementById("commands");
  button.dataset.tip = "Commands (" + (/Mac|iPhone|iPad/.test(navigator.platform) ? "⌘" : "Ctrl ") + "K)";
  button.addEventListener("click", open);
}

setUpTips();
setUpPalette();
