// Parse every ```mermaid block in the repository's Markdown files with Mermaid's own parser.
// Exit code 1 (and a file:line report) if any diagram does not parse.
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { JSDOM } from "jsdom";

const dom = new JSDOM("<!doctype html><html><body></body></html>");
globalThis.window = dom.window;
globalThis.document = dom.window.document;
globalThis.DOMParser = dom.window.DOMParser;
const { default: mermaid } = await import("mermaid");
mermaid.initialize({ startOnLoad: false });

const root = process.argv[2] ?? ".";
const skip = new Set(["node_modules", ".git", ".venv", "data", "mlruns", "build"]);

function* markdownFiles(dir) {
  for (const name of readdirSync(dir)) {
    if (skip.has(name)) continue;
    const path = join(dir, name);
    if (statSync(path).isDirectory()) yield* markdownFiles(path);
    else if (name.endsWith(".md")) yield path;
  }
}

let blocks = 0;
const failures = [];
for (const file of markdownFiles(root)) {
  const lines = readFileSync(file, "utf8").split("\n");
  for (let i = 0; i < lines.length; i++) {
    if (lines[i].trim() !== "```mermaid") continue;
    const start = i + 1;
    const body = [];
    for (i = start; i < lines.length && lines[i].trim() !== "```"; i++) body.push(lines[i]);
    blocks++;
    try {
      await mermaid.parse(body.join("\n"));
    } catch (err) {
      failures.push(`${relative(root, file)}:${start}: ${String(err.message ?? err).split("\n")[0]}`);
    }
  }
}

if (failures.length) {
  console.error(`Mermaid: ${failures.length} of ${blocks} diagram(s) failed to parse`);
  for (const f of failures) console.error(`  ${f}`);
  process.exit(1);
}
console.log(`Mermaid: all ${blocks} diagram(s) parse`);
