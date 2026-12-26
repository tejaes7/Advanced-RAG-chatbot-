// The web page. Text from documents and from the model is always inserted as text, never as HTML.

const $ = id => document.getElementById(id);
const main = $("main");
const EXAMPLE = "about-this-project.md";
const IDEAS = [
  "Why is the re-ranker switched off?",
  "How many of the written answers were right, and what kind of mistakes were left?",
  "Who won the 2022 World Cup?",
];
const KINDS = { pdf: "pdf", html: "html", markdown: "text", text: "text" };

let sources = [];            // every stored document
const off = new Set();       // ids of the documents that are not searched
let busy = false;
let shown = null;            // the answer explained on the right

// ---------------------------------------------------------------- helpers

function make(tag, set = {}, ...inside) {
  const node = Object.assign(document.createElement(tag), set);
  node.append(...inside);
  return node;
}

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  svg.setAttribute("class", "icon"); svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", `#i-${name}`); svg.append(use);
  return svg;
}

async function call(url, options) {
  let reply;
  try { reply = await fetch(url, options); } catch { throw new Error("The app doesn't answer. Is it still running?"); }
  const data = await reply.json().catch(() => null);
  if (!reply.ok) throw new Error(typeof data?.detail === "string" ? data.detail : "That didn't work. Please try again.");
  return data;
}

const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const active = () => sources.filter(s => !off.has(s.doc_id));
const typeOf = id => sources.find(s => s.doc_id === id)?.doc_type;
const place = c => [c.metadata.page_number && `Page ${c.metadata.page_number}`, c.metadata.section, `Passage ${c.chunk_index + 1}`].filter(Boolean).join(", ");
const time = ms => ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
// For reading only: join the broken lines of a PDF, and hide the signs of Markdown.
function flowing(text, type) {
  if (type === "pdf") return text.replace(/([^\n])\n(?!\n)/g, "$1 ");
  if (type !== "markdown") return text;
  return text.replace(/!\[[^\]]*\]\([^)]*\)/g, "").replace(/\[([^\]]*)\]\([^)]*\)/g, "$1").replace(/\*\*|`/g, "")
    .replace(/^\|[\s:|-]+\|$\n?/gm, "").replace(/^\|(.*)\|$/gm, (_, row) => row.split("|").map(cell => cell.trim()).join(" · "))
    .replace(/^#+ /gm, "").replace(/^- /gm, "• ").replace(/\n{3,}/g, "\n\n");
}

// ---------------------------------------------------------------- sources

async function loadSources() {
  sources = await call("/documents");
  const known = new Set(sources.map(s => s.doc_id));
  off.forEach(id => known.has(id) || off.delete(id));
  $("sources").replaceChildren(...sources.map(sourceRow));
  $("noSources").hidden = sources.length > 0;
  $("allRow").hidden = sources.length < 2;
  $("example").hidden = sources.some(s => s.source === EXAMPLE);
  refresh();
}

function sourceRow(s) {
  const size = s.pages ? count(s.pages, "page") : count(s.chunks, "passage");
  const box = make("input", { type: "checkbox", checked: !off.has(s.doc_id), title: "Search in this source" });
  box.setAttribute("aria-label", `Search in ${s.source}`);
  box.onchange = () => { box.checked ? off.delete(s.doc_id) : off.add(s.doc_id); refresh(); };
  const open = make("button", { className: "open", title: s.source, onclick: () => read(s.doc_id) },
    make("span", { className: "name", textContent: s.source }),
    make("span", { className: "soft small", textContent: s.edition === "v1" ? size : `${size}, ${s.edition}` }));
  const remove = make("button", { className: "round", title: "Remove", onclick: () => askRemove(row, s) }, icon("trash"));
  remove.setAttribute("aria-label", `Remove ${s.source}`);
  const row = make("li", { className: "source" }, make("span", { className: "kind" }, icon(KINDS[s.doc_type])), open, remove, box);
  return row;
}

function askRemove(row, s) {
  const yes = make("button", { textContent: "Remove", onclick: async () => {
    try { await call(`/documents/${encodeURIComponent(s.doc_id)}`, { method: "DELETE" }); } catch (error) { row.replaceChildren(make("span", { className: "sure", textContent: error.message })); return; }
    loadSources();
  } });
  const no = make("button", { textContent: "Keep", onclick: () => row.replaceWith(sourceRow(s)) });
  row.replaceChildren(make("span", { className: "sure" }, make("span", { textContent: `Remove ${s.source}?` }), yes, no));
  no.focus();
}

// Everything that depends on which sources exist and which are ticked.
function refresh() {
  const n = active().length;
  $("all").checked = n === sources.length;
  $("all").indeterminate = n > 0 && n < sources.length;
  $("count").textContent = count(n, "source");
  $("send").disabled = busy || !n;
  $("fresh").disabled = busy || !$("thread").children.length;
  $("question").placeholder = !sources.length ? "Add a source to start" : n ? "Ask about your sources" : "Select a source to ask about";
  $("introTitle").textContent = sources.length ? "What do you want to know?" : "Add your documents, then ask them anything";
  $("introText").textContent = sources.length
    ? `The answer comes only from your ${sources.length === 1 ? "source" : `${sources.length} sources`}, with the passage behind it.`
    : "Every answer comes only from your sources and shows the passage behind it.";
  const ideas = active().some(s => s.source === EXAMPLE) ? IDEAS.map(text => make("button", { textContent: text, onclick: () => ask(text) })) : [];
  $("ideas").replaceChildren(...sources.length ? ideas : [make("button", { textContent: "Add sources", className: "pill solid", onclick: openAdder })]);
}

$("all").onchange = () => {
  sources.forEach(s => $("all").checked ? off.delete(s.doc_id) : off.add(s.doc_id));
  $("sources").replaceChildren(...sources.map(sourceRow));
  refresh();
};

// ---------------------------------------------------------------- reading a source

// Neighbouring passages share some text. Put them back together and remember where each one sits.
function join(passages, type) {
  let text = "";
  const spans = new Map();
  for (const p of passages) {
    const piece = flowing(p.text, type);
    let shared = Math.min(text.length, piece.length);
    while (shared > 0 && !text.endsWith(piece.slice(0, shared))) shared--;
    if (shared < 12) { shared = 0; if (text) text += "\n\n"; }
    const start = text.length - shared;
    text += piece.slice(shared);
    spans.set(p.chunk_id, [start, start + piece.length]);
  }
  return { text, spans };
}

async function read(docId, chunkId = null) {
  const source = sources.find(s => s.doc_id === docId);
  $("readerTitle").textContent = source?.source ?? "Removed source";
  $("listBar").hidden = $("list").hidden = true;
  $("readerBar").hidden = $("reader").hidden = false;
  main.classList.add("reading"); main.classList.remove("left-shut");
  if (narrow.matches) main.classList.add("right-shut");
  tab("sources");
  let passages;
  try { passages = await call(`/documents/${encodeURIComponent(docId)}`); }
  catch (error) { $("readerText").replaceChildren(make("p", { textContent: error.message })); return; }
  const pages = new Map();
  for (const p of passages) {
    const title = [p.page_number && `Page ${p.page_number}`, p.section].filter(Boolean).join(", ");
    if (!pages.has(title)) pages.set(title, []);
    pages.get(title).push(p);
  }
  let target = null;
  const nodes = [];
  for (const [title, group] of pages) {
    const { text, spans } = join(group, source?.doc_type);
    const [from, to] = spans.get(chunkId) ?? [0, 0];
    if (title) nodes.push(make("h3", { textContent: title }));
    const inside = [text.slice(0, from)];
    if (to) inside.push(target = make("mark", { textContent: text.slice(from, to) }));
    nodes.push(make("p", {}, ...inside, text.slice(to)));
  }
  $("readerText").replaceChildren(...nodes);
  $("reader").scrollTop = target ? target.getBoundingClientRect().top - $("reader").getBoundingClientRect().top + $("reader").scrollTop - 70 : 0;
  $("reader").focus({ preventScroll: true });
}

function closeReader() {
  $("listBar").hidden = $("list").hidden = false;
  $("readerBar").hidden = $("reader").hidden = true;
  main.classList.remove("reading");
  document.querySelectorAll(".cite.on").forEach(n => n.classList.remove("on"));
}
$("back").onclick = closeReader;

// ---------------------------------------------------------------- the answer

// The model may write **bold**, `code` and lists. Only those become real elements.
function written(text) {
  const parts = line => line.split(/(\*\*.+?\*\*|`[^`]+`)/).map(part =>
    /^\*\*.+\*\*$/.test(part) ? make("strong", { textContent: part.slice(2, -2) })
      : /^`.+`$/.test(part) ? make("code", { textContent: part.slice(1, -1) }) : part);
  const nodes = [];
  let list = null;
  for (const line of text.split("\n").map(l => l.trim()).filter(Boolean)) {
    const item = line.match(/^(?:([*•-])|\d+[.)])\s+(.*)/);
    if (!item) { list = null; nodes.push(make("p", {}, ...parts(line.replace(/^#+\s+/, "")))); continue; }
    const tag = item[1] ? "UL" : "OL";
    if (list?.tagName !== tag) nodes.push(list = make(tag));
    list.append(make("li", {}, ...parts(item[2])));
  }
  return nodes;
}

function answerNodes(data) {
  const passages = new Map(data.retrieved_chunks.map(c => [c.chunk_id, c]));  // every source is one of these
  const body = make("div", { className: "answer" }, ...written(data.answer));
  const last = body.lastElementChild;
  const end = last.lastElementChild?.tagName === "LI" ? last.lastElementChild : last;
  data.citations.forEach((c, i) => end.append(cite(i + 1, passages.get(c.chunk_id))));
  const copy = make("button", { className: "pill", onclick: async () => {
    await navigator.clipboard.writeText(data.answer);
    copy.lastChild.textContent = "Copied"; setTimeout(() => { copy.lastChild.textContent = "Copy"; }, 1500);
  } }, icon("copy"), "Copy");
  const how = make("button", { className: "pill", onclick: () => { explain(data, how); openRight(); tab("how"); } }, icon("search"), "How it was found");
  const nodes = [body, make("div", { className: "actions" }, copy, how)];
  if (data.insufficient_context) nodes.unshift(make("div", { className: "note" }, icon("info"), "Your sources don't fully answer this."));
  return { nodes, how };
}

function cite(number, passage) {
  const button = make("button", { className: "cite", textContent: number });
  button.setAttribute("aria-label", `Source ${number}: ${passage.metadata.source}, ${place(passage)}`);
  button.onclick = () => {
    hidePeek();
    document.querySelectorAll(".cite.on").forEach(n => n.classList.remove("on"));
    button.classList.add("on");
    read(passage.doc_id, passage.chunk_id);
  };
  button.onmouseenter = button.onfocus = () => showPeek(button, passage);
  button.onmouseleave = button.onblur = hidePeek;
  return button;
}

function showPeek(button, c) {
  const box = $("peek"), at = button.getBoundingClientRect();
  box.replaceChildren(make("strong", { textContent: c.metadata.source }), make("span", { className: "soft small", textContent: place(c) }),
    make("p", { textContent: flowing(c.text, typeOf(c.doc_id) ?? c.metadata.doc_type) }));
  box.hidden = false;
  const { width, height } = box.getBoundingClientRect();
  box.style.left = `${Math.max(12, Math.min(at.left - 24, innerWidth - width - 12))}px`;
  box.style.top = `${at.top - height - 8 > 8 ? at.top - height - 8 : at.bottom + 8}px`;
}
function hidePeek() { $("peek").hidden = true; }

async function ask(text) {
  const question = text.trim();
  if (busy || !active().length) return;
  if (question.length < 3) { $("question").focus(); return; }
  busy = true; refresh(); tab("chat");
  $("question").value = ""; grow();
  $("intro").hidden = true;
  const slot = make("div", {}, make("div", { className: "wait" }, make("span", { className: "dots" }, make("i"), make("i"), make("i")), "Reading your sources"));
  const asked = make("div", { className: "asked", textContent: question });
  $("thread").append(asked, slot);
  $("chat").scrollTop = $("chat").scrollHeight;
  try {
    const chosen = active();
    const body = { question };
    if (chosen.length < sources.length) body.doc_ids = chosen.map(s => s.doc_id);
    const data = await call("/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const { nodes, how } = answerNodes(data);
    slot.replaceChildren(...nodes);
    explain(data, how);
  } catch (error) {
    slot.replaceChildren(make("div", { className: "note" }, icon("info"), error.message),
      make("div", { className: "actions" }, make("button", { className: "pill", onclick: () => { asked.remove(); slot.remove(); ask(question); } }, icon("fresh"), "Try again")));
  }
  busy = false; refresh();
  // Show the question at the top, so a long answer is read from its start.
  $("chat").scrollTop += asked.getBoundingClientRect().top - $("chat").getBoundingClientRect().top - 20;
}

// ---------------------------------------------------------------- how it was found

function explain(data, button) {
  shown?.setAttribute("aria-pressed", "false");
  shown = button; button.setAttribute("aria-pressed", "true");
  const cited = new Map(data.citations.map((c, i) => [c.chunk_id, i + 1]));
  const t = data.timings_ms;
  const step = (title, ms, ...inside) => make("section", { className: "step" }, make("h3", {}, title, make("span", { textContent: ms == null ? "" : time(ms) })), ...inside);
  const score = (name, value) => value == null ? make("span", { textContent: `${name}: not in the top 20` }) : make("span", {}, `${name} `, make("b", { textContent: value.toFixed(2) }));
  const hits = data.retrieved_chunks.map((c, i) => make("li", {}, make("button", { className: "hit", title: "Read this passage", onclick: () => read(c.doc_id, c.chunk_id) },
    make("span", { className: "rank", textContent: i + 1 }), make("span", { className: "name", textContent: c.metadata.source }),
    make("span", cited.has(c.chunk_id) ? { className: "used", textContent: `Source ${cited.get(c.chunk_id)}` } : {}),
    make("span", { className: "where soft small", textContent: place(c) }),
    make("span", { className: "scores" }, score("Meaning", c.vector_score), score("Words", c.fts_score)))));
  const nodes = [
    step(data.subqueries_used.length > 1 ? "1. Split the question" : "1. Prepared the question", t.decompose,
      make("ul", {}, ...data.subqueries_used.map(q => make("li", { className: "query", textContent: q })))),
    step("2. Searched in two ways", t.retrieve, make("p", { className: "soft small", textContent: "Meaning is how close a passage is to the question; 1 is identical. Words counts shared words, and rare words count more. The scores can't be compared, so the two lists are merged by rank." })),
  ];
  if (t.rerank != null) nodes.push(step("Re-ranked the passages", t.rerank));
  nodes.push(step(`3. Kept the best ${data.retrieved_chunks.length}`, null, make("ul", {}, ...hits)));
  if (t.generate != null) nodes.push(step("4. Wrote the answer", t.generate, make("p", { className: "soft small", textContent: data.citations.length ? `Gemini read these passages and used ${data.citations.length} of them.` : "Gemini read these passages and used none of them." })));
  $("how").replaceChildren(make("div", { className: "steps" }, ...nodes));
  $("how").scrollTop = 0;
}

// ---------------------------------------------------------------- adding sources

function openAdder() { $("uploads").replaceChildren(); $("adder").showModal(); }

async function upload(file, name) {
  const state = make("span", { textContent: "Reading…" });
  const line = make("li", {}, make("span", { textContent: name }), state);
  $("uploads").append(line);
  const form = new FormData();
  form.append("file", file, name);
  try {
    const done = await call("/documents", { method: "POST", body: form });
    state.textContent = done.skipped ? "Already here" : "Added";
    await loadSources();
  } catch (error) { line.className = "bad"; state.textContent = error.message; }
}

// One after the other: reading a large file already uses the whole processor.
async function uploadAll(files) {
  $("choose").disabled = $("example").disabled = true;
  for (const file of files) await upload(file, file.name);
  $("choose").disabled = $("example").disabled = false;
}

document.querySelectorAll("[data-add]").forEach(b => { b.onclick = openAdder; });
$("adderClose").onclick = $("done").onclick = () => $("adder").close();
$("adder").onclick = e => { if (e.target === $("adder")) $("adder").close(); };
$("choose").onclick = () => $("files").click();
$("files").onchange = e => { uploadAll([...e.target.files]); e.target.value = ""; };
$("example").onclick = async () => {
  const reply = await fetch("/example").catch(() => null);
  if (reply?.ok) uploadAll([new File([await reply.blob()], EXAMPLE)]);
};
// Files can be dropped anywhere in the window.
addEventListener("dragover", e => { if (!e.dataTransfer.types.includes("Files")) return; e.preventDefault(); if (!$("adder").open) openAdder(); $("drop").classList.add("over"); });
addEventListener("dragleave", e => { if (!e.relatedTarget) $("drop").classList.remove("over"); });
addEventListener("drop", e => { if (!e.dataTransfer.files.length) return; e.preventDefault(); $("drop").classList.remove("over"); uploadAll([...e.dataTransfer.files]); });

// ---------------------------------------------------------------- the window

function tab(name) {
  main.dataset.tab = name;
  document.querySelectorAll(".tabs button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.to === name)));
}
document.querySelectorAll(".tabs button").forEach(b => { b.onclick = () => tab(b.dataset.to); });

const narrow = matchMedia("(max-width: 1180px)");
function openRight() { main.classList.remove("right-shut"); if (narrow.matches) closeReader(); }
$("shutLeft").onclick = () => main.classList.toggle("left-shut");
$("shutRight").onclick = () => main.classList.contains("right-shut") ? openRight() : main.classList.add("right-shut");
narrow.onchange = () => main.classList.toggle("right-shut", narrow.matches);
main.classList.toggle("right-shut", narrow.matches);

function grow() { const q = $("question"); q.style.height = "36px"; q.style.height = `${Math.min(q.scrollHeight, 160)}px`; }
$("question").oninput = grow;
$("question").onkeydown = e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask($("question").value); } };
$("form").onsubmit = e => { e.preventDefault(); ask($("question").value); };
$("fresh").onclick = () => {
  if (busy) return;
  $("thread").replaceChildren(); $("intro").hidden = false; $("fresh").disabled = true; shown = null; closeReader();
  $("how").replaceChildren(make("p", { className: "empty", textContent: "Ask a question to see what was searched, which passages came up, and which ones the answer uses." }));
};
$("chat").onscroll = hidePeek;

const root = document.documentElement;
try { const saved = localStorage.getItem("theme"); if (saved) root.dataset.theme = saved; } catch { /* private window */ }
$("theme").onclick = () => {
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try { localStorage.setItem("theme", root.dataset.theme); } catch { /* private window */ }
};

tab("chat");
refresh();
loadSources().catch(error => { $("noSources").hidden = false; $("noSources").textContent = error.message; });
