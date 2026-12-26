// All data comes from the Flask REST API. Text is inserted with textContent
// (never innerHTML) so document/LLM text can't inject markup.

const $ = (id) => document.getElementById(id);
const MAX_QUESTION_CHARS = 2000;
const DEFAULT_FILE_LABEL = "Choose a PDF or drop it here";

async function api(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (_) {
    throw new Error("The server could not be reached. Check that the app is running.");
  }
  let body = {};
  try { body = await response.json(); } catch (_) { /* non-JSON error page */ }
  if (!response.ok) {
    throw new Error(body.error || `Request failed (${response.status})`);
  }
  return body;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function setStatus(message, kind) {
  const status = $("uploadStatus");
  status.textContent = message;
  status.className = "status" + (kind ? " " + kind : "");
}

function emptyItem(text) {
  return el("li", "empty", text);
}

function formatDate(iso) {
  if (!iso) return "";
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? "" : date.toLocaleString();
}

async function loadDocuments() {
  const list = $("documentList");
  list.setAttribute("aria-busy", "true");
  try {
    const { documents } = await api("/api/documents");
    list.replaceChildren();
    if (!documents.length) {
      list.appendChild(emptyItem("Nothing indexed yet. Upload a PDF to start."));
      return;
    }
    for (const doc of documents) {
      const li = el("li");
      const meta = el("div", "doc-meta");
      const badge = el("span", "badge " + (doc.status || ""), doc.status || "unknown");
      meta.append(badge, el("span", "", `${doc.chunk_count} chunks`));
      const uploaded = formatDate(doc.uploaded_at);
      if (uploaded) meta.append(el("span", "", uploaded));
      li.append(el("div", "doc-name", doc.filename), meta);
      list.appendChild(li);
    }
  } catch (err) {
    list.replaceChildren(emptyItem("Could not load documents: " + err.message));
  } finally {
    list.setAttribute("aria-busy", "false");
  }
}

async function loadHistory() {
  const list = $("historyList");
  list.setAttribute("aria-busy", "true");
  try {
    const { queries } = await api("/api/queries");
    list.replaceChildren();
    if (!queries.length) {
      list.appendChild(emptyItem("No questions yet. Your questions and answers will appear here."));
      return;
    }
    for (const item of queries) {
      const li = el("li", "turn");
      const answer = el("div", "turn-a");
      answer.appendChild(el("div", "clamp", item.answer));
      li.append(el("div", "turn-q", item.question), answer);
      const when = formatDate(item.created_at);
      if (when) li.append(el("div", "turn-time", when));
      list.appendChild(li);
    }
  } catch (err) {
    list.replaceChildren(emptyItem("Could not load history: " + err.message));
  } finally {
    list.setAttribute("aria-busy", "false");
  }
}

function renderSources(sources) {
  const list = $("sources");
  list.replaceChildren();
  if (!sources.length) {
    list.appendChild(emptyItem("No passages matched this question, so no answer was generated."));
    return;
  }
  sources.forEach((source, index) => {
    const li = el("li", "source");
    const head = el("div", "source-head");
    const where = el("span", "source-where");
    where.append(el("span", "source-num", String(index + 1)), `${source.filename}, page ${source.page}`);
    head.append(where, el("span", "source-score", "similarity " + Number(source.score).toFixed(3)));
    li.appendChild(head);
    if (source.excerpt) {
      const excerpt = el("p", "source-excerpt");
      excerpt.appendChild(el("mark", "", source.excerpt));   // shown like a highlighted passage
      li.appendChild(excerpt);
    }
    list.appendChild(li);
  });
}

// ---------- upload ----------
function showChosenFile() {
  const file = $("fileInput").files[0];
  $("fileLabel").textContent = file ? file.name : DEFAULT_FILE_LABEL;
}

$("fileInput").addEventListener("change", showChosenFile);

const dropzone = $("dropzone");
["dragenter", "dragover"].forEach((type) =>
  dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.add("is-dragging");
  }));
["dragleave", "drop"].forEach((type) =>
  dropzone.addEventListener(type, () => dropzone.classList.remove("is-dragging")));
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  const files = event.dataTransfer && event.dataTransfer.files;
  if (!files || !files.length) return;
  const transfer = new DataTransfer();
  transfer.items.add(files[0]);
  $("fileInput").files = transfer.files;
  showChosenFile();
});

$("uploadForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = $("fileInput").files[0];
  if (!file) { setStatus("Choose a PDF first.", "err"); return; }
  if (!file.name.toLowerCase().endsWith(".pdf")) { setStatus("Only PDF files are supported.", "err"); return; }

  const passcodeInput = $("passcodeInput");   // only on the page when a passcode is required
  if (passcodeInput && !passcodeInput.value.trim()) { setStatus("Enter the upload passcode.", "err"); return; }

  const formData = new FormData();
  if (passcodeInput) formData.append("passcode", passcodeInput.value);
  formData.append("file", file);
  const button = $("uploadButton");
  button.disabled = true;
  button.textContent = "Indexing...";
  setStatus("Extracting, chunking and embedding. Large PDFs can take a minute.");
  try {
    const result = await api("/api/documents", { method: "POST", body: formData });
    setStatus(`Indexed ${result.filename}: ${result.chunk_count} chunks.`, "ok");
    $("uploadForm").reset();
    showChosenFile();
  } catch (err) {
    setStatus(err.message, "err");
  } finally {
    button.disabled = false;
    button.textContent = "Upload and index";
    loadDocuments();
  }
});

// ---------- ask ----------
$("questionInput").addEventListener("input", () => {
  $("charCount").textContent = `${$("questionInput").value.length} / ${MAX_QUESTION_CHARS}`;
});

$("questionInput").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    $("askForm").requestSubmit();
  }
});

$("askForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = $("questionInput").value.trim();
  const errorEl = $("askError");
  const panel = $("answerPanel");
  errorEl.hidden = true;
  if (!question) {
    errorEl.textContent = "Type a question first.";
    errorEl.hidden = false;
    return;
  }

  const button = $("askButton");
  button.disabled = true;
  button.textContent = "Thinking...";
  panel.hidden = false;
  panel.setAttribute("aria-busy", "true");
  $("answerTitle").textContent = question;
  $("answer").textContent = "Searching your library and writing a grounded answer...";
  $("sources").replaceChildren();
  try {
    const data = await api("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    $("answer").textContent = data.answer;
    renderSources(data.sources || []);
    loadHistory();
  } catch (err) {
    panel.hidden = true;
    errorEl.textContent = err.message;
    errorEl.hidden = false;
  } finally {
    panel.setAttribute("aria-busy", "false");
    button.disabled = false;
    button.textContent = "Ask";
  }
});

loadDocuments();
loadHistory();
