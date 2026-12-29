import { execFile } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT_DIR = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 3000);

const EXCLUDED_TOP_LEVEL = new Set([
  '.aistudio',
  '.git',
  'node_modules',
  'package.json',
  'package-lock.json',
  'server.mjs',
  'metadata.json',
]);

function walkRepoFiles(dir = ROOT_DIR, relBase = '') {
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  const results = [];
  for (const entry of entries) {
    if (relBase === '' && EXCLUDED_TOP_LEVEL.has(entry.name)) continue;
    if (entry.name === '__pycache__' || entry.name === '.ipynb_checkpoints') continue;
    const relPath = relBase ? `${relBase}/${entry.name}` : entry.name;
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkRepoFiles(fullPath, relPath));
    } else if (entry.isFile()) {
      const stat = fs.statSync(fullPath);
      results.push({ path: relPath, size: stat.size });
    }
  }
  return results.sort((a, b) => a.path.localeCompare(b.path));
}

function resolveSafeRepoFile(relPath) {
  if (!relPath || typeof relPath !== 'string') return null;
  const normalized = path.posix.normalize(relPath).replace(/^\/+/, '');
  if (normalized.startsWith('..') || path.isAbsolute(normalized)) return null;
  const topSegment = normalized.split('/')[0];
  if (EXCLUDED_TOP_LEVEL.has(topSegment)) return null;

  const fullPath = path.resolve(ROOT_DIR, normalized);
  if (!fullPath.startsWith(ROOT_DIR + path.sep)) return null;
  if (!fs.existsSync(fullPath) || !fs.statSync(fullPath).isFile()) return null;
  return { fullPath, relPath: normalized };
}

function sendJson(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
  });
  res.end(body);
}

const INDEX_HTML = `<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Motor Fault Diagnosis — Academic Companion Repository</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet" />
  <style>
    *, *::before, *::after { box-sizing: border-box; }
    body { margin: 0; font-family: "IBM Plex Sans", system-ui, sans-serif; color: #0f172a; background: #ffffff; }
    header { position: sticky; top: 0; z-index: 10; height: 56px; border-bottom: 1px solid #e2e8f0; background: #ffffff; display: flex; align-items: center; justify-content: space-between; padding: 0 24px; gap: 16px; }
    .brand { font-family: "IBM Plex Mono", monospace; font-size: 14px; font-weight: 600; color: #0f172a; white-space: nowrap; }
    .meta { font-family: "IBM Plex Mono", monospace; font-size: 11px; color: #64748b; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .btn { display: inline-flex; align-items: center; gap: 8px; padding: 7px 14px; font-size: 12px; font-weight: 500; font-family: "IBM Plex Sans", sans-serif; border: 1px solid #cbd5e1; background: #ffffff; color: #0f172a; cursor: pointer; text-decoration: none; white-space: nowrap; }
    .btn:hover { background: #f8fafc; border-color: #94a3b8; }
    .btn-primary { background: #2563eb; border-color: #2563eb; color: #ffffff; }
    .btn-primary:hover { background: #1d4ed8; border-color: #1d4ed8; }
    main { max-width: 1320px; margin: 0 auto; padding: 24px; }
    .hero { border-bottom: 1px solid #e2e8f0; padding-bottom: 20px; margin-bottom: 20px; }
    .eyebrow { font-family: "IBM Plex Mono", monospace; font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #2563eb; margin: 0 0 8px; }
    h1 { font-size: 22px; line-height: 1.3; margin: 0 0 8px; font-weight: 700; }
    .authors { font-family: "IBM Plex Mono", monospace; font-size: 12px; color: #475569; margin: 0; }
    .grid { display: grid; grid-template-columns: 310px 1fr; border: 1px solid #e2e8f0; min-height: 620px; }
    @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
    aside { border-right: 1px solid #e2e8f0; background: #f8fafc; overflow-y: auto; max-height: 70vh; }
    .aside-head { padding: 10px 14px; border-bottom: 1px solid #e2e8f0; font-family: "IBM Plex Mono", monospace; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b; display: flex; justify-content: space-between; }
    .file-btn { width: 100%; text-align: left; border: 0; border-bottom: 1px solid #f1f5f9; background: transparent; padding: 8px 14px; font-family: "IBM Plex Mono", monospace; font-size: 12px; color: #334155; cursor: pointer; display: flex; justify-content: space-between; gap: 8px; }
    .file-btn:hover { background: #f1f5f9; }
    .file-btn.active { background: #eff6ff; color: #1d4ed8; font-weight: 600; }
    .file-size { color: #94a3b8; font-size: 11px; flex-shrink: 0; }
    .viewer { display: flex; flex-direction: column; min-width: 0; }
    .viewer-bar { padding: 10px 16px; border-bottom: 1px solid #e2e8f0; background: #f8fafc; display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
    .viewer-path { font-family: "IBM Plex Mono", monospace; font-size: 12px; font-weight: 600; color: #0f172a; }
    .viewer-actions { display: flex; gap: 8px; }
    pre { margin: 0; padding: 16px; font-family: "IBM Plex Mono", monospace; font-size: 12px; line-height: 1.55; overflow: auto; max-height: 64vh; color: #1e293b; background: #ffffff; }
    .notice { font-family: "IBM Plex Mono", monospace; font-size: 11px; color: #059669; }
  </style>
</head>
<body>
  <header>
    <div class="brand">motor-fd · Companion Repository</div>
    <div class="meta">DOI 10.5281/zenodo.25446203 · MIT (Code) · CC-BY-4.0 (Paper)</div>
    <a class="btn btn-primary" href="/api/download-zip" download="motor-fd-companion-repo.zip">Download Clean Repo (.zip)</a>
  </header>
  <main>
    <section class="hero">
      <p class="eyebrow">Academic Companion Repository · Live File Browser</p>
      <h1>Data-Efficient and Load-Invariant Motor Fault Diagnosis via Frozen Time-Series Foundation Models, Time-Frequency Fusion, and Correlation Alignment</h1>
      <p class="authors">Mohammadreza Hiedary (First Author, Shahid Chamran University of Ahvaz) · Hossein Harizavian (Second Author, Alumni, Shahid Chamran University of Ahvaz, Iran)</p>
    </section>
    <section class="grid">
      <aside>
        <div class="aside-head"><span>Repository Files</span><span id="fileCount">0</span></div>
        <div id="fileList"></div>
      </aside>
      <div class="viewer">
        <div class="viewer-bar">
          <span class="viewer-path" id="activePath">README.md</span>
          <div class="viewer-actions">
            <span class="notice" id="copyNotice"></span>
            <button class="btn" id="copyBtn" type="button">Copy</button>
            <a class="btn" id="downloadFileBtn" href="/api/file?path=README.md&download=1">Download</a>
          </div>
        </div>
        <pre id="fileContent">Loading...</pre>
      </div>
    </section>
  </main>
  <script>
    let activeText = "";
    let activePath = "README.md";
    const listEl = document.getElementById("fileList");
    const countEl = document.getElementById("fileCount");
    const pathEl = document.getElementById("activePath");
    const contentEl = document.getElementById("fileContent");
    const dlBtn = document.getElementById("downloadFileBtn");
    const copyBtn = document.getElementById("copyBtn");
    const noticeEl = document.getElementById("copyNotice");

    function fmtBytes(n) {
      return n < 1024 ? n + " B" : (n / 1024).toFixed(1) + " KB";
    }

    async function loadFile(relPath) {
      activePath = relPath;
      pathEl.textContent = relPath;
      dlBtn.href = "/api/file?path=" + encodeURIComponent(relPath) + "&download=1";
      contentEl.textContent = "Loading " + relPath + "...";
      for (const b of listEl.querySelectorAll(".file-btn")) {
        b.classList.toggle("active", b.dataset.path === relPath);
      }
      const res = await fetch("/api/file?path=" + encodeURIComponent(relPath));
      activeText = res.ok ? await res.text() : "Failed to load file.";
      contentEl.textContent = activeText;
    }

    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(activeText);
        noticeEl.textContent = "Copied";
        setTimeout(() => { noticeEl.textContent = ""; }, 1600);
      } catch {
        noticeEl.textContent = "Use Download";
      }
    });

    async function init() {
      const res = await fetch("/api/files");
      const files = await res.json();
      countEl.textContent = files.length + " files";
      listEl.innerHTML = "";
      for (const f of files) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "file-btn";
        btn.dataset.path = f.path;
        const nameSpan = document.createElement("span");
        nameSpan.textContent = f.path;
        const sizeSpan = document.createElement("span");
        sizeSpan.className = "file-size";
        sizeSpan.textContent = fmtBytes(f.size);
        btn.appendChild(nameSpan);
        btn.appendChild(sizeSpan);
        btn.addEventListener("click", () => loadFile(f.path));
        listEl.appendChild(btn);
      }
      const initial = files.find(f => f.path === "README.md") || files[0];
      if (initial) loadFile(initial.path);
    }
    init();
  </script>
</body>
</html>`;

const server = http.createServer((req, res) => {
  const url = new URL(req.url || '/', `http://localhost:${PORT}`);

  if (url.pathname === '/' || url.pathname === '/index.html') {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(INDEX_HTML);
    return;
  }

  if (url.pathname === '/api/files') {
    sendJson(res, 200, walkRepoFiles());
    return;
  }

  if (url.pathname === '/api/file') {
    const resolved = resolveSafeRepoFile(url.searchParams.get('path') || '');
    if (!resolved) {
      sendJson(res, 404, { error: 'File not found' });
      return;
    }
    const data = fs.readFileSync(resolved.fullPath);
    const headers = { 'Content-Type': 'text/plain; charset=utf-8' };
    if (url.searchParams.get('download') === '1') {
      headers['Content-Disposition'] = `attachment; filename="${path.basename(resolved.relPath)}"`;
    }
    res.writeHead(200, headers);
    res.end(data);
    return;
  }

  if (url.pathname === '/api/download-zip') {
    const files = walkRepoFiles().map((f) => f.path);
    const pyScript = `
import io, json, sys, zipfile
root = sys.argv[1]
files = json.loads(sys.argv[2])
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
    for rel in files:
        zf.write(root + "/" + rel, arcname="motor-fd-companion-repo/" + rel)
sys.stdout.buffer.write(buf.getvalue())
`;
    execFile(
      'python3',
      ['-c', pyScript, ROOT_DIR, JSON.stringify(files)],
      { encoding: 'buffer', maxBuffer: 50 * 1024 * 1024 },
      (err, stdout) => {
        if (err) {
          sendJson(res, 500, { error: 'Failed to generate ZIP archive' });
          return;
        }
        res.writeHead(200, {
          'Content-Type': 'application/zip',
          'Content-Disposition': 'attachment; filename="motor-fd-companion-repo.zip"',
          'Content-Length': stdout.length,
        });
        res.end(stdout);
      }
    );
    return;
  }

  sendJson(res, 404, { error: 'Not found' });
});

server.listen(PORT, '0.0.0.0', () => {
  console.log(`Companion repository preview server listening on http://0.0.0.0:${PORT}`);
});
