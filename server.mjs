import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT) || 4173;

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.svg': 'image/svg+xml'
};

function inspectAgentFile(relPath) {
  const full = path.join(__dirname, relPath);
  if (!fs.existsSync(full)) {
    return { exists: false, bytes: 0, sha256: null, mtimeMs: 0 };
  }
  try {
    const buf = fs.readFileSync(full);
    const stat = fs.statSync(full);
    const sha256 = crypto.createHash('sha256').update(buf).digest('hex');
    return {
      exists: buf.length > 0,
      bytes: buf.length,
      sha256,
      shortSha: sha256.slice(0, 12),
      mtimeMs: stat.mtimeMs
    };
  } catch (err) {
    return { exists: false, bytes: 0, sha256: null, error: String(err.message || err) };
  }
}

const server = http.createServer((req, res) => {
  const parsedUrl = new URL(req.url || '/', `http://localhost:${PORT}`);
  let pathname = decodeURIComponent(parsedUrl.pathname);

  if (pathname === '/api/status') {
    const payload = {
      astra: inspectAgentFile('workspace_astra/agent.js'),
      neon: inspectAgentFile('workspace_neon/agent.js'),
      astraReportReady: fs.existsSync(path.join(__dirname, 'astra_final_report.txt')),
      neonReportReady: fs.existsSync(path.join(__dirname, 'neon_final_report.txt')),
      timestamp: Date.now()
    };
    res.writeHead(200, {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store'
    });
    res.end(JSON.stringify(payload));
    return;
  }

  if (pathname === '/') pathname = '/index.html';

  const safePath = path.normalize(path.join(__dirname, pathname));
  if (!safePath.startsWith(__dirname)) {
    res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Forbidden');
    return;
  }

  fs.readFile(safePath, (err, data) => {
    if (err) {
      res.writeHead(404, {
        'Content-Type': 'text/plain; charset=utf-8',
        'Cache-Control': 'no-store'
      });
      res.end(`Not found: ${pathname}`);
      return;
    }
    const ext = path.extname(safePath).toLowerCase();
    res.writeHead(200, {
      'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
      'Cache-Control': 'no-store'
    });
    res.end(data);
  });
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(`Tank Battle Arena running at http://localhost:${PORT}`);
});
