/* ─────────────────────────
   tokens.js — Tokens page
────────────────────────── */

let currentUser = null;

function toast(msg, type = 'info') {
  const c = document.querySelector('#confirm-delete-dialog[open] [data-dialog-toasts]')
    || document.querySelector('#session-results[open] [data-dialog-toasts]')
    || document.getElementById('toasts');
  const t = document.createElement('div');
  t.className = `toast toast-${type}`;
  t.textContent = msg;
  c.appendChild(t);
  setTimeout(() => t.remove(), 5000);
}

function esc(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

async function init() {
  currentUser = await requireAuth();
  if (!currentUser) return;
  document.getElementById('nav-user').textContent = currentUser;
  loadTokens();
  loadSessions();
}

async function loadTokens() {
  try {
    const res = await fetch('/api/tokens');
    if (res.status === 401) { window.location.replace('/static/login.html'); return; }
    if (!res.ok) throw new Error(await res.text());
    renderTokens(await res.json());
  } catch (err) {
    document.getElementById('token-body').innerHTML =
      `<tr><td colspan="6" style="text-align:center;color:var(--red);padding:2rem">${esc(err.message)}</td></tr>`;
  }
}

function renderTokens(tokens) {
  if (!tokens.length) {
    document.getElementById('token-body').innerHTML =
      `<tr><td colspan="6" style="text-align:center;color:var(--text-dim);padding:3rem">
        No tokens yet. Enter an agent name above and click <strong>Generate</strong>.
      </td></tr>`;
    return;
  }

  document.getElementById('token-body').innerHTML = tokens.map(t => {
    const date = t.created_at ? new Date(t.created_at).toLocaleString() : '—';
    const models = t.models.length
      ? t.models.map(m => `<span class="badge badge-cap" style="font-size:.7rem">${esc(m)}</span>`).join(' ')
      : '<span style="color:var(--text-dim)">—</span>';
    return `
      <tr>
        <td style="font-weight:600;color:var(--cyan)">${esc(t.agent_name)}</td>
        <td>
          <div style="display:flex;align-items:center;gap:.5rem">
            <code id="tok-${esc(t.token.slice(0,8))}"
              style="font-family:var(--font-data);font-size:.78rem;color:var(--text-dim);word-break:break-all">
              ${esc(t.token)}
            </code>
            <button type="button" class="btn btn-sm" style="flex-shrink:0"
              data-copy="${esc(t.token)}">Copy</button>
          </div>
        </td>
        <td style="font-size:.82rem;color:var(--text-dim)">${date}</td>
        <td style="text-align:center;font-family:var(--font-data);font-size:.85rem">${t.evaluation_count}</td>
        <td style="font-size:.8rem">${models}</td>
        <td><div class="row-actions">${deleteButton('agent', t.token)}</div></td>
      </tr>
    `;
  }).join('');
}

async function requestToken() {
  const agentName = document.getElementById('agent-name').value.trim();
  const errEl = document.getElementById('req-error');
  errEl.style.display = 'none';

  if (!agentName) {
    errEl.textContent = 'Please enter an agent name.';
    errEl.style.display = 'block';
    return;
  }

  const btn = document.getElementById('req-btn');
  btn.disabled = true;
  btn.textContent = 'Generating…';

  try {
    const res = await fetch('/api/tokens', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ agent_name: agentName }),
    });
    const data = await res.json();
    if (!res.ok) {
      errEl.textContent = data.detail || JSON.stringify(data);
      errEl.style.display = 'block';
      return;
    }
    document.getElementById('agent-name').value = '';
    toast(`Token created for "${agentName}"`, 'success');
    loadTokens();
  } catch (err) {
    errEl.textContent = `Error: ${err.message}`;
    errEl.style.display = 'block';
  } finally {
    btn.disabled = false;
    btn.textContent = 'Generate';
  }
}

function copyValue(value, btn) {
  navigator.clipboard.writeText(value).then(() => {
    const orig = btn.textContent;
    btn.textContent = 'Copied!';
    setTimeout(() => { btn.textContent = orig; }, 2000);
  });
}

init();

async function loadSessions() {
  try {
    const res = await fetch('/api/sessions');
    if (res.status === 401) { window.location.replace('/static/login.html'); return; }
    if (!res.ok) throw new Error(await res.text());
    renderSessions(await res.json());
  } catch (err) {
    document.getElementById('session-body').innerHTML =
      `<tr><td colspan="8" style="text-align:center;color:var(--red);padding:2rem">${esc(err.message)}</td></tr>`;
  }
}

function renderSessions(sessions) {
  if (!sessions.length) {
    document.getElementById('session-body').innerHTML =
      `<tr><td colspan="8" style="text-align:center;color:var(--text-dim);padding:3rem">
        No sessions yet. Run an evaluation to see results here.
      </td></tr>`;
    return;
  }

  document.getElementById('session-body').innerHTML = sessions.map(s => {
    const date = s.created_at ? new Date(s.created_at).toLocaleString() : '—';
    const score = s.weighted_score != null ? (s.weighted_score * 100).toFixed(1) + '%' : '—';
    const models = s.models.length
      ? s.models.map(m => `<span class="badge badge-cap" style="font-size:.7rem">${esc(m)}</span>`).join(' ')
      : '<span style="color:var(--text-dim)">—</span>';
    const shortId = s.session_id.length > 16 ? s.session_id.slice(0, 14) + '…' : s.session_id;
    const sidEsc = esc(s.session_id);
    const agentEsc = esc(s.agent_name);
    return `
      <tr>
        <td>
          <div style="display:flex;align-items:center;gap:.4rem">
            <code style="font-family:var(--font-data);font-size:.78rem;color:var(--text-dim)" title="${sidEsc}">${esc(shortId)}</code>
            <button class="btn btn-sm" style="flex-shrink:0;padding:.15rem .45rem;font-size:.7rem"
              data-copy="${sidEsc}">Copy</button>
          </div>
        </td>
        <td style="font-weight:600;color:var(--cyan)">${agentEsc}</td>
        <td style="text-align:center;font-family:var(--font-data);font-size:.85rem">${s.question_count}</td>
        <td style="text-align:center;font-family:var(--font-data);font-size:.85rem">${s.eval_count}</td>
        <td style="font-family:var(--font-data);font-size:.85rem;color:var(--cyan)">${score}</td>
        <td style="font-size:.8rem">${models}</td>
        <td style="font-size:.82rem;color:var(--text-dim)">${date}</td>
        <td><div class="row-actions">
          <button type="button" class="btn btn-sm" data-results-session="${encodeURIComponent(s.session_id)}"
            ${s.eval_count ? '' : 'disabled'}>Results</button>
          <button type="button" class="btn btn-sm" data-csv-session="${sidEsc}">CSV</button>
          ${deleteButton('session', s.session_id)}
        </div></td>
      </tr>
    `;
  }).join('');
}

const resultsDialog = document.getElementById('session-results');
const resultsTable = document.getElementById('session-results-table');
const resultsBody = document.getElementById('session-results-body');
const resultsStatus = document.getElementById('session-results-status');
let resultsRequest = 0;

document.getElementById('session-body').addEventListener('click', event => {
  const csv = event.target.closest('button[data-csv-session]');
  if (csv) {
    downloadSessionCSV(csv.dataset.csvSession, csv.closest('tr').cells[1].textContent);
    return;
  }
  const button = event.target.closest('button[data-results-session]');
  if (!button) return;
  const session = button.dataset.resultsSession;
  resultsDialog.dataset.session = session;
  resultsDialog.showModal();
  loadSessionResults(session);
});

async function loadSessionResults(session) {
  const request = ++resultsRequest;
  resultsStatus.textContent = 'Loading results…';
  resultsTable.hidden = true;
  try {
    const response = await fetch(`/api/sessions/${session}/results`);
    if (response.status === 401) { window.location.replace('/static/login.html'); return; }
    if (!response.ok) throw new Error('Unable to load evaluation results.');
    const results = await response.json();
    if (request !== resultsRequest || !resultsDialog.open) return;
    resultsBody.innerHTML = results.map(result => `
      <tr>
        <td>${esc(result.question_id)}</td>
        <td>${esc(result.mode)}</td>
        <td>${esc(result.model_name)}</td>
        <td>${(result.score * 100).toFixed(1)}%</td>
        <td>${esc(new Date(result.created_at).toLocaleString())}</td>
        <td><div class="row-actions">${deleteButton('result', result.id)}</div></td>
      </tr>`).join('');
    resultsTable.hidden = results.length === 0;
    resultsStatus.textContent = results.length ? '' : 'No evaluation results remain in this session.';
  } catch (err) {
    if (request === resultsRequest) resultsStatus.textContent = err.message;
  }
}

const deleteDialog = document.getElementById('confirm-delete-dialog');
const deleteForm = document.getElementById('confirm-delete-form');
const cancelDelete = document.getElementById('cancel-delete');
const confirmDelete = document.getElementById('confirm-delete');
let activeDelete = null;

const deleteDetails = {
  agent: ['Agent', 'This revokes the agent token and permanently removes its sessions and evaluation results.'],
  session: ['Session', 'This permanently removes the session, its runs, and its evaluation results.'],
  result: ['Result', 'This permanently removes the evaluation result and updates session and leaderboard scores.'],
};

function deleteButton(kind, key) {
  return `<button type="button" class="btn btn-sm btn-danger-ghost" data-delete-kind="${kind}"
    data-delete-key="${esc(key)}" aria-label="Delete ${kind}">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"
      stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M4 7h16M9 7V4h6v3m3 0-1 13H7L6 7m4 4v5m4-5v5"/>
    </svg>Delete</button>`;
}

document.addEventListener('click', event => {
  const copy = event.target.closest('button[data-copy]');
  if (copy) {
    copyValue(copy.dataset.copy, copy);
    return;
  }
  const button = event.target.closest('button[data-delete-kind]');
  if (!button) return;

  const { deleteKind: kind, deleteKey: key } = button.dataset;
  const [label, impact] = deleteDetails[kind];
  const id = encodeURIComponent(key);
  const session = resultsDialog.dataset.session;
  const url = {
    agent: `/api/tokens/${id}`,
    session: `/api/sessions/${id}`,
    result: `/api/sessions/${session}/results/${id}`,
  }[kind];
  activeDelete = { kind, label, url, session };
  deleteDialog.querySelector('[data-dialog-toasts]').replaceChildren();
  document.getElementById('confirm-delete-title').textContent = `Delete ${label.toLowerCase()}?`;
  document.getElementById('confirm-delete-item').textContent =
    kind === 'agent' ? button.closest('tr').cells[0].textContent : key;
  document.getElementById('confirm-delete-impact').textContent = impact;
  deleteDialog.showModal();
});

cancelDelete.addEventListener('click', () => deleteDialog.close());
deleteDialog.addEventListener('cancel', event => {
  if (confirmDelete.disabled) event.preventDefault();
});

deleteForm.addEventListener('submit', async event => {
  event.preventDefault();
  if (!activeDelete || confirmDelete.disabled) return;
  const { kind, label, url, session } = activeDelete;
  cancelDelete.disabled = confirmDelete.disabled = true;
  confirmDelete.textContent = 'Deleting…';
  try {
    const response = await fetch(url, { method: 'DELETE' });
    if (response.status === 401) { window.location.replace('/static/login.html'); return; }
    if (!response.ok && response.status !== 404) {
      throw new Error(`Unable to delete this ${label.toLowerCase()}.`);
    }
    deleteDialog.close();
    if (response.status === 404) {
      toast(`${label} is no longer available.`, 'error');
    } else {
      toast(`${label} deleted.`, 'success');
    }

    const refresh = [loadTokens(), loadSessions()];
    if (kind === 'result' && resultsDialog.open) refresh.push(loadSessionResults(session));
    await Promise.all(refresh);
  } catch (err) {
    toast(err.message, 'error');
  } finally {
    cancelDelete.disabled = confirmDelete.disabled = false;
    confirmDelete.textContent = 'Confirm delete';
  }
});

async function downloadSessionCSV(sessionId, agentName) {
  try {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/questions`);
    if (res.status === 401) { window.location.replace('/static/login.html'); return; }
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    const questions = data.questions || [];
    if (!questions.length) { toast('No results for this session.', 'info'); return; }
    const headers = ['question_id','capability','domain','mode','runs','passed','total','pass_rate','overall','safety_vetoed','criteria_detail'];
    const lines = [headers.join(',')];
    for (const q of questions) {
      const detail = (q.criteria_detail || []).map(c => {
        const verdict = c.passed === c.total ? 'PASS' : (c.passed === 0 ? 'FAIL' : `${c.passed}/${c.total}`);
        const reason = (c.reasons || []).join('; ');
        return reason ? `${c.criterion_id}(${c.capability || ''}):${verdict}:${reason}` : `${c.criterion_id}(${c.capability || ''}):${verdict}`;
      }).join(' | ');
      const row = { ...q, criteria_detail: detail };
      lines.push(headers.map(h => {
        const v = String(row[h] ?? '');
        return v.includes(',') || v.includes('"') ? `"${v.replace(/"/g,'""')}"` : v;
      }).join(','));
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${agentName}_${sessionId}_questions.csv`;
    a.click();
    URL.revokeObjectURL(url);
  } catch (err) {
    toast(`CSV download failed: ${err.message}`, 'error');
  }
}
