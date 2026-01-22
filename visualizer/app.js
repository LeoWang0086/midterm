const state = {
  data: [],
  filtered: [],
  index: 0,
  originals: {},
  triedOriginal: new Set(),
  edits: {},
};

const els = {
  dialogueId: document.getElementById('dialogueId'),
  topic: document.getElementById('topic'),
  emotion: document.getElementById('emotion'),
  goal: document.getElementById('goal'),
  risk: document.getElementById('risk'),
  fingerprint: document.getElementById('fingerprint'),
  caseTitle: document.getElementById('caseTitle'),
  statusPill: document.getElementById('statusPill'),
  conversationTitle: document.getElementById('conversationTitle'),
  originalList: document.getElementById('originalList'),
  rewriteList: document.getElementById('rewriteList'),
  progressText: document.getElementById('progressText'),
  progressValue: document.getElementById('progressValue'),
  filterInfo: document.getElementById('filterInfo'),
  searchInput: document.getElementById('searchInput'),
  jumpInput: document.getElementById('jumpInput'),
};

['rewriteFileInput'].forEach((id) => {
  const input = document.getElementById(id);
  if (!input) return;
  input.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    readLocalFile(file);
  });
});

['originalFileInputTop', 'originalFileInputSide'].forEach((id) => {
  const input = document.getElementById(id);
  if (!input) return;
  input.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    readOriginalFile(file);
  });
});

document.getElementById('loadDefault').addEventListener('click', () => {
  loadFromPath('../data_rewrite_out/sft_rewritten_multiagent_optimized.jsonl');
});

document.getElementById('prevButton').addEventListener('click', () => move(-1));
document.getElementById('nextButton').addEventListener('click', () => move(1));

document.getElementById('jumpButton').addEventListener('click', () => {
  const target = els.jumpInput.value.trim();
  if (!target) return;
  jumpToId(target);
});

els.jumpInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    jumpToId(els.jumpInput.value.trim());
  }
});

els.searchInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    applyFilter(e.target.value.trim());
  }
});

async function loadFromPath(path) {
  setStatus('加载默认语料中...');
  try {
    const res = await fetch(path);
    if (!res.ok) throw new Error(`无法加载文件：${res.status}`);
    const text = await res.text();
    hydrate(text, `默认文件: ${path}`);
  } catch (err) {
    setStatus(err.message, true);
  }
}

function readLocalFile(file) {
  setStatus(`读取 ${file.name}...`);
  const reader = new FileReader();
  reader.onload = () => {
    hydrate(reader.result, `本地文件: ${file.name}`);
  };
  reader.onerror = () => {
    setStatus('读取文件失败', true);
  };
  reader.readAsText(file);
}

function hydrate(text, sourceLabel) {
  try {
    const rows = parseJSONL(text);
    state.data = rows;
    state.filtered = rows;
    state.index = 0;
    state.edits = {};
    setStatus(`已加载 ${rows.length} 条 | ${sourceLabel}`);
    render();
  } catch (err) {
    setStatus(`解析失败：${err.message}`, true);
  }
}

function parseJSONL(text) {
  const lines = text.split(/\r?\n/).filter((line) => line.trim().length > 0);
  return lines.map((line, idx) => {
    try {
      return JSON.parse(line);
    } catch (err) {
      throw new Error(`第 ${idx + 1} 行 JSON 不合法`);
    }
  });
}

function readOriginalFile(file) {
  setStatus(`读取原始语料 ${file.name}...`);
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const map = parseOriginalDataset(reader.result, file.name);
      state.originals = { ...state.originals, ...map };
      setStatus(`原始语料已加载 (${Object.keys(map).length} 条)`);
      render();
    } catch (err) {
      setStatus(`原始语料解析失败：${err.message}`, true);
    }
  };
  reader.onerror = () => {
    setStatus('读取原始语料文件失败', true);
  };
  reader.readAsText(file);
}

function parseOriginalDataset(text, filename) {
  const trimmed = (text || '').trim();
  if (!trimmed) throw new Error('文件为空');

  // Try JSON first
  try {
    const obj = JSON.parse(trimmed);
    return normalizeOriginalObject(obj, filename);
  } catch (jsonErr) {
    // Fallback to JSONL
    try {
      const lines = trimmed.split(/\r?\n/).filter((line) => line.trim());
      const map = {};
      lines.forEach((line, idx) => {
        let row;
        try {
          row = JSON.parse(line);
        } catch (err) {
          throw new Error(`第 ${idx + 1} 行 JSON 不合法`);
        }
        const did = row.dialogue_id ?? row.id ?? row.did ?? row.dialogueId;
        const turns = pickOriginalTurns(row);
        if (!did) throw new Error(`第 ${idx + 1} 行缺少 dialogue_id 字段`);
        if (!turns) {
          throw new Error(
            looksLikeRewrite(row)
              ? '文件看起来是改写后的 JSONL，请上传原始语料'
              : `第 ${idx + 1} 行缺少 turns/dialogue/messages 字段`
          );
        }
        map[String(did)] = normalizeTurns(turns);
      });
      return map;
    } catch (jsonlErr) {
      throw jsonErr;
    }
  }
}

function normalizeOriginalObject(obj, filename) {
  // JSON array = 单条对话
  if (Array.isArray(obj)) {
    const did = filename ? filename.replace(/\.[^.]+$/, '') : 'unknown';
    return { [did]: normalizeTurns(obj) };
  }

  // JSON object with turns
  if (obj && typeof obj === 'object') {
    const did = obj.dialogue_id ?? obj.id ?? obj.did ?? obj.dialogueId;
    const turns = pickOriginalTurns(obj);
    if (!turns && looksLikeRewrite(obj)) {
      throw new Error('文件看起来是改写后的数据，请上传原始语料');
    }
    if (did && Array.isArray(turns)) {
      return { [String(did)]: normalizeTurns(turns) };
    }
    // maybe nested collection: {items:[{dialogue_id, turns}]}
    const items = obj.items || obj.data || obj.dialogues;
    if (Array.isArray(items)) {
      const map = {};
      items.forEach((item, idx) => {
        const innerId = item.dialogue_id ?? item.id ?? item.did ?? idx;
        const innerTurns = item.turns ?? item.dialogue ?? item.messages ?? item.rewrite;
        if (innerTurns) {
          map[String(innerId)] = normalizeTurns(innerTurns);
        }
      });
      if (Object.keys(map).length) return map;
    }
  }

  throw new Error('无法识别的原始语料结构');
}

function pickOriginalTurns(obj) {
  if (!obj || typeof obj !== 'object') return null;
  const turns = obj.turns ?? obj.dialogue ?? obj.messages ?? obj.conversation ?? obj.raw ?? null;
  if (turns) return turns;
  if (looksLikeRewrite(obj)) return null;
  return null;
}

function looksLikeRewrite(obj) {
  if (!obj || typeof obj !== 'object') return false;
  if (Array.isArray(obj.rewrite) || Array.isArray(obj.rewrite_turns)) return true;
  if (obj.case_card || obj.fingerprint) return true;
  return false;
}

function normalizeTurns(rawTurns) {
  if (!Array.isArray(rawTurns)) return [];
  return rawTurns
    .map((t) => {
      const role =
        (t.role || t.from || t.speaker || t.sender || '').toLowerCase();
      const content = t.content ?? t.value ?? t.text ?? '';
      const normRole =
        role === 'assistant' || role === 'therapist' || role === 'counselor'
          ? 'assistant'
          : 'user';
      return {
        role: normRole,
        content: typeof content === 'string' ? content : JSON.stringify(content),
      };
    })
    .filter((t) => t.content && t.content.trim().length > 0);
}

function move(delta) {
  if (!state.filtered.length) return;
  state.index = (state.index + delta + state.filtered.length) % state.filtered.length;
  render();
}

function jumpToId(targetId) {
  if (!state.filtered.length) return;
  const idx = state.filtered.findIndex((item) => String(item.dialogue_id) === targetId);
  if (idx === -1) {
    setStatus(`未找到 Dialogue ID: ${targetId}`, true);
    return;
  }
  state.index = idx;
  render();
}

function applyFilter(keyword) {
  if (!state.data.length) return;
  if (!keyword) {
    state.filtered = state.data;
    state.index = 0;
    els.filterInfo.textContent = '';
    render();
    return;
  }
  const lower = keyword.toLowerCase();
  state.filtered = state.data.filter((item) =>
    item.rewrite?.some((turn) => turn.content?.toLowerCase().includes(lower))
  );
  state.index = 0;
  els.filterInfo.textContent = `过滤: "${keyword}"，剩余 ${state.filtered.length} 条`;
  render();
}

function render() {
  if (!state.filtered.length) {
    els.caseTitle.textContent = '未加载语料';
    els.conversationTitle.textContent = '等待加载';
    els.originalList.innerHTML = '';
    els.rewriteList.innerHTML = '';
    els.progressText.textContent = '0 / 0';
    els.progressValue.style.width = '0%';
    return;
  }

  const item = state.filtered[state.index];
  const dialogueId = String(item.dialogue_id ?? '');
  els.caseTitle.textContent = item.case_card?.topic || '未命名主题';
  els.conversationTitle.textContent = `Dialogue ${item.dialogue_id}`;
  els.dialogueId.textContent = item.dialogue_id ?? '—';
  els.topic.textContent = item.case_card?.topic ?? '—';
  els.emotion.textContent = item.case_card?.emotion ?? '—';
  els.goal.textContent = item.case_card?.user_goal ?? '—';
  els.risk.textContent = item.case_card?.risk_level ?? '—';
  els.fingerprint.textContent = item.fingerprint ?? '—';

  renderOriginal(dialogueId);
  renderMessages(item.rewrite || [], els.rewriteList, {
    editable: true,
    dialogueId,
  });

  const total = state.filtered.length;
  const current = state.index + 1;
  els.progressText.textContent = `${current} / ${total}`;
  els.progressValue.style.width = `${(current / total) * 100}%`;
}

function renderOriginal(dialogueId) {
  const turns = state.originals[dialogueId];
  if (turns && turns.length) {
    renderMessages(turns, els.originalList);
    return;
  }

  els.originalList.innerHTML =
    '<div class="empty">未找到原始语料。请上传原始 JSON/JSONL，或在 ../data / ../0-SMILE_raw_data 下提供 ' +
    dialogueId +
    '.json/.jsonl</div>';
  if (!state.triedOriginal.has(dialogueId)) {
    state.triedOriginal.add(dialogueId);
    lazyFetchOriginal(dialogueId);
  }
}

async function lazyFetchOriginal(dialogueId) {
  const candidates = [
    `../data/${dialogueId}.json`,
    `../data/${dialogueId}.jsonl`,
    `../0-SMILE_raw_data/${dialogueId}.json`,
    `../0-SMILE_raw_data/${dialogueId}.jsonl`,
  ];

  for (const path of candidates) {
    try {
      const res = await fetch(path);
      if (!res.ok) continue;
      const text = await res.text();
      const map = parseOriginalDataset(text, path.split('/').pop() || path);
      if (map[dialogueId]) {
        state.originals[dialogueId] = map[dialogueId];
        if (state.filtered[state.index]?.dialogue_id == dialogueId) {
          render();
        }
        break;
      }
    } catch (err) {
      // ignore fetch errors and keep trying
    }
  }
}

function renderMessages(turns, container, options = {}) {
  const { editable = false, dialogueId = '' } = options;
  container.innerHTML = '';
  if (!turns.length) {
    container.innerHTML = '<div class="empty">暂无内容</div>';
    return;
  }

  let round = 0;
  turns.forEach((turn, idx) => {
    if (turn.role === 'user') {
      round += 1;
    }

    const card = document.createElement('div');
    card.className = `message ${editable ? 'editable' : ''}`;

    const role = document.createElement('div');
    role.className = 'role';
    role.textContent = turn.role === 'assistant' ? 'Assistant' : 'User';

    const bubble = document.createElement('div');
    bubble.className = `bubble ${turn.role === 'assistant' ? 'assistant' : ''}`;

    const metaRow = document.createElement('div');
    metaRow.className = 'meta-row';

    const roundTag = document.createElement('span');
    roundTag.className = 'round-tag';
    roundTag.textContent = `第 ${round} 轮`;
    metaRow.appendChild(roundTag);

    if (turn.step_id || turn.step_name) {
      const step = document.createElement('div');
      step.className = 'step';
      step.textContent = `${turn.step_id ? `Step ${turn.step_id}` : ''}${turn.step_id && turn.step_name ? ' · ' : ''}${turn.step_name || ''}`;
      metaRow.appendChild(step);
    }

    if (editable) {
      const editTag = document.createElement('div');
      editTag.className = 'edit-tag';
      editTag.textContent = '人工可改写';
      metaRow.appendChild(editTag);
    }

    bubble.appendChild(metaRow);

    if (editable) {
      const currentContent = getEditedContent(dialogueId, idx, turn.content || '');
      const editor = document.createElement('textarea');
      editor.className = 'editor';
      editor.rows = 4;
      editor.value = currentContent;
      editor.placeholder = '在这里继续润色或改写...';

      const diffPreview = document.createElement('div');
      diffPreview.className = 'diff-preview';
      diffPreview.innerHTML = renderDiff(turn.content || '', currentContent);

      const actions = document.createElement('div');
      actions.className = 'edit-actions';
      const hint = document.createElement('span');
      hint.className = 'muted small';
      hint.textContent = '绿色标注 = 相对于自动改写的新增/修改';
      const reset = document.createElement('button');
      reset.type = 'button';
      reset.className = 'ghost small';
      reset.textContent = '重置为原改写';
      reset.addEventListener('click', () => {
        editor.value = turn.content || '';
        setEditedContent(dialogueId, idx, editor.value);
        diffPreview.innerHTML = renderDiff(turn.content || '', editor.value);
        autoResize(editor);
      });
      actions.appendChild(hint);
      actions.appendChild(reset);

      editor.addEventListener('input', (e) => {
        const value = e.target.value;
        setEditedContent(dialogueId, idx, value);
        diffPreview.innerHTML = renderDiff(turn.content || '', value);
        autoResize(editor);
      });

      autoResize(editor);
      bubble.appendChild(editor);
      bubble.appendChild(diffPreview);
      bubble.appendChild(actions);
    } else {
      const content = document.createElement('p');
      content.className = 'content';
      content.textContent = turn.content || '';
      bubble.appendChild(content);
    }

    card.appendChild(role);
    card.appendChild(bubble);
    container.appendChild(card);
  });
}

function setStatus(text, isError = false) {
  els.statusPill.textContent = text;
  els.statusPill.style.color = isError ? '#b42318' : 'var(--muted)';
  els.statusPill.style.background = isError ? '#fef3f2' : '#f1f5f9';
  els.statusPill.style.borderColor = isError ? '#f2b8b5' : 'var(--border)';
}

function getEditedContent(dialogueId, turnIndex, fallback) {
  const edits = state.edits[dialogueId];
  if (edits && typeof edits[turnIndex] === 'string') {
    return edits[turnIndex];
  }
  return fallback;
}

function setEditedContent(dialogueId, turnIndex, value) {
  if (!dialogueId) return;
  if (!state.edits[dialogueId]) {
    state.edits[dialogueId] = [];
  }
  state.edits[dialogueId][turnIndex] = value;
}

function renderDiff(baseText, editedText) {
  if (baseText === editedText) {
    return escapeHtml(editedText || '').replace(/\n/g, '<br>');
  }
  const segments = diffStrings(baseText || '', editedText || '');
  const html = segments
    .filter((seg) => seg.type !== 'del')
    .map((seg) => {
      const html = escapeHtml(seg.text).replace(/\n/g, '<br>');
      if (seg.type === 'add') {
        return `<mark class="diff-added">${html || '&nbsp;'}</mark>`;
      }
      return html;
    })
    .join('');
  return html || '<span class="muted small">（暂无内容）</span>';
}

function diffStrings(baseText, editedText) {
  const a = Array.from(baseText || '');
  const b = Array.from(editedText || '');
  const MAX_CELLS = 5_000_000;
  if (a.length * b.length > MAX_CELLS) {
    return baseText === editedText
      ? [{ type: 'same', text: editedText }]
      : [
          { type: 'same', text: '' },
          { type: 'add', text: editedText },
        ];
  }
  const dp = Array(a.length + 1)
    .fill(0)
    .map(() => Array(b.length + 1).fill(0));

  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      dp[i][j] =
        a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }

  const segments = [];
  let i = 0;
  let j = 0;
  const push = (type, char) => {
    if (!char) return;
    const last = segments[segments.length - 1];
    if (last && last.type === type) {
      last.text += char;
    } else {
      segments.push({ type, text: char });
    }
  };

  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) {
      push('same', a[i]);
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      push('del', a[i]);
      i += 1;
    } else {
      push('add', b[j]);
      j += 1;
    }
  }

  while (i < a.length) {
    push('del', a[i]);
    i += 1;
  }
  while (j < b.length) {
    push('add', b[j]);
    j += 1;
  }

  return segments;
}

function escapeHtml(str) {
  return (str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function autoResize(textarea) {
  textarea.style.height = 'auto';
  textarea.style.height = `${Math.max(120, textarea.scrollHeight)}px`;
}

// Helpful: load default file when hosted on a local server and path is reachable.
// loadFromPath('../data_rewrite_out/sft_rewritten_multiagent_optimized.jsonl');
