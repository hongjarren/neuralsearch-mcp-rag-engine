/**
 * NeuralSearch — Enterprise Knowledge Engine Frontend
 * Features:
 *   - Multi-turn conversation memory with RAG synthesis
 *   - Inline citations [1], [2] with interactive source inspection
 *   - Contextual follow-up suggestions
 *   - Search history sidebar with date grouping & replay
 *   - Source & recency timeframe filtering
 *   - Three operational states across views
 *   - Client-side persistence via localStorage
 */

'use strict';

// In local development (e.g. port 3000), backend API runs on port 8000
const API_BASE = (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1')
  ? 'http://localhost:8000'
  : (window.location.origin && window.location.origin.startsWith('http') ? window.location.origin : 'http://localhost:8000');

// ── AppState: Centralized State Management ────────────────────────────────────
const AppState = {
  _data: {
    history: [],              // Array of { id, query, timestamp, dateGroup }
    conversationHistory: [],  // Array of { role: 'user'|'assistant', content: string }
    sessionId: null,          // Active persistent session UUID
    messages: [],             // Rendered UI messages
    sourceFilter: '',         // 'slack' | 'notion' | 'github' | ''
    dateFilter: '',           // '7d' | '30d' | ''
    draftQuery: '',
    kbReady: false,
    kbCount: 0,
    activeRoute: '#/chat',
    lastFailedQuery: null,
    agentMode: 'single',     // 'single' (ReAct Tool-RAG) | 'multi' (Supervisor + Specialists)
  },

  _listeners: [],

  init() {
    try {
      const saved = localStorage.getItem('neuralsearch_state_v2');
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed.history)) this._data.history = parsed.history;
        if (Array.isArray(parsed.conversationHistory)) this._data.conversationHistory = parsed.conversationHistory;
        if (typeof parsed.sessionId === 'string') this._data.sessionId = parsed.sessionId;
        if (typeof parsed.draftQuery === 'string') this._data.draftQuery = parsed.draftQuery;
        if (typeof parsed.sourceFilter === 'string') this._data.sourceFilter = parsed.sourceFilter;
        if (typeof parsed.dateFilter === 'string') this._data.dateFilter = parsed.dateFilter;
        if (typeof parsed.agentMode === 'string') this._data.agentMode = parsed.agentMode;
      }
    } catch (e) {
      console.warn('Could not read state from localStorage:', e);
    }
  },

  get() {
    return this._data;
  },

  set(updates) {
    Object.assign(this._data, updates);
    this._persist();
    this._notify();
  },

  subscribe(fn) {
    this._listeners.push(fn);
  },

  _notify() {
    this._listeners.forEach((fn) => {
      try { fn(this._data); } catch (e) { console.error('State subscriber error:', e); }
    });
  },

  _persist() {
    try {
      localStorage.setItem('neuralsearch_state_v2', JSON.stringify({
        history: this._data.history.slice(0, 40),
        conversationHistory: this._data.conversationHistory.slice(-10),
        sessionId: this._data.sessionId,
        draftQuery: this._data.draftQuery,
        sourceFilter: this._data.sourceFilter,
        dateFilter: this._data.dateFilter,
        agentMode: this._data.agentMode,
      }));
    } catch (e) {
      console.warn('Could not persist state:', e);
    }
  },

  addHistory(query) {
    const trimmed = query.trim();
    if (!trimmed) return;
    const now = new Date();
    const todayStr = now.toDateString();
    
    // Check if query is duplicate of most recent
    const filtered = this._data.history.filter((h) => h.query.toLowerCase() !== trimmed.toLowerCase());
    
    filtered.unshift({
      id: 'h-' + Date.now(),
      query: trimmed,
      timestamp: now.toISOString(),
      dateGroup: todayStr,
      timeLabel: now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    });

    this.set({ history: filtered.slice(0, 40) });
  },

  clearHistory() {
    this.set({ history: [] });
  },

  addTurn(role, content) {
    const updated = [...this._data.conversationHistory, { role, content }];
    this.set({ conversationHistory: updated.slice(-8) });
  },

  clearConversation() {
    this.set({ sessionId: null, conversationHistory: [], messages: [] });
  }
};

// ── ApiClient: Network Layer ─────────────────────────────────────────────────
const ApiClient = {
  async get(endpoint) {
    const res = await fetch(`${API_BASE}${endpoint}`, {
      headers: { 'Accept': 'application/json' },
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || `Server error (${res.status})`);
    }
    return res.json();
  },

  async post(endpoint, body) {
    const res = await fetch(`${API_BASE}${endpoint}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || `Server error (${res.status})`);
    }
    return res.json();
  },

  async decideAction(actionId, approved, user = 'Operator') {
    return this.post('/api/agent/action', {
      action_id: actionId,
      approved,
      user,
    });
  },

  async streamChat(request, onEvent, onError) {
    try {
      const res = await fetch(`${API_BASE}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' },
        body: JSON.stringify(request),
      });

      if (!res.ok) {
        throw new Error(`Server returned status ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n\n');
        buffer = lines.pop() || '';

        for (const block of lines) {
          const trimmed = block.trim();
          if (trimmed) {
            let jsonStr = trimmed;
            while (jsonStr.startsWith('data:')) {
              jsonStr = jsonStr.slice(5).trim();
            }
            if (jsonStr) {
              try {
                const event = JSON.parse(jsonStr);
                onEvent(event);
              } catch (e) {
                console.warn('Failed to parse SSE payload:', trimmed, e);
              }
            }
          }
        }
      }
    } catch (err) {
      onError(err);
    }
  },
};

// ── Router: Hash-based Navigation ────────────────────────────────────────────
const Router = {
  routes: ['#/chat', '#/sources', '#/ingest'],
  defaultRoute: '#/chat',

  init() {
    window.addEventListener('hashchange', () => this._handleRoute());
    this._handleRoute();
  },

  _handleRoute() {
    let hash = window.location.hash || this.defaultRoute;
    if (!this.routes.includes(hash)) {
      hash = this.defaultRoute;
      window.location.hash = hash;
    }

    document.querySelectorAll('[data-panel]').forEach((panel) => {
      const panelRoute = panel.getAttribute('data-panel');
      panel.hidden = panelRoute !== hash;
    });

    document.querySelectorAll('.nav-link').forEach((link) => {
      const route = link.getAttribute('data-route');
      link.classList.toggle('active', route === hash);
    });

    AppState.set({ activeRoute: hash });

    if (hash === '#/sources') {
      SourcesView.load();
    }
  },

  navigate(hash) {
    window.location.hash = hash;
  },
};

// ── Toast Notifications ──────────────────────────────────────────────────────
const Toast = {
  container: null,

  init() {
    this.container = document.getElementById('toast-stack');
  },

  show(message, type = 'info', durationMs = 3500) {
    if (!this.container) return;
    const el = document.createElement('div');
    el.className = `toast ${type}`;
    el.textContent = message;
    this.container.appendChild(el);

    setTimeout(() => {
      el.style.opacity = '0';
      el.style.transition = 'opacity 200ms ease';
      setTimeout(() => el.remove(), 200);
    }, durationMs);
  },
};

// ── Modal Viewer for Citations ───────────────────────────────────────────────
const Modal = {
  show(title, content) {
    const existing = document.getElementById('citation-modal');
    if (existing) existing.remove();

    const overlay = document.createElement('div');
    overlay.className = 'modal-overlay';
    overlay.id = 'citation-modal';

    overlay.innerHTML = `
      <div class="modal" role="dialog" aria-modal="true">
        <div class="modal-header">
          <div class="modal-title">${escapeHtml(title)}</div>
          <button class="btn-text-muted" id="modal-close" style="font-size: 1.1rem; line-height: 1;">&times;</button>
        </div>
        <div class="modal-body">${escapeHtml(content)}</div>
      </div>
    `;

    document.body.appendChild(overlay);

    const close = () => overlay.remove();
    overlay.querySelector('#modal-close').addEventListener('click', close);
    overlay.addEventListener('click', (e) => {
      if (e.target === overlay) close();
    });
  },
};

// ── Markdown & Citation Renderer ─────────────────────────────────────────────
const MarkdownRenderer = {
  render(rawText, sources = []) {
    if (!rawText) return '';

    let html = escapeHtml(rawText);

    // Markdown headers
    html = html.replace(/^### (.*?)$/gm, '<h3>$1</h3>');
    html = html.replace(/^## (.*?)$/gm, '<h2>$1</h2>');
    html = html.replace(/^# (.*?)$/gm, '<h2>$1</h2>');

    // Bold / italic
    html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/\*(.*?)\*/g, '<em>$1</em>');
    html = html.replace(/`([^`]+)`/g, '<code>$1</code>');

    // Horizontal rules
    html = html.replace(/^---$/gm, '<hr />');

    // Unordered lists
    html = html.replace(/^\s*[-*]\s+(.*)$/gm, '<li>$1</li>');
    html = html.replace(/(<li>[\s\S]*?<\/li>)/g, '<ul>$1</ul>');
    html = html.replace(/<\/ul>\s*<ul>/g, '');

    // Paragraphs
    const blocks = html.split('\n\n');
    html = blocks.map((b) => {
      const trimmed = b.trim();
      if (!trimmed) return '';
      if (trimmed.startsWith('<h') || trimmed.startsWith('<ul') || trimmed.startsWith('<hr') || trimmed.startsWith('<table')) {
        return trimmed;
      }
      return `<p>${trimmed.replace(/\n/g, '<br />')}</p>`;
    }).join('');

    // Transform [1], [2], [3] citations into interactive badges
    html = html.replace(/\[(\d+)\]/g, (match, num) => {
      const n = parseInt(num, 10);
      const src = sources.find((s) => s.n === n);
      const titleAttr = src ? escapeHtml(src.label || src.title) : `Source ${n}`;
      return `<button class="cite-tag" data-citation-num="${n}" title="${titleAttr}">[${n}]</button>`;
    });

    return html;
  },
};

// ── HistorySidebar Component ─────────────────────────────────────────────────
const HistorySidebar = {
  init() {
    this.listEl = document.getElementById('history-list');
    this.emptyEl = document.getElementById('history-empty');
    this.clearBtn = document.getElementById('btn-clear-history');

    this.clearBtn.addEventListener('click', () => {
      if (confirm('Clear all search history?')) {
        AppState.clearHistory();
        this.render();
      }
    });

    this.render();
    AppState.subscribe(() => this.render());
  },

  render() {
    const history = AppState.get().history;
    if (!history.length) {
      this.listEl.innerHTML = '';
      if (this.emptyEl) this.listEl.appendChild(this.emptyEl);
      return;
    }

    const todayStr = new Date().toDateString();
    const todayItems = [];
    const earlierItems = [];

    history.forEach((item) => {
      if (item.dateGroup === todayStr) {
        todayItems.push(item);
      } else {
        earlierItems.push(item);
      }
    });

    let html = '';

    if (todayItems.length) {
      html += '<div class="history-group-title">Today</div>';
      todayItems.forEach((item) => {
        html += this._renderItem(item);
      });
    }

    if (earlierItems.length) {
      html += '<div class="history-group-title">Earlier</div>';
      earlierItems.forEach((item) => {
        html += this._renderItem(item);
      });
    }

    this.listEl.innerHTML = html;

    // Attach click handlers to replay search
    this.listEl.querySelectorAll('.history-item').forEach((el) => {
      el.addEventListener('click', () => {
        const q = el.getAttribute('data-query');
        if (q) {
          ChatView.submitQuery(q);
        }
      });
    });
  },

  _renderItem(item) {
    return `
      <div class="history-item" data-query="${escapeHtml(item.query)}" role="button" tabindex="0" title="Click to rerun search">
        <div class="history-item-query">${escapeHtml(item.query)}</div>
        <div class="history-item-meta">${escapeHtml(item.timeLabel || '')}</div>
      </div>
    `;
  },
};

// ── ChatView Component ───────────────────────────────────────────────────────
const ChatView = {
  isQuerying: false,
  activeSources: [],

  init() {
    this.messagesEl = document.getElementById('chat-messages');
    this.welcomeEl = document.getElementById('welcome-state');
    this.input = document.getElementById('query-input');
    this.sendBtn = document.getElementById('send-btn');
    this.hintEl = document.getElementById('input-hint');
    this.charCountEl = document.getElementById('char-count');
    this.errorBanner = document.getElementById('chat-error');
    this.errorMsg = document.getElementById('chat-error-msg');
    this.retryBtn = document.getElementById('chat-error-retry');

    // Restore draft
    const draft = AppState.get().draftQuery;
    if (draft) {
      this.input.value = draft;
      this._validateInput();
    }

    // Input handlers
    this.input.addEventListener('input', () => {
      AppState.set({ draftQuery: this.input.value });
      this._validateInput();
      this._autoResize();
    });

    this.input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        this._handleSend();
      }
    });

    this.sendBtn.addEventListener('click', () => this._handleSend());

    this.retryBtn.addEventListener('click', () => {
      const last = AppState.get().lastFailedQuery;
      if (last) this.submitQuery(last);
    });

    // Example buttons
    document.querySelectorAll('.example-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const q = btn.getAttribute('data-query');
        if (q) this.submitQuery(q);
      });
    });

    // Filters: Source
    document.querySelectorAll('[data-source]').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-source]').forEach((b) => {
          b.classList.remove('active');
          b.setAttribute('aria-pressed', 'false');
        });
        btn.classList.add('active');
        btn.setAttribute('aria-pressed', 'true');
        AppState.set({ sourceFilter: btn.getAttribute('data-source') });
      });
    });

    // Filters: Date timeframe
    document.querySelectorAll('[data-date]').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-date]').forEach((b) => {
          b.classList.remove('active');
          b.setAttribute('aria-pressed', 'false');
        });
        btn.classList.add('active');
        btn.setAttribute('aria-pressed', 'true');
        AppState.set({ dateFilter: btn.getAttribute('data-date') });
      });
    });
  },

  _validateInput() {
    const val = this.input.value;
    const len = val.length;
    this.charCountEl.textContent = `${len} / 500`;

    if (len === 0) {
      this.hintEl.textContent = '';
      this.sendBtn.disabled = true;
      this.input.classList.remove('invalid');
      return false;
    }
    if (len < 4) {
      this.hintEl.textContent = 'Please enter at least 4 characters.';
      this.sendBtn.disabled = true;
      this.input.classList.add('invalid');
      return false;
    }
    this.hintEl.textContent = '';
    this.input.classList.remove('invalid');
    this.sendBtn.disabled = this.isQuerying;
    return true;
  },

  _autoResize() {
    this.input.style.height = 'auto';
    this.input.style.height = Math.min(this.input.scrollHeight, 120) + 'px';
  },

  _handleSend() {
    const query = this.input.value.trim();
    if (!query || this.isQuerying || query.length < 4) return;
    this.submitQuery(query);
  },

  async submitQuery(query) {
    if (this.isQuerying) return;
    this.isQuerying = true;

    // Switch route to chat if needed
    if (AppState.get().activeRoute !== '#/chat') {
      Router.navigate('#/chat');
    }

    // Hide welcome state
    if (this.welcomeEl) this.welcomeEl.remove();

    // Hide errors
    this.errorBanner.hidden = true;
    AppState.set({ lastFailedQuery: null });

    // Clear input & draft
    this.input.value = '';
    this.hintEl.textContent = '';
    this.charCountEl.textContent = '0 / 500';
    this.input.style.height = 'auto';
    this.sendBtn.disabled = true;
    this.sendBtn.setAttribute('aria-busy', 'true');
    AppState.set({ draftQuery: '' });

    // Append to search history
    AppState.addHistory(query);

    // 1. Append User Message to UI
    this._appendUserMessage(query);

    // 2. Append Assistant Loading Bubble
    const assistantMsg = this._createAssistantMessage();
    this.messagesEl.appendChild(assistantMsg.container);
    this._scrollToBottom();

    // State for this query stream
    let streamedText = '';
    let currentSources = [];

    const requestPayload = {
      query,
      session_id: AppState.get().sessionId || null,
      source_filter: AppState.get().sourceFilter || null,
      date_filter: AppState.get().dateFilter || null,
      conversation_history: AppState.get().conversationHistory,
      stream: true,
      agent_mode: AppState.get().agentMode || 'single',
    };

    try {
      await ApiClient.streamChat(
        requestPayload,
        // On SSE Event:
        (event) => {
          switch (event.type) {
            case 'agent_start':
              if (event.session_id) {
                AppState.set({ sessionId: event.session_id });
              }
              assistantMsg.setStatus('Agent reasoning & routing…');
              break;

            case 'thought':
              assistantMsg.addThought(event.content, event.agent_name);
              assistantMsg.setStatus(event.content.slice(0, 55) + '…');
              this._scrollToBottom();
              break;

            case 'action':
            case 'tool_call':
              assistantMsg.addAction(event.tool, event.tool_input || event.arguments || event.payload, event.agent_name);
              assistantMsg.setStatus(`Dispatching ${event.tool}…`);
              this._scrollToBottom();
              break;

            case 'hitl_request':
            case 'approval_required':
              assistantMsg.renderHITLApproval(event, async (approved) => {
                try {
                  await ApiClient.decideAction(event.action_id, approved);
                } catch (e) {
                  Toast.show(`Authorization error: ${e.message}`, 'error');
                }
              });
              this._scrollToBottom();
              break;

            case 'action_approved':
              assistantMsg.addStepNotice('APPROVED', event.message || 'Action approved by operator.');
              this._scrollToBottom();
              break;

            case 'action_rejected':
              assistantMsg.addStepNotice('REJECTED', event.message || 'Action rejected by operator.');
              this._scrollToBottom();
              break;

            case 'tool_result':
            case 'observation':
              assistantMsg.addObservation(event.tool, event.summary || (typeof event.data === 'string' ? event.data : ''), event.data, event.agent_name);
              assistantMsg.setStatus('Processing retrieved findings…');
              this._scrollToBottom();
              break;

            case 'specialist_result':
              assistantMsg.addObservation(
                event.agent_name || 'Specialist',
                event.content ? event.content.slice(0, 200) + (event.content.length > 200 ? '…' : '') : 'Specialist completed.',
                event.data,
                event.agent_name
              );
              assistantMsg.setStatus(`${event.agent_name || 'Specialist'} completed.`);
              this._scrollToBottom();
              break;

            case 'tool_error':
              // Render a visible error card in the agent trace so operators know why a tool failed
              assistantMsg.addObservation(
                event.tool || 'tool',
                `❌ Error (${event.error || 'tool_error'}): ${event.message}${event.hint ? ' — ' + event.hint : ''}`,
                { error: event.error, message: event.message, hint: event.hint }
              );
              assistantMsg.addStepNotice('ERROR', event.message || 'Tool execution failed.');
              this._scrollToBottom();
              break;

            case 'citations':
              currentSources = event.sources || [];
              this.activeSources = currentSources;
              break;

            case 'llm_start':
              assistantMsg.setReadyForStreaming();
              break;

            case 'content':
            case 'llm_token':
              const tokenText = event.content || event.token || '';
              streamedText += tokenText;
              assistantMsg.streamText(streamedText, currentSources);
              this._scrollToBottom();
              break;

            case 'llm_done':
              streamedText = event.full_response || streamedText;
              assistantMsg.finalize(streamedText, currentSources);
              assistantMsg.markAgentDone();
              AppState.addTurn('user', query);
              AppState.addTurn('assistant', streamedText);
              this._scrollToBottom();
              break;

            case 'followups':
              if (Array.isArray(event.questions) && event.questions.length) {
                assistantMsg.renderFollowups(event.questions, (nextQ) => {
                  this.submitQuery(nextQ);
                });
                this._scrollToBottom();
              }
              break;

            case 'telemetry':
              const tel = event.data || event;
              assistantMsg.renderTelemetry(tel);
              this._scrollToBottom();
              break;

            case 'done':
              assistantMsg.markAgentDone();
              if (!streamedText) {
                assistantMsg.finalize('Completed analysis across connected enterprise sources.', currentSources);
              }
              break;

            case 'error':
              throw new Error(event.message || 'Stream processing error');
          }
        },
        // On Stream Error:
        (err) => {
          console.error('Chat error:', err);
          assistantMsg.setError('Error generating response.');
          this.errorMsg.textContent = `Search error: ${err.message}`;
          this.errorBanner.hidden = false;
          AppState.set({ lastFailedQuery: query });
        }
      );
    } catch (err) {
      console.error('Request failure:', err);
      assistantMsg.setError('Connection failed. Verify the backend server is running.');
      this.errorMsg.textContent = err.message;
      this.errorBanner.hidden = false;
      AppState.set({ lastFailedQuery: query });
    } finally {
      this.isQuerying = false;
      this.sendBtn.setAttribute('aria-busy', 'false');
      this._validateInput();
    }
  },

  _appendUserMessage(text) {
    const msg = document.createElement('div');
    msg.className = 'msg msg-user';
    msg.innerHTML = `<div class="user-bubble">${escapeHtml(text)}</div>`;
    this.messagesEl.appendChild(msg);
  },

  _createAssistantMessage() {
    const container = document.createElement('div');
    container.className = 'msg msg-assistant';

    // ── 1. Glass Box: Collapsible ReAct Agent Trace ──────────────────────────
    let stepCount = 0;
    const glassBox = document.createElement('div');
    const isMultiMode = (AppState.get().agentMode === 'multi');
    glassBox.className = 'agent-glass-box active';
    glassBox.innerHTML = `
      <div class="agent-glass-header" role="button" tabindex="0" title="Click to toggle agent trace logs">
        <div class="agent-glass-meta">
          <span class="agent-pulse-dot"></span>
          <span class="agent-title-badge">${isMultiMode ? '🧠 Multi-Agent Supervisor' : '⚡ ReAct Agent Execution'}</span>
          <span class="agent-steps-badge">0 steps</span>
        </div>
        <div class="agent-toggle-btn">
          <span class="toggle-text">Hide trace</span>
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="6 9 12 15 18 9"></polyline></svg>
        </div>
      </div>
      <div class="agent-glass-body"></div>
    `;

    const glassBody = glassBox.querySelector('.agent-glass-body');
    const stepsBadge = glassBox.querySelector('.agent-steps-badge');
    const pulseDot = glassBox.querySelector('.agent-pulse-dot');
    const headerEl = glassBox.querySelector('.agent-glass-header');
    const toggleText = glassBox.querySelector('.toggle-text');

    headerEl.addEventListener('click', () => {
      const isCollapsed = glassBox.classList.toggle('collapsed');
      toggleText.textContent = isCollapsed ? 'Show trace' : 'Hide trace';
    });

    const updateStepCount = () => {
      stepCount++;
      stepsBadge.textContent = `${stepCount} step${stepCount === 1 ? '' : 's'}`;
    };

    // ── 2. Synthesized Findings Card ────────────────────────────────────────
    const card = document.createElement('div');
    card.className = 'answer-card';

    // Header with Title & Copy Button
    const header = document.createElement('div');
    header.className = 'answer-header';
    header.innerHTML = `
      <span class="answer-title">Synthesized Findings</span>
      <button class="btn-copy-response" title="Copy response to clipboard">
        <span>Copy answer</span>
      </button>
    `;

    // Body
    const body = document.createElement('div');
    body.className = 'answer-body';
    body.innerHTML = `
      <div class="typing-container">
        <div class="typing-dots">
          <div class="typing-dot"></div>
          <div class="typing-dot"></div>
          <div class="typing-dot"></div>
        </div>
        <span class="typing-label">Analyzing inquiry & routing…</span>
      </div>
    `;

    // Citations Footer
    const citationsFooter = document.createElement('div');
    citationsFooter.className = 'citations-footer';
    citationsFooter.hidden = true;

    // Followups Container
    const followupsWrapper = document.createElement('div');
    followupsWrapper.className = 'followups-wrapper';
    followupsWrapper.hidden = true;

    card.appendChild(header);
    card.appendChild(body);
    card.appendChild(citationsFooter);

    container.appendChild(glassBox);
    container.appendChild(card);
    container.appendChild(followupsWrapper);

    const copyBtn = header.querySelector('.btn-copy-response');
    let rawResponse = '';

    copyBtn.addEventListener('click', async () => {
      if (!rawResponse) return;
      try {
        await navigator.clipboard.writeText(rawResponse);
        copyBtn.classList.add('copied');
        copyBtn.innerHTML = '<span>Copied!</span>';
        setTimeout(() => {
          copyBtn.classList.remove('copied');
          copyBtn.innerHTML = '<span>Copy answer</span>';
        }, 2000);
      } catch (e) {
        Toast.show('Failed to copy to clipboard', 'error');
      }
    });

    return {
      container,
      setStatus(msg) {
        const label = body.querySelector('.typing-label');
        if (label) label.textContent = msg;
      },
      setReadyForStreaming() {
        body.innerHTML = '';
      },
      streamText(text, sources) {
        rawResponse = text;
        body.innerHTML = MarkdownRenderer.render(text, sources);
        this._attachCiteClickHandlers(body, sources);
      },
      finalize(text, sources) {
        rawResponse = text;
        body.innerHTML = MarkdownRenderer.render(text, sources);
        this._attachCiteClickHandlers(body, sources);

        // Render Citations Footnote strip
        if (sources && sources.length) {
          citationsFooter.hidden = false;
          let pillsHtml = `
            <div class="citations-footer-label">Referenced Sources</div>
            <div class="citations-grid">
          `;
          sources.forEach((s) => {
            pillsHtml += `
              <div class="citation-pill" data-cit-num="${s.n}">
                <span class="citation-pill-num">[${s.n}]</span>
                <span class="citation-pill-src ${escapeHtml(s.type)}">${escapeHtml(s.type)}</span>
                <span>${escapeHtml(s.label || s.title)}</span>
              </div>
            `;
          });
          pillsHtml += '</div>';
          citationsFooter.innerHTML = pillsHtml;

          citationsFooter.querySelectorAll('.citation-pill').forEach((pill) => {
            pill.addEventListener('click', () => {
              const num = parseInt(pill.getAttribute('data-cit-num'), 10);
              const src = sources.find((x) => x.n === num);
              if (src) {
                Modal.show(src.label || src.title, `Source [${src.n}]:\nType: ${src.type}\nLocation: ${src.label}\n\nTitle: ${src.title}`);
              }
            });
          });
        }
      },
      renderTelemetry(tel) {
        if (!tel) return;
        let teleEl = card.querySelector('.telemetry-bar');
        if (!teleEl) {
          teleEl = document.createElement('div');
          teleEl.className = 'telemetry-bar';
          teleEl.style.cssText = 'display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:6px 10px;margin-top:10px;border-radius:6px;background:rgba(24,24,27,0.85);border:1px solid rgba(63,63,70,0.4);font-family:monospace;font-size:11px;color:#a1a1aa;';
          card.appendChild(teleEl);
        }
        const costStr = typeof tel.estimated_cost_usd === 'number' ? `$${tel.estimated_cost_usd.toFixed(5)}` : '$0.00000';
        const tokStr = typeof tel.total_tokens === 'number' ? `${tel.total_tokens.toLocaleString()} tok` : '';
        const durStr = typeof tel.duration_ms === 'number' ? `${Math.round(tel.duration_ms)}ms` : '';
        const failoverBadge = (tel.failover_count > 0)
          ? `<span style="background:rgba(180,83,9,0.3);color:#fcd34d;padding:2px 6px;border-radius:4px;border:1px solid rgba(217,119,6,0.5);">⚡ ${tel.failover_count} failover</span>`
          : '';
        teleEl.innerHTML = `
          <span style="color:#71717a;">Trace: <strong style="color:#e4e4e7;">${escapeHtml(tel.trace_id || 'N/A')}</strong></span>
          <span style="background:rgba(6,78,59,0.3);color:#34d399;padding:2px 6px;border-radius:4px;border:1px solid rgba(5,150,105,0.5);font-weight:600;">${costStr}</span>
          ${tokStr ? `<span style="background:rgba(12,74,110,0.3);color:#38bdf8;padding:2px 6px;border-radius:4px;border:1px solid rgba(2,132,199,0.5);">${tokStr}</span>` : ''}
          ${durStr ? `<span style="background:rgba(39,39,42,0.6);color:#d4d4d8;padding:2px 6px;border-radius:4px;">⏱️ ${durStr}</span>` : ''}
          ${failoverBadge}
        `;
      },
      renderFollowups(questions, onSelect) {
        if (!questions.length) return;
        followupsWrapper.hidden = false;
        let html = `
          <div class="followups-label">Suggested follow-ups</div>
          <div class="followups-list">
        `;
        questions.forEach((q) => {
          html += `<button class="followup-chip">${escapeHtml(q)}</button>`;
        });
        html += '</div>';
        followupsWrapper.innerHTML = html;

        followupsWrapper.querySelectorAll('.followup-chip').forEach((btn) => {
          btn.addEventListener('click', () => onSelect(btn.textContent));
        });
      },
      addThought(content, agentName) {
        updateStepCount();
        const item = document.createElement('div');
        item.className = 'agent-step-item';
        const agentBadge = agentName
          ? `<span class="badge-agent badge-agent-${agentName.toLowerCase().replace(/\s+/g, '-')}">${escapeHtml(agentName)}</span>`
          : '';
        item.innerHTML = `
          <div class="agent-step-head">
            ${agentBadge}
            <span class="badge-thought">THOUGHT</span>
          </div>
          <div class="agent-step-text">${escapeHtml(content)}</div>
        `;
        glassBody.appendChild(item);
        glassBody.scrollTop = glassBody.scrollHeight;
      },
      addAction(tool, toolInput, agentName) {
        updateStepCount();
        const item = document.createElement('div');
        item.className = 'agent-step-item';
        let argsStr = '';
        try {
          argsStr = typeof toolInput === 'string' ? toolInput : JSON.stringify(toolInput, null, 2);
        } catch (e) {
          argsStr = String(toolInput);
        }
        const agentBadge = agentName
          ? `<span class="badge-agent badge-agent-${agentName.toLowerCase().replace(/\s+/g, '-')}">${escapeHtml(agentName)}</span>`
          : '';
        item.innerHTML = `
          <div class="agent-step-head">
            ${agentBadge}
            <span class="badge-action">ACTION: ${escapeHtml(tool)}</span>
          </div>
          <pre class="agent-step-code">${escapeHtml(argsStr)}</pre>
        `;
        glassBody.appendChild(item);
        glassBody.scrollTop = glassBody.scrollHeight;
      },
      addObservation(tool, summary, data, agentName) {
        updateStepCount();
        const item = document.createElement('div');
        item.className = 'agent-step-item';
        const agentBadge = agentName
          ? `<span class="badge-agent badge-agent-${agentName.toLowerCase().replace(/\s+/g, '-')}">${escapeHtml(agentName)}</span>`
          : '';
        item.innerHTML = `
          <div class="agent-step-head">
            ${agentBadge}
            <span class="badge-observation">OBSERVATION</span>
            <span style="font-size: 0.72rem; color: var(--text-3);">${escapeHtml(tool)}</span>
          </div>
          <div class="agent-step-text">${escapeHtml(summary || 'Step completed successfully.')}</div>
        `;
        glassBody.appendChild(item);
        glassBody.scrollTop = glassBody.scrollHeight;
      },
      addStepNotice(type, msg) {
        updateStepCount();
        const item = document.createElement('div');
        item.className = 'agent-step-item';
        const isApprove = type === 'APPROVED';
        item.innerHTML = `
          <div class="agent-step-head">
            <span class="${isApprove ? 'badge-observation' : 'badge-approval'}">${escapeHtml(type)}</span>
          </div>
          <div class="agent-step-text">${escapeHtml(msg)}</div>
        `;
        glassBody.appendChild(item);
        glassBody.scrollTop = glassBody.scrollHeight;
      },
      renderHITLApproval(event, onDecision) {
        const hitlCard = document.createElement('div');
        hitlCard.className = 'hitl-card';

        const toolName = event.tool || 'write_action';
        const inputObj = event.tool_input || {};

        let detailsHtml = '';
        for (const [k, v] of Object.entries(inputObj)) {
          detailsHtml += `<div><strong>${escapeHtml(k)}:</strong> ${escapeHtml(typeof v === 'object' ? JSON.stringify(v) : String(v))}</div>`;
        }

        hitlCard.innerHTML = `
          <div class="hitl-card-header">
            <div class="hitl-card-title">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path></svg>
              <span>Human Authorization Gate (MCP Write Action)</span>
            </div>
          </div>
          <div class="hitl-card-desc">
            The ReAct Agent requests approval to dispatch an external write call to <code>${escapeHtml(toolName)}</code>.
          </div>
          <div class="hitl-details-box">
            ${detailsHtml || `<div>Tool: ${escapeHtml(toolName)}</div>`}
          </div>
          <div class="hitl-actions-row">
            <button type="button" class="btn-hitl-approve">
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"></polyline></svg>
              <span>Approve Action</span>
            </button>
            <button type="button" class="btn-hitl-reject">
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
              <span>Reject</span>
            </button>
          </div>
        `;

        container.insertBefore(hitlCard, card);

        const btnApprove = hitlCard.querySelector('.btn-hitl-approve');
        const btnReject = hitlCard.querySelector('.btn-hitl-reject');
        const actionsRow = hitlCard.querySelector('.hitl-actions-row');

        const resolveButtons = (approved) => {
          btnApprove.disabled = true;
          btnReject.disabled = true;
          if (approved) {
            actionsRow.innerHTML = `
              <div class="hitl-resolved-badge approved">
                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"></polyline></svg>
                <span>Authorized by Operator — Executing via MCP</span>
              </div>
            `;
          } else {
            actionsRow.innerHTML = `
              <div class="hitl-resolved-badge rejected">
                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
                <span>Rejected by Operator — Action Aborted</span>
              </div>
            `;
          }
        };

        btnApprove.addEventListener('click', () => {
          resolveButtons(true);
          onDecision(true);
        });

        btnReject.addEventListener('click', () => {
          resolveButtons(false);
          onDecision(false);
        });
      },
      markAgentDone() {
        glassBox.classList.remove('active');
        pulseDot.classList.add('done');
        const typingEl = body.querySelector('.typing-dots');
        if (typingEl && (!rawResponse || !rawResponse.trim())) {
          body.innerHTML = '<span style="color: var(--text-2); font-size: 0.9rem;">Agent execution completed.</span>';
        }
      },
      setError(msg) {
        body.innerHTML = `<span style="color: var(--red); font-size: 0.85rem;">${escapeHtml(msg)}</span>`;
      },
      _attachCiteClickHandlers(parent, sources) {
        parent.querySelectorAll('.cite-tag').forEach((btn) => {
          btn.addEventListener('click', (e) => {
            e.stopPropagation();
            const num = parseInt(btn.getAttribute('data-citation-num'), 10);
            const src = sources.find((x) => x.n === num);
            if (src) {
              Modal.show(src.label || src.title, `Source [${src.n}]:\nType: ${src.type}\nLocation: ${src.label}\n\nTitle: ${src.title}`);
            }
          });
        });
      },
    };
  },

  _scrollToBottom() {
    this.messagesEl.scrollTop = this.messagesEl.scrollHeight;
  },
};

// ── SourcesView Component ────────────────────────────────────────────────────
const SourcesView = {
  loaded: false,
  sourcesData: [],
  rawData: [],
  activeView: 'grouped',
  searchQuery: '',

  init() {
    this.loadingEl = document.getElementById('sources-loading');
    this.errorEl = document.getElementById('sources-error');
    this.errorMsg = document.getElementById('sources-error-msg');
    this.emptyEl = document.getElementById('sources-empty');
    this.contentEl = document.getElementById('sources-content');

    this.groupedContainer = document.getElementById('sources-grouped-container');
    this.rawContainer = document.getElementById('sources-raw-container');
    this.tbody = document.getElementById('sources-tbody');

    this.sourcesCountVal = document.getElementById('sources-count-val');
    this.chunksCountVal = document.getElementById('chunks-count-val');
    this.tokensCountVal = document.getElementById('tokens-count-chip');

    this.btnViewGrouped = document.getElementById('btn-view-grouped');
    this.btnViewRaw = document.getElementById('btn-view-raw');
    this.searchInput = document.getElementById('sources-search-input');

    this.retryBtn = document.getElementById('sources-retry');
    this.seedCtaBtn = document.getElementById('sources-seed-cta');

    this.retryBtn.addEventListener('click', () => this.load(true));
    this.seedCtaBtn.addEventListener('click', () => KnowledgeBase.sync());

    if (this.btnViewGrouped && this.btnViewRaw) {
      this.btnViewGrouped.addEventListener('click', () => this._switchView('grouped'));
      this.btnViewRaw.addEventListener('click', () => this._switchView('raw'));
    }

    if (this.searchInput) {
      this.searchInput.addEventListener('input', (e) => {
        this.searchQuery = e.target.value.trim().toLowerCase();
        this._render();
      });
    }
  },

  _switchView(view) {
    this.activeView = view;
    if (this.btnViewGrouped) this.btnViewGrouped.classList.toggle('active', view === 'grouped');
    if (this.btnViewRaw) this.btnViewRaw.classList.toggle('active', view === 'raw');
    if (this.groupedContainer) this.groupedContainer.style.display = view === 'grouped' ? 'flex' : 'none';
    if (this.rawContainer) this.rawContainer.style.display = view === 'raw' ? 'block' : 'none';
  },

  async load(force = false) {
    if (this.loaded && !force) return;

    this.loadingEl.style.display = 'flex';
    this.errorEl.style.display = 'none';
    this.emptyEl.style.display = 'none';
    this.contentEl.style.display = 'none';

    try {
      const res = await ApiClient.get('/api/sources?limit=250');
      const sources = res.sources || [];
      const totalDocs = res.total_documents || 0;
      const totalSources = res.total_sources || 0;
      this.sourcesData = sources;
      this.rawData = res.items || [];

      if (totalDocs === 0) {
        this.loadingEl.style.display = 'none';
        this.emptyEl.style.display = 'flex';
        return;
      }

      if (this.sourcesCountVal) this.sourcesCountVal.textContent = totalSources;
      if (this.chunksCountVal) this.chunksCountVal.textContent = totalDocs.toLocaleString();
      if (this.tokensCountVal) this.tokensCountVal.textContent = `~${(totalDocs * 300 / 1000).toFixed(0)}k tokens`;

      this._render();

      this.loadingEl.style.display = 'none';
      this.emptyEl.style.display = 'none';
      this.contentEl.style.display = 'block';
      this.loaded = true;
    } catch (err) {
      console.error('Failed to load sources:', err);
      this.loadingEl.style.display = 'none';
      this.errorMsg.textContent = `Could not load catalog: ${err.message}`;
      this.errorEl.style.display = 'flex';
    }
  },

  _render() {
    this._renderGrouped();
    this._renderRawTable();
  },

  _renderGrouped() {
    if (!this.groupedContainer) return;
    let filtered = this.sourcesData;
    if (this.searchQuery) {
      filtered = filtered.filter(s =>
        s.name.toLowerCase().includes(this.searchQuery) ||
        s.source_type.toLowerCase().includes(this.searchQuery) ||
        (s.sample_items || []).some(item => item.toLowerCase().includes(this.searchQuery))
      );
    }

    if (!filtered.length) {
      this.groupedContainer.innerHTML = `
        <div style="padding: 24px; text-align: center; color: var(--text-3); font-size: 0.85rem;">
          No knowledge sources match "${escapeHtml(this.searchQuery)}".
        </div>
      `;
      return;
    }

    let html = '';
    filtered.forEach((src, idx) => {
      const type = src.source_type || 'doc';
      const name = src.name || 'Unnamed Source';
      const scope = src.scope || 'Knowledge Source';
      const chunks = src.chunks_count || 0;
      const files = src.files_count || 0;
      const latest = (src.latest_date || '').slice(0, 16) || '—';
      const tokensEst = (src.token_estimate || (chunks * 300)).toLocaleString();
      const samples = (src.sample_items || []).slice(0, 6);
      const cardId = `src-group-${idx}`;

      html += `
        <div class="source-group-card" id="${cardId}">
          <div class="source-card-header">
            <div class="source-title-group">
              <span class="source-type-pill ${escapeHtml(type)}">${escapeHtml(type)}</span>
              <h3 class="source-card-title">${escapeHtml(name)}</h3>
              <span style="font-size: 0.72rem; color: var(--text-3); font-family: var(--font-mono);">${escapeHtml(scope)}</span>
            </div>
            ${type === 'github' ? `
              <div class="source-header-controls">
                <div class="repo-sync-control">
                  <span class="sync-switch-label ${src.auto_sync ? 'active' : 'inactive'}" id="label-sync-${idx}">
                    ${src.auto_sync ? '🟢 Auto-Sync ON' : '⚪ Auto-Sync OFF'}
                  </span>
                  <label class="modern-switch" title="Toggle automatic background re-indexing when code is pushed to ${escapeHtml(name)}">
                    <input type="checkbox" class="repo-auto-sync-toggle" data-repo="${escapeHtml(name)}" data-idx="${idx}" ${src.auto_sync ? 'checked' : ''} />
                    <span class="modern-slider"></span>
                  </label>
                </div>
                <div class="source-status-ready">
                  <span class="source-status-dot"></span>
                  <span>Commit ${escapeHtml((src.last_synced_sha || '2dfdf38').slice(0, 7))}</span>
                </div>
              </div>
            ` : `
              <div class="source-status-ready">
                <span class="source-status-dot"></span>
                <span>Ready & Queryable</span>
              </div>
            `}
          </div>

          <div class="source-stats-row">
            <div class="source-stat-item">
              <strong>${chunks.toLocaleString()}</strong> chunks indexed
            </div>
            <div class="source-stat-item">
              <strong>${files}</strong> unique files / docs
            </div>
            <div class="source-stat-item">
              <strong>~${tokensEst}</strong> tokens
            </div>
            <div class="source-stat-item" style="margin-left: auto; color: var(--text-3); font-family: var(--font-mono); font-size: 0.72rem;">
              Last indexed: ${escapeHtml(latest)}
            </div>
          </div>

          ${samples.length ? `
            <div class="source-sample-files">
              <span class="sample-file-label">Files / Topics:</span>
              ${samples.map(f => `<span class="sample-file-tag">${escapeHtml(f)}</span>`).join('')}
              ${files > samples.length ? `<span class="sample-file-tag" style="color: var(--accent);">+${files - samples.length} more</span>` : ''}
            </div>
          ` : ''}

          <div class="source-card-actions">
            <button type="button" class="btn-inspect-toggle" data-card="${cardId}">
              <span>Inspect Files (${files}) ▾</span>
            </button>
            ${type === 'github' ? `
              <button type="button" class="btn-inspect-toggle btn-sync-repo-now" data-repo="${escapeHtml(name)}">
                <span>🔄 Sync Repo Now</span>
              </button>
            ` : ''}
            <button type="button" class="btn-inspect-toggle btn-query-source" data-source-type="${escapeHtml(type)}" style="color: var(--accent); border-color: var(--accent-border);">
              <span>Ask Agent about this</span>
            </button>
          </div>

          <div class="source-drilldown-panel" id="drilldown-${cardId}" style="display: none;">
            <div class="drilldown-header">
              <span>Indexed Files & Documents in ${escapeHtml(name)}</span>
              <span>${files} files / ${chunks.toLocaleString()} chunks</span>
            </div>
            <div class="drilldown-list">
              ${(src.sample_items || []).map(item => `
                <div class="drilldown-item">
                  <span>📄 ${escapeHtml(item)}</span>
                  <span style="color: var(--text-3); font-size: 0.7rem;">Indexed in Vector Store</span>
                </div>
              `).join('')}
            </div>
          </div>
        </div>
      `;
    });

    this.groupedContainer.innerHTML = html;

    // Attach expand toggle events
    this.groupedContainer.querySelectorAll('.btn-inspect-toggle[data-card]').forEach(btn => {
      btn.addEventListener('click', () => {
        const cardId = btn.getAttribute('data-card');
        const panel = document.getElementById(`drilldown-${cardId}`);
        if (panel) {
          const isOpen = panel.style.display !== 'none';
          panel.style.display = isOpen ? 'none' : 'flex';
          const textSpan = btn.querySelector('span');
          if (textSpan) {
            textSpan.textContent = isOpen
              ? textSpan.textContent.replace('▴', '▾')
              : textSpan.textContent.replace('▾', '▴');
          }
        }
      });
    });

    // Attach repo auto-sync toggle events
    this.groupedContainer.querySelectorAll('.repo-auto-sync-toggle').forEach(toggle => {
      toggle.addEventListener('change', async (e) => {
        const repo = toggle.getAttribute('data-repo');
        const idx = toggle.getAttribute('data-idx');
        const isChecked = toggle.checked;
        const labelEl = document.getElementById(`label-sync-${idx}`);

        if (labelEl) {
          labelEl.textContent = isChecked ? '🟢 Auto-Sync ON' : '⚪ Auto-Sync OFF';
          labelEl.className = `sync-switch-label ${isChecked ? 'active' : 'inactive'}`;
        }

        try {
          await ApiClient.post('/api/repos/config', { repo: repo, auto_sync: isChecked });
          Toast.show(isChecked ? `Auto-sync enabled for ${repo}` : `Auto-sync disabled for ${repo}`);
        } catch (err) {
          console.error('Failed to update repo auto-sync config:', err);
          toggle.checked = !isChecked;
          if (labelEl) {
            labelEl.textContent = !isChecked ? '🟢 Auto-Sync ON' : '⚪ Auto-Sync OFF';
            labelEl.className = `sync-switch-label ${!isChecked ? 'active' : 'inactive'}`;
          }
          Toast.show(`Failed to update auto-sync for ${repo}`, 'error');
        }
      });
    });

    // Attach manual repo sync now events
    this.groupedContainer.querySelectorAll('.btn-sync-repo-now').forEach(btn => {
      btn.addEventListener('click', async () => {
        const repo = btn.getAttribute('data-repo');
        const textSpan = btn.querySelector('span');
        btn.classList.add('syncing');
        if (textSpan) textSpan.textContent = '⏳ Syncing Repo...';

        try {
          const res = await ApiClient.post('/api/repos/sync', { repo: repo });
          Toast.show(`Successfully synced ${repo} (${res.files_indexed || 0} files indexed)`);
          SourcesView.load(true);
        } catch (err) {
          console.error('Failed to sync repo:', err);
          Toast.show(`Sync failed for ${repo}: ${err.message || err}`, 'error');
          btn.classList.remove('syncing');
          if (textSpan) textSpan.textContent = '🔄 Sync Repo Now';
        }
      });
    });

    // Attach "Ask Agent about this" shortcuts
    this.groupedContainer.querySelectorAll('.btn-query-source').forEach(btn => {
      btn.addEventListener('click', () => {
        const st = btn.getAttribute('data-source-type');
        AppState.set({ sourceFilter: st });
        Router.navigate('#/chat');
      });
    });
  },

  _renderRawTable() {
    if (!this.tbody) return;
    let docs = this.rawData;
    if (this.searchQuery) {
      docs = docs.filter(d => {
        const title = (d.metadata && d.metadata.title) || '';
        const text = d.text || '';
        return title.toLowerCase().includes(this.searchQuery) || text.toLowerCase().includes(this.searchQuery);
      });
    }

    let html = '';
    docs.slice(0, 100).forEach((d) => {
      const meta = d.metadata || {};
      const type = meta.source_type || 'doc';
      const loc = meta.channel || meta.space || meta.repo || '—';
      const title = meta.title || 'Untitled';
      const date = (meta.date || '').slice(0, 10) || '—';
      const preview = (d.text || '').slice(0, 140) + '…';

      html += `
        <tr>
          <td><span class="src-tag ${escapeHtml(type)}">${escapeHtml(type)}</span></td>
          <td><code>${escapeHtml(loc)}</code></td>
          <td><strong>${escapeHtml(title)}</strong></td>
          <td style="font-family: var(--font-mono); font-size: 0.72rem; color: var(--text-3);">${escapeHtml(date)}</td>
          <td style="color: var(--text-3); font-size: 0.75rem;">${escapeHtml(preview)}</td>
        </tr>
      `;
    });
    this.tbody.innerHTML = html;
  },
};

// ── IngestView Component ─────────────────────────────────────────────────────
const IngestView = {
  init() {
    this.statusBox = document.getElementById('ingest-status-box');
    this.statusTitle = document.getElementById('ingest-status-title');
    this.statusDesc = document.getElementById('ingest-status-desc');
    this.spinner = document.getElementById('ingest-spinner');
    this.statusClose = document.getElementById('ingest-status-close');

    this.formGithub = document.getElementById('form-ingest-github');
    this.formUpload = document.getElementById('form-ingest-upload');
    this.formText = document.getElementById('form-ingest-text');

    this.ghRepoInput = document.getElementById('gh-repo-input');
    this.ghBranchInput = document.getElementById('gh-branch-input');
    this.ghTokenInput = document.getElementById('gh-token-input');
    this.btnGithub = document.getElementById('btn-submit-github');

    this.fileUploadInput = document.getElementById('file-upload-input');
    this.uploadCategory = document.getElementById('upload-category');
    this.fileListPreview = document.getElementById('file-list-preview');
    this.btnUpload = document.getElementById('btn-submit-upload');

    this.textTitleInput = document.getElementById('text-title-input');
    this.textTypeSelect = document.getElementById('text-type-select');
    this.textContentInput = document.getElementById('text-content-input');
    this.btnText = document.getElementById('btn-submit-text');

    if (this.statusBox) {
      this.statusBox.style.display = 'none';
    }

    this._bindEvents();
  },

  _bindEvents() {
    // Dismiss button for status box
    if (this.statusClose) {
      this.statusClose.addEventListener('click', () => {
        if (this.statusBox) this.statusBox.style.display = 'none';
      });
    }

    // 1. GitHub Ingestion Form
    if (this.formGithub) {
      this.formGithub.addEventListener('submit', async (e) => {
        e.preventDefault();
        const repo = this.ghRepoInput.value.trim();
        if (!repo) return;
        const branch = this.ghBranchInput.value.trim() || 'main';
        const token = this.ghTokenInput.value.trim() || null;

        this._setStatus('loading', 'Indexing GitHub Repository...', `Connecting to ${repo} (${branch}), fetching tree and chunking files...`);
        this.btnGithub.disabled = true;

        try {
          const res = await ApiClient.post('/api/ingest/github', { repo, branch, token });
          this._setStatus('success', 'Repository Successfully Indexed!', `${res.message} Total store documents: ${res.total_in_store}`);
          Toast.show(res.message, 'success');
          KnowledgeBase.checkHealth();
          SourcesView.load(true);
          this.ghRepoInput.value = '';
        } catch (err) {
          this._setStatus('error', 'GitHub Ingestion Failed', err.message);
          Toast.show(`Ingest error: ${err.message}`, 'error');
        } finally {
          this.btnGithub.disabled = false;
        }
      });
    }

    // 2. File Upload Form
    if (this.fileUploadInput) {
      this.fileUploadInput.addEventListener('change', () => {
        const files = Array.from(this.fileUploadInput.files || []);
        if (!files.length) {
          this.fileListPreview.innerHTML = '';
          return;
        }
        this.fileListPreview.innerHTML = files.map(f => `
          <div class="file-item-chip">
            <span class="file-chip-name">${escapeHtml(f.name)}</span>
            <span class="file-chip-size">(${(f.size / 1024).toFixed(1)} KB)</span>
          </div>
        `).join('');
      });
    }

    if (this.formUpload) {
      this.formUpload.addEventListener('submit', async (e) => {
        e.preventDefault();
        const files = this.fileUploadInput.files;
        if (!files || !files.length) {
          Toast.show('Please select at least one file to upload.', 'error');
          return;
        }
        const category = this.uploadCategory.value;
        const formData = new FormData();
        for (let i = 0; i < files.length; i++) {
          formData.append('files', files[i]);
        }
        formData.append('category', category);

        this._setStatus('loading', 'Uploading & Chunking Files...', `Processing ${files.length} files, embedding into ChromaDB...`);
        this.btnUpload.disabled = true;

        try {
          const response = await fetch(`${API_BASE}/api/ingest/upload`, {
            method: 'POST',
            body: formData,
          });
          if (!response.ok) {
            const err = await response.json().catch(() => ({ detail: 'Upload error' }));
            throw new Error(err.detail || 'Upload failed');
          }
          const res = await response.json();
          this._setStatus('success', 'Files Successfully Indexed!', `${res.message} Total store documents: ${res.total_in_store}`);
          Toast.show(res.message, 'success');
          KnowledgeBase.checkHealth();
          SourcesView.load(true);
          this.formUpload.reset();
          this.fileListPreview.innerHTML = '';
        } catch (err) {
          this._setStatus('error', 'File Upload Failed', err.message);
          Toast.show(`Upload error: ${err.message}`, 'error');
        } finally {
          this.btnUpload.disabled = false;
        }
      });
    }

    // 3. Direct Text / Runbook Form
    if (this.formText) {
      this.formText.addEventListener('submit', async (e) => {
        e.preventDefault();
        const title = this.textTitleInput.value.trim();
        const content = this.textContentInput.value.trim();
        const sourceType = this.textTypeSelect.value;
        if (!title || !content) return;

        this._setStatus('loading', 'Embedding Text...', `Splitting into chunks and calculating dense embeddings...`);
        this.btnText.disabled = true;

        try {
          const res = await ApiClient.post('/api/ingest/text', {
            title,
            content,
            source_type: sourceType,
          });
          this._setStatus('success', 'Document Saved & Embedded!', `${res.message} Total store documents: ${res.total_in_store}`);
          Toast.show(res.message, 'success');
          KnowledgeBase.checkHealth();
          SourcesView.load(true);
          this.textTitleInput.value = '';
          this.textContentInput.value = '';
        } catch (err) {
          this._setStatus('error', 'Text Ingestion Failed', err.message);
          Toast.show(`Text error: ${err.message}`, 'error');
        } finally {
          this.btnText.disabled = false;
        }
      });
    }
  },

  _setStatus(type, title, desc) {
    if (!this.statusBox) return;
    this.statusBox.style.display = 'flex';
    this.statusBox.className = `ingest-status-box status-${type}`;
    this.statusTitle.textContent = title;
    this.statusDesc.textContent = desc;
    if (this.spinner) {
      this.spinner.style.display = type === 'loading' ? 'block' : 'none';
    }
  },
};


// ── KnowledgeBase Manager ────────────────────────────────────────────────────
const KnowledgeBase = {
  init() {
    this.dot = document.getElementById('kb-dot');
    this.label = document.getElementById('kb-label');
    this.seedBtn = document.getElementById('btn-seed');

    this.seedBtn.addEventListener('click', () => this.sync());
    this.checkHealth();
  },

  async checkHealth() {
    this.dot.setAttribute('data-state', 'loading');
    this.label.textContent = 'Checking…';
    this.seedBtn.disabled = true;

    try {
      const stats = await ApiClient.get('/api/stats');
      const count = stats.total_documents || 0;
      AppState.set({ kbReady: count > 0, kbCount: count });

      this.dot.setAttribute('data-state', count > 0 ? 'ready' : 'loading');
      this.label.textContent = count > 0 ? `${count} docs indexed` : 'No documents';
      this.seedBtn.disabled = false;
    } catch (err) {
      console.warn('Backend not yet reachable:', err.message);
      this.dot.setAttribute('data-state', 'error');
      this.label.textContent = 'Server offline';
      this.seedBtn.disabled = false;
    }
  },

  async sync() {
    this.seedBtn.disabled = true;
    this.seedBtn.setAttribute('aria-busy', 'true');
    this.seedBtn.textContent = 'Syncing…';
    this.dot.setAttribute('data-state', 'loading');
    this.label.textContent = 'Indexing knowledge…';

    try {
      const res = await ApiClient.post('/api/seed', {});
      Toast.show(res.message || 'Knowledge base synced', 'success');
      AppState.set({ kbReady: true, kbCount: res.total_in_store });

      this.dot.setAttribute('data-state', 'ready');
      this.label.textContent = `${res.total_in_store} docs indexed`;
      SourcesView.load(true);
    } catch (err) {
      console.error('Sync failed:', err);
      Toast.show(`Sync failed: ${err.message}`, 'error');
      this.dot.setAttribute('data-state', 'error');
      this.label.textContent = 'Sync error';
    } finally {
      this.seedBtn.disabled = false;
      this.seedBtn.setAttribute('aria-busy', 'false');
      this.seedBtn.textContent = 'Sync Knowledge Base';
    }
  },
};

// ── Utility: HTML Escaping ───────────────────────────────────────────────────
function escapeHtml(str) {
  if (typeof str !== 'string') return '';
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

// ── Bootstrapping ────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  AppState.init();
  Toast.init();
  KnowledgeBase.init();
  HistorySidebar.init();
  ChatView.init();
  SourcesView.init();
  IngestView.init();
  Router.init();

  // ── Agent Mode Toggle ────────────────────────────────────────────────────
  const modeToggle = document.getElementById('agent-mode-toggle');
  if (modeToggle) {
    const modeBtns = modeToggle.querySelectorAll('.mode-btn');
    const currentMode = AppState.get().agentMode || 'single';

    // Restore saved mode
    modeBtns.forEach((btn) => {
      btn.classList.toggle('active', btn.getAttribute('data-mode') === currentMode);
    });

    modeBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.getAttribute('data-mode');
        modeBtns.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        AppState.set({ agentMode: mode });
        Toast.show(
          mode === 'multi'
            ? '🧠 Multi-Agent Supervisor mode activated'
            : '⚡ Fast ReAct single-agent mode activated',
          'info'
        );
      });
    });
  }
});
