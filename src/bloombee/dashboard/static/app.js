"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, digits = 2) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(digits).replace(/\.?0+$/, ""));

const state = { peerNames: {}, info: null, swarm: null, nodes: [], stats: null, activeTab: "swarm", generating: false };

const store = {
  get(key, fallback = null) { try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch { /* private mode */ } },
};

// ------------------------------------------------------------------ helpers

function toast(message, bad = false) {
  const el = $("#toast");
  el.textContent = message;
  el.classList.toggle("bad", bad);
  el.classList.remove("hidden");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => el.classList.add("hidden"), 3500);
}

async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  const token = $("#admin-token").value.trim();
  if (token) headers["X-Admin-Token"] = token;
  if (options.body && typeof options.body !== "string") {
    headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(options.body);
  }
  const res = await fetch(path, { ...options, headers });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch { /* not json */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json();
}

function ago(ts) {
  if (!ts) return "";
  const s = Math.max(0, Math.round(Date.now() / 1000 - ts));
  return s < 2 ? "только что" : `${s} с назад`;
}

function spansText(spans) {
  return Object.entries(spans || {})
    .map(([prefix, list]) => list.map(([a, b]) => `${a}:${b}`).join(", ") + (Object.keys(spans).length > 1 ? ` (${prefix})` : ""))
    .join("; ");
}

function peerLabel(peer) {
  if (peer.public_name) return peer.public_name;
  // No --public_name: name the peer after its local container, matched by IP.
  const host = (peer.address || "").split(":")[0];
  const node = host && state.nodes.find((n) => n.role === "server" && n.ips.includes(host));
  if (node) state.peerNames[peer.peer_id] = node.name; // remember: a stopped container loses its IP
  return state.peerNames[peer.peer_id] || peer.short_id;
}

// ------------------------------------------------------------------ tabs

function showTab(tab) {
  state.activeTab = tab;
  $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
  store.set("bb.tab", tab);
  if (location.hash !== `#${tab}`) history.replaceState(null, "", `#${tab}`);
  if (tab === "nodes") refreshNodes();
  if (tab === "chat") refreshStats();
}

// ------------------------------------------------------------------ swarm

async function refreshSwarm() {
  try {
    state.swarm = await api("/api/swarm");
    $("#conn-dot").className = "dot ok";
    $("#conn-text").textContent = state.swarm.updated_at ? `DHT обновлена ${ago(state.swarm.updated_at)}` : "жду первые данные из DHT…";
  } catch (err) {
    $("#conn-dot").className = "dot bad";
    $("#conn-text").textContent = "панель недоступна";
    return;
  }
  renderSwarm();
  renderModelSelect();
}

function renderSwarm() {
  const s = state.swarm;
  const err = $("#swarm-error");
  err.classList.toggle("hidden", !s.error);
  err.textContent = s.error ? `Ошибка опроса DHT: ${s.error}` : "";

  const online = s.peers.filter((p) => p.state === "online").length;
  const totalBlocks = s.models.reduce((a, m) => a + m.num_blocks, 0);
  const covered = s.models.reduce((a, m) => a + m.covered_blocks, 0);
  $("#kpi-models").textContent = s.models.length;
  $("#kpi-servers").textContent = `${online} / ${s.peers.length}`;
  $("#kpi-coverage").textContent = totalBlocks ? `${Math.round((100 * covered) / totalBlocks)}%` : "–";
  $("#swarm-updated").textContent = s.updated_at ? `обновлено ${ago(s.updated_at)}` : "";

  const peersById = Object.fromEntries(s.peers.map((p) => [p.peer_id, p]));
  $("#models").innerHTML = s.models.length
    ? s.models.map((m) => modelCard(m, peersById)).join("")
    : `<div class="card"><p class="muted">В DHT пока нет моделей. Запустите хотя бы один сервер (воркер) с этим bootstrap.</p></div>`;

  const tbody = $("#peers-table tbody");
  $("#peers-empty").classList.toggle("hidden", s.peers.length > 0);
  tbody.innerHTML = s.peers
    .map((p) => {
      const pings = Object.entries(p.next_pings_ms || {}).map(([k, v]) => {
        const target = s.peers.find((q) => q.short_id === k);
        return `${esc(target ? peerLabel(target) : k)}: ${fmt(v, 1)} мс`;
      }).join("<br>");
      const stateBadge = p.state === "online" ? "ok" : p.state === "joining" ? "warn" : "bad";
      const stateText = p.state === "unreachable" ? "не отвечает" : p.state;
      return `<tr>
        <td><div class="peer-name">${esc(peerLabel(p))}</div><div class="mono muted" title="${esc(p.peer_id)}">${esc(p.short_id)}</div></td>
        <td><span class="badge ${stateBadge}" title="${p.state === "unreachable" ? "Узел объявлен в DHT, но не отвечает на ping: скорее всего остановлен, запись скоро истечёт" : ""}">${esc(stateText)}</span>${p.rtt_ms !== null && p.rtt_ms !== undefined ? `<div class="muted small">ping ${fmt(p.rtt_ms, 1)} мс</div>` : ""}${p.using_relay ? ' <span class="badge info" title="Узел доступен только через relay">relay</span>' : ""}</td>
        <td class="mono">${esc(p.address || "–")}</td>
        <td class="mono">${esc(spansText(p.spans))}</td>
        <td>${fmt(p.throughput)}${p.inference_rps ? `<div class="muted small">инференс ${fmt(p.inference_rps)} rps</div>` : ""}</td>
        <td>${p.cache_tokens_left ?? "–"}</td>
        <td>${esc(p.torch_dtype || "–")}${p.quant_type && p.quant_type !== "none" ? `<div class="muted small">${esc(p.quant_type)}</div>` : ""}</td>
        <td>${esc(p.version || "–")}</td>
        <td class="small">${pings || '<span class="muted">–</span>'}</td>
      </tr>`;
    })
    .join("");
}

function modelCard(m, peersById) {
  const cells = m.blocks
    .map((b) => {
      const n = Math.min(3, b.online.length);
      const names = [...b.online.map((id) => peersById[id]), ...b.joining.map((id) => peersById[id])]
        .filter(Boolean).map(peerLabel).join(", ");
      const dead = (b.unreachable || []).length;
      const title = `блок ${b.index}: ${b.online.length ? names : "никто не обслуживает"}${b.joining.length ? ` (подключаются: ${b.joining.length})` : ""}${dead ? ` (не отвечают: ${dead})` : ""}`;
      return `<div class="cell ${b.joining.length && !b.online.length ? "joining" : ""}" data-n="${n}" title="${esc(title)}"></div>`;
    })
    .join("");
  const serving = Object.values(peersById).filter((p) => p.spans && p.spans[m.dht_prefix]);
  const rows = serving
    .map((p) => {
      const bars = p.spans[m.dht_prefix]
        .map(([a, b]) => {
          const left = (100 * a) / m.num_blocks;
          const width = (100 * (b - a)) / m.num_blocks;
          return `<div class="span-bar ${p.state !== "online" ? "joining" : ""}${p.state === "unreachable" ? " dead" : ""}" style="left:${left}%;width:${width}%" title="${a}:${b}"><span>${a}:${b}</span></div>`;
        })
        .join("");
      return `<div class="span-row"><div class="mono" title="${esc(p.peer_id)}">${esc(peerLabel(p))}</div><div class="span-track">${bars}</div></div>`;
    })
    .join("");
  const status = m.healthy
    ? '<span class="badge ok">все блоки обслуживаются</span>'
    : `<span class="badge bad">не хватает ${m.num_blocks - m.covered_blocks} из ${m.num_blocks} блоков</span>`;
  return `<div class="card">
    <div class="model-head">
      <h2>${esc(m.name)}</h2>${status}
      <span class="muted small">префикс DHT <span class="mono">${esc(m.dht_prefix)}</span> · ${m.num_blocks} блоков · ${m.num_servers} серверов</span>
    </div>
    <div class="coverage" style="grid-template-columns: repeat(${m.num_blocks}, minmax(0, 1fr))">${cells}</div>
    <div class="axis"><span>0</span><span>${Math.floor(m.num_blocks / 2)}</span><span>${m.num_blocks - 1}</span></div>
    <div class="legend">
      <span><i style="background:var(--cell-0)"></i>нет сервера</span>
      <span><i style="background:var(--cell-1)"></i>1 сервер</span>
      <span><i style="background:var(--cell-2)"></i>2 сервера</span>
      <span><i style="background:var(--cell-3)"></i>3+ (избыточность)</span>
    </div>
    <div class="spans">${rows}</div>
  </div>`;
}

// ------------------------------------------------------------------ chat

function renderModelSelect() {
  const select = $("#chat-model");
  const models = state.swarm ? state.swarm.models : [];
  const options = models.map((m) => ({ value: m.dht_prefix, label: `${m.name}${m.healthy ? "" : " (не все блоки!)"}` }));
  for (const prefix of state.info?.configured_models || []) {
    if (!options.some((o) => o.value === prefix)) options.push({ value: prefix, label: `${prefix} (нет в DHT)` });
  }
  const current = select.value || store.get("bb.model");
  const html = options.map((o) => `<option value="${esc(o.value)}">${esc(o.label)}</option>`).join("");
  if (select.dataset.html !== html) {
    select.innerHTML = html || '<option value="">нет моделей</option>';
    select.dataset.html = html;
    if (current && options.some((o) => o.value === current)) select.value = current;
  }
}

function addMessage(role, text) {
  $("#chat-empty")?.remove();
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  el.innerHTML = `<div class="msg-role">${role === "user" ? "Вы" : "Модель"}</div><div class="msg-body"></div>`;
  $(".msg-body", el).textContent = text;
  $("#chat-log").appendChild(el);
  $("#chat-log").scrollTop = $("#chat-log").scrollHeight;
  return el;
}

function statsChips(st) {
  const chips = [
    ["до 1-го токена", st.ttft_s !== undefined ? `${fmt(st.ttft_s, 3)} с` : null],
    ["скорость", st.decode_tokens_per_s ? `${fmt(st.decode_tokens_per_s)} ток/с` : null],
    ["шаг p50", st.step_ms_p50 !== undefined ? `${fmt(st.step_ms_p50, 1)} мс` : null],
    ["токены", `${st.prompt_tokens} → ${st.generated_tokens}`],
    ["всего", st.total_s !== undefined ? `${fmt(st.total_s, 2)} с` : null],
  ];
  return chips.filter(([, v]) => v !== null).map(([k, v]) => `<span class="chip">${esc(k)} <b>${esc(v)}</b></span>`).join("");
}

function routeHtml(route) {
  if (!route || !route.length) return "";
  return '<span>маршрут:</span>' + route
    .map((h) => {
      const peer = state.swarm?.peers.find((p) => p.peer_id === h.peer_id);
      const label = peer ? peerLabel(peer) : h.public_name || h.short_id;
      return `<span class="hop" title="${esc(h.peer_id)}">${esc(label)} [${h.start}:${h.end}]</span>`;
    })
    .join("<span>→</span>");
}

async function sendPrompt(event) {
  event.preventDefault();
  if (state.generating) return;
  const prompt = $("#chat-prompt").value.trim();
  const dhtPrefix = $("#chat-model").value;
  if (!prompt) return;
  if (!dhtPrefix) { toast("Нет доступной модели", true); return; }
  store.set("bb.model", dhtPrefix);

  addMessage("user", prompt);
  const bot = addMessage("bot", "");
  const body = $(".msg-body", bot);
  body.classList.add("caret");
  const status = document.createElement("div");
  status.className = "msg-status";
  bot.appendChild(status);
  const route = document.createElement("div");
  route.className = "route";
  bot.appendChild(route);

  state.generating = true;
  $("#chat-send").disabled = true;
  $("#chat-prompt").value = "";

  const payload = {
    dht_prefix: dhtPrefix,
    prompt,
    max_new_tokens: Number($("#chat-max-tokens").value),
    temperature: Number($("#chat-temp").value),
    top_p: Number($("#chat-topp").value),
    use_chat_template: $("#chat-template").checked,
    system_prompt: $("#chat-system").value.trim() || null,
  };

  try {
    const res = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    if (!res.ok || !res.body) throw new Error((await res.text()) || res.statusText);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    const started = performance.now();
    let tokens = 0;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buffer.indexOf("\n\n")) >= 0) {
        const chunk = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        if (!chunk.startsWith("data: ")) continue;
        const ev = JSON.parse(chunk.slice(6));
        if (ev.type === "status") status.textContent = ev.message;
        else if (ev.type === "route") route.innerHTML = routeHtml(ev.route);
        else if (ev.type === "token") {
          tokens += 1;
          body.textContent += ev.text;
          status.textContent = `${tokens} ток. · ${fmt(tokens / ((performance.now() - started) / 1000), 1)} ток/с`;
          $("#chat-log").scrollTop = $("#chat-log").scrollHeight;
        } else if (ev.type === "done") {
          status.remove();
          if (!body.textContent) body.innerHTML = '<span class="muted">(пустой ответ)</span>';
          const chips = document.createElement("div");
          chips.className = "msg-stats";
          chips.innerHTML = statsChips(ev.stats);
          bot.appendChild(chips);
        } else if (ev.type === "error") {
          status.remove();
          const e = document.createElement("div");
          e.className = "msg-error";
          e.textContent = `Ошибка: ${ev.message}`;
          bot.appendChild(e);
        }
      }
    }
  } catch (err) {
    status.textContent = "";
    const e = document.createElement("div");
    e.className = "msg-error";
    e.textContent = `Ошибка запроса: ${err.message}`;
    bot.appendChild(e);
  } finally {
    body.classList.remove("caret");
    state.generating = false;
    $("#chat-send").disabled = false;
    refreshStats();
  }
}

async function refreshStats() {
  try { state.stats = await api("/api/stats"); } catch { return; }
  const t = state.stats.totals;
  const rows = [
    ["Запросов", `${t.requests}${t.failed ? ` (ошибок ${t.failed})` : ""}`],
    ["Токенов промпта", t.prompt_tokens],
    ["Сгенерировано токенов", t.generated_tokens],
    ["Средняя скорость", t.avg_decode_tokens_per_s ? `${fmt(t.avg_decode_tokens_per_s)} ток/с` : "–"],
    ["Среднее время до 1-го токена", t.avg_ttft_s ? `${fmt(t.avg_ttft_s, 3)} с` : "–"],
    ["Время генерации", `${fmt(t.busy_seconds, 1)} с`],
  ];
  $("#stats-totals").innerHTML = rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
  $("#kpi-speed").textContent = t.avg_decode_tokens_per_s ? fmt(t.avg_decode_tokens_per_s, 1) : "–";

  const hist = state.stats.history.slice(-30);
  const max = Math.max(1, ...hist.map((h) => h.decode_tokens_per_s || 0));
  $("#stats-spark").innerHTML = hist
    .map((h) => {
      const v = h.decode_tokens_per_s || 0;
      const title = h.ok ? `${fmt(v)} ток/с, ${h.generated_tokens} ток., ${fmt(h.total_s, 2)} с` : `ошибка: ${h.error}`;
      return `<div class="bar ${h.ok ? "" : "fail"}" style="height:${h.ok ? Math.max(2, (100 * v) / max) : 100}%" title="${esc(title)}"></div>`;
    })
    .join("");
  $("#stats-note").textContent = hist.length ? `последние ${hist.length} запросов, максимум ${fmt(max, 1)} ток/с` : "пока нет запросов";
}

// ------------------------------------------------------------------ nodes

function matchPeer(node) {
  const peers = state.swarm ? state.swarm.peers : [];
  return peers.find((p) => {
    const host = (p.address || "").split(":")[0];
    if (host && node.ips.includes(host)) return true;
    if (node.public_name && p.public_name === node.public_name) return true;
    if (node.announce && p.address && node.announce.includes(`/${host}/tcp/${p.address.split(":")[1]}`)) return true;
    return false;
  });
}

async function refreshNodes() {
  const box = $("#nodes-unavailable");
  const docker = state.info?.docker;
  if (docker && !docker.available) {
    box.textContent = `Управление узлами недоступно: ${docker.error}. Чтобы включить, запустите панель с доступом к Docker (-v /var/run/docker.sock:/var/run/docker.sock).`;
    box.classList.remove("hidden");
  }
  try {
    state.nodes = (await api("/api/nodes")).nodes;
    box.classList.add("hidden");
  } catch (err) {
    box.textContent = `Управление узлами недоступно: ${err.message}`;
    box.classList.remove("hidden");
    state.nodes = [];
  }
  renderNodes();
}

function renderNodes() {
  const tbody = $("#nodes-table tbody");
  $("#nodes-empty").classList.toggle("hidden", state.nodes.length > 0);
  tbody.innerHTML = state.nodes
    .map((n) => {
      const peer = n.role === "server" ? matchPeer(n) : null;
      const dht = n.role !== "server" ? '<span class="muted">–</span>'
        : peer ? `<span class="badge ${peer.state === "online" ? "ok" : "warn"}">${esc(peer.state)}</span> <span class="mono muted">${esc(peer.short_id)}</span>`
        : '<span class="badge bad">не виден</span>';
      const statusBadge = n.running ? "ok" : n.status === "created" ? "warn" : "bad";
      const btn = (action, label, cls = "") => `<button class="btn small ${cls}" data-action="${action}" data-name="${esc(n.name)}">${label}</button>`;
      const actions = [
        n.running ? btn("stop", "Стоп") : btn("start", "Старт"),
        btn("restart", "Перезапуск"),
        btn("logs", "Логи"),
        n.created_by_dashboard ? btn("remove", "Удалить", "danger") : "",
      ].join("");
      return `<tr>
        <td><div class="peer-name">${esc(n.name)}</div><div class="mono muted">${esc(n.image)}</div></td>
        <td>${esc(n.role)}${n.gpu ? ' <span class="badge info">GPU</span>' : ""}</td>
        <td><span class="badge ${statusBadge}">${esc(n.status)}</span></td>
        <td class="mono">${esc(n.blocks || "–")}</td>
        <td class="mono">${esc(n.ips.join(", ") || n.network_mode || "–")}</td>
        <td class="small">${esc(n.model || "–")}</td>
        <td>${dht}</td>
        <td><div class="actions">${actions}</div></td>
      </tr>`;
    })
    .join("");

  const servers = state.nodes.filter((n) => n.role === "server");
  const select = $("#add-template");
  const prev = select.value;
  select.innerHTML = servers.map((n) => `<option value="${esc(n.name)}">${esc(n.name)} (${esc(n.blocks || "?")})</option>`).join("")
    || '<option value="">нет воркеров для шаблона</option>';
  if (servers.some((n) => n.name === prev)) select.value = prev;
  updateAddHint();
}

function updateAddHint() {
  const model = state.swarm?.models?.[0];
  if (!model) { $("#add-hint").textContent = ""; return; }
  const gaps = model.blocks.filter((b) => !b.online.length).map((b) => b.index);
  $("#add-hint").textContent = gaps.length
    ? `У модели ${model.name} нет серверов для блоков: ${compactRanges(gaps)}. Укажите их в поле «Блоки».`
    : `Модель ${model.name}: ${model.num_blocks} блоков, все обслуживаются. Новый воркер добавит избыточность.`;
  if (gaps.length && !$("#add-blocks").value) $("#add-blocks").placeholder = `${gaps[0]}:${gaps[gaps.length - 1] + 1}`;
}

function compactRanges(list) {
  const out = [];
  for (const i of list) {
    const last = out[out.length - 1];
    if (last && last[1] === i) last[1] = i + 1; else out.push([i, i + 1]);
  }
  return out.map(([a, b]) => (b - a === 1 ? `${a}` : `${a}:${b}`)).join(", ");
}

async function nodeAction(action, name) {
  if (action === "logs") {
    try {
      const data = await api(`/api/nodes/${encodeURIComponent(name)}/logs?tail=400`);
      $("#logs-title").textContent = `Логи ${name}`;
      $("#logs-body").textContent = data.logs || "(пусто)";
      $("#logs-dialog").showModal();
      $("#logs-body").scrollTop = $("#logs-body").scrollHeight;
    } catch (err) { toast(err.message, true); }
    return;
  }
  if (action === "remove" && !window.confirm(`Удалить контейнер ${name}?`)) return;
  try {
    toast(`${name}: выполняю…`);
    await api(`/api/nodes/${encodeURIComponent(name)}/${action}`, { method: "POST" });
    toast(`${name}: готово`);
  } catch (err) { toast(err.message, true); }
  refreshNodes();
}

async function addWorker(event) {
  event.preventDefault();
  const body = { template: $("#add-template").value, blocks: $("#add-blocks").value.trim(), name: $("#add-name").value.trim() || null };
  if (!body.template) { toast("Нужен хотя бы один запущенный воркер как шаблон", true); return; }
  try {
    const res = await api("/api/nodes", { method: "POST", body });
    toast(`Запущен ${res.node.name} (блоки ${res.node.blocks})`);
    $("#add-blocks").value = "";
    $("#add-name").value = "";
  } catch (err) { toast(err.message, true); }
  refreshNodes();
}

// ------------------------------------------------------------------ init

function bindRange(id, labelId, digits) {
  const input = $(id);
  const saved = store.get(`bb.${id}`);
  if (saved !== null) input.value = saved;
  const update = () => { $(labelId).textContent = digits ? Number(input.value).toFixed(digits) : input.value; store.set(`bb.${id}`, input.value); };
  input.addEventListener("input", update);
  update();
}

async function init() {
  $$(".tab").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
  $("#chat-form").addEventListener("submit", sendPrompt);
  $("#chat-prompt").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) sendPrompt(e); });
  $("#nodes-refresh").addEventListener("click", refreshNodes);
  $("#add-form").addEventListener("submit", addWorker);
  $("#nodes-table").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-action]");
    if (b) nodeAction(b.dataset.action, b.dataset.name);
  });
  $("#logs-close").addEventListener("click", () => $("#logs-dialog").close());
  const tokenInput = $("#admin-token");
  tokenInput.value = store.get("bb.token", "");
  tokenInput.addEventListener("change", () => store.set("bb.token", tokenInput.value));
  bindRange("#chat-max-tokens", "#max-tokens-val", 0);
  bindRange("#chat-temp", "#temp-val", 1);
  bindRange("#chat-topp", "#topp-val", 2);

  try { state.info = await api("/api/info"); } catch { /* shown by refreshSwarm */ }
  if (state.info && !state.info.admin_token_required) tokenInput.classList.add("hidden");

  const initial = (location.hash || "").slice(1) || store.get("bb.tab", "swarm");
  showTab(["swarm", "chat", "nodes"].includes(initial) ? initial : "swarm");
  if (state.info?.docker?.available) await refreshNodes();
  await refreshSwarm();
  refreshStats();
  setInterval(refreshSwarm, 3000);
  setInterval(() => { if (state.activeTab === "nodes" || state.info?.docker?.available) refreshNodes(); }, 5000);
}

init();
