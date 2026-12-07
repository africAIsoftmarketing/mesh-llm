"use strict";
const $ = (id) => document.getElementById(id);
const tok = new URLSearchParams(location.search).get("t") || sessionStorage.getItem("meshgpu-t") || "";
sessionStorage.setItem("meshgpu-t", tok);
if (location.search) history.replaceState(null, "", "/");

async function api(path, body) {
  const opt = { headers: { "X-MeshGPU-Token": tok } };
  if (body !== undefined) { opt.method = "POST"; opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
  const r = await fetch(path, opt);
  const j = await r.json().catch(() => ({ error: "réponse illisible" }));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

function toast(msg, err) {
  if (!msg) return;
  const t = $("toast"); t.textContent = msg; t.className = "show" + (err ? " err" : "");
  clearTimeout(toast.h); toast.h = setTimeout(() => (t.className = ""), 4200);
}

async function busy(btn, fn) {
  btn.disabled = true;
  try { await fn(); } catch (e) { toast(e.message, true); } finally { btn.disabled = false; }
}

document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + b.dataset.tab));
  if (b.dataset.tab === "mesh") refreshMesh();
  if (b.dataset.tab === "logs" || b.dataset.tab === "engine") refreshLogs();
}));

let cfg = null;
const fields = { model: "model_path", ngl: "ngl", ts: "tensor_split", ctx: "ctx_size", vram: "mesh_vram_gb", mode: "mode",
  node: "node_addr", pin: "node_pin", token: "node_token", join: "mesh_join", image: "image", extra: "extra_args",
  api: "api_port", oll: "ollama_port", console: "console_port" };
const numeric = new Set(["ngl", "ctx_size", "mesh_vram_gb", "api_port", "ollama_port", "console_port"]);

function devicesString() {
  const d = [];
  if ($("d-cuda").checked) d.push("CUDA0");
  if ($("d-mesh").checked) d.push("MeshLLM0");
  return d.join(",") || "none";
}

function fillConfig(c) {
  for (const [id, k] of Object.entries(fields)) $("f-" + id).value = c[k] ?? "";
  $("d-cuda").checked = c.devices.includes("CUDA0");
  $("d-mesh").checked = c.devices.includes("MeshLLM0");
  $("f-gpu").checked = c.use_gpu;
  updatePreview();
}

function readConfig() {
  const c = { ...cfg };
  for (const [id, k] of Object.entries(fields)) c[k] = numeric.has(k) ? Number($("f-" + id).value) : $("f-" + id).value.trim();
  c.devices = devicesString();
  c.use_gpu = $("f-gpu").checked;
  return c;
}

function updatePreview() {
  $("remote-box").classList.toggle("on", $("f-mode").value === "remote");
  $("diag-warn").classList.toggle("on", $("f-mode").value === "local");
  const ts = $("f-ts").value.trim();
  $("dev-preview").textContent = `llama-server -dev ${devicesString()} -ngl ${$("f-ngl").value}` + (ts ? ` -ts ${ts}` : "");
}
["d-cuda", "d-mesh", "f-mode", "f-ngl", "f-ts"].forEach((id) => $(id).addEventListener("input", updatePreview));

function renderChecks(checks, checking) {
  const ul = $("checks");
  if (!checks) { ul.innerHTML = `<li class="opt"><span class="ic">…</span><div>Vérification en cours…</div></li>`; return; }
  ul.innerHTML = "";
  checks.forEach((c, i) => {
    const li = document.createElement("li");
    li.className = c.ok ? "ok" : c.optional ? "opt" : "ko";
    li.style.animationDelay = i * 60 + "ms";
    li.dataset.testid = "prereq-" + c.id;
    li.innerHTML = `<span class="ic">${c.ok ? "✓" : c.optional ? "!" : "✕"}</span>
      <div><b></b><div class="d"></div>${c.advice && !c.ok ? '<div class="adv"></div>' : ""}</div><div></div>`;
    li.querySelector("b").textContent = c.label;
    li.querySelector(".d").textContent = c.detail;
    if (c.advice && !c.ok) li.querySelector(".adv").textContent = c.advice;
    if (c.fix && !c.ok) {
      const b = document.createElement("button");
      b.textContent = c.fix; b.dataset.testid = "fix-" + c.id;
      b.onclick = () => busy(b, async () => { toast("Correction en cours : " + c.fix); await api("/api/prereq/fix", { ID: c.id }); toast("Terminé"); });
      li.lastElementChild.appendChild(b);
    }
    ul.appendChild(li);
  });
  if (checking) ul.insertAdjacentHTML("afterbegin", `<li class="opt"><span class="ic">…</span><div>Nouvelle vérification en cours…</div></li>`);
}

function pill(id, text, cls) { const p = $(id); p.textContent = text; p.className = "pill " + cls; }

async function refreshState() {
  try {
    const s = await api("/api/state");
    if (!cfg) {
      cfg = s.config; fillConfig(cfg);
      $("dep-url").value = s.bundle_url || ""; $("dep-sha").value = s.bundle_sha || "";
      $("dep-owner").textContent = s.owner_token_file || "";
      $("dep-endpoint").value = cfg.mesh_node_id || ""; $("dep-addr").value = cfg.node_addr || "";
      $("f-token").placeholder = s.node_token_set ? "•••••• (enregistré, laisser vide pour conserver)" : "";
      $("f-join").placeholder = s.mesh_join_set ? "•••••• (enregistré, laisser vide pour conserver)" : "";
    }
    renderChecks(s.checks, s.checking);
    const dk = (s.checks || []).find((c) => c.id === "docker-engine");
    pill("pill-docker", "Docker " + (dk ? (dk.ok ? "prêt" : "indisponible") : "…"), dk ? (dk.ok ? "ok" : "ko") : "wait");
    const st = s.container === "running" ? (s.engine_ready ? "prêt" : "chargement…") : s.container === "absent" ? "arrêté" : s.container;
    pill("pill-engine", "Moteur " + st, s.engine_ready ? "ok" : s.container === "running" ? "wait" : "");
    $("s-state").textContent = st;
    $("api-url").textContent = s.api_url;
    $("lm-url").textContent = s.api_url;
    $("oll-url").textContent = s.ollama_url;
    $("journal").textContent = s.journal.join("\n");
    if (s.engine_ready) {
      const m = await api("/api/metrics");
      if (m.predicted_tokens_seconds) $("s-toks").textContent = m.predicted_tokens_seconds.toFixed(1);
    }
  } catch (e) { pill("pill-engine", "Interface déconnectée", "ko"); }
}

async function refreshLogs() {
  try {
    const l = await api("/api/logs");
    $("clogs").textContent = l.logs;
    const s = l.summary;
    $("s-layers").textContent = s.mesh_layers || "—";
    $("s-offload").textContent = s.offloaded || "—";
    $("s-mode").textContent = s.mesh_mode ? (s.mesh_mode === "local" ? "DIAGNOSTIC LOCAL (PC)" : "nœud distant") : "—";
    $("s-mode").style.color = s.mesh_mode === "local" ? "var(--red)" : "";
    if (s.last_eval_tok_s && $("s-toks").textContent === "—") $("s-toks").textContent = s.last_eval_tok_s;
    $("s-buffers").textContent = Object.entries(s.buffers).map(([k, v]) => `${k} : ${v}`).join("   ·   ");
    $("mesh-lines").textContent = (s.mesh_log_lines || []).join("\n");
    $("s-wt").textContent = s.weights_offered_mib ? s.weights_offered_mib + " Mio" + (s.tunnel_up_mib ? ` (tunnel : ${s.tunnel_up_mib} Mio réellement envoyés)` : "") : "—";
    $("s-act").textContent = s.act_up_kib ? `${s.act_up_kib} Kio / ${s.act_down_kib} Kio` : "—";
    $("s-hs").textContent = s.handshake_ms ? s.handshake_ms + " ms" : "—";
    // decode ceiling (docs/choix-techniques.md §5.4): ~1 round trip per token; RTT ~ handshake when the mesh gives none
    if (s.handshake_ms && $("s-ceil").textContent === "—") $("s-ceil").textContent = "≈ " + (1000 / Math.max(0.5, +s.handshake_ms)).toFixed(0) + " t/s max (RTT ≈ poignée de main)";
    $("s-fatal").classList.toggle("on", !!s.fatal); $("s-fatal").textContent = s.fatal || "";
  } catch (e) { /* container not running */ }
}

async function refreshMesh(quiet) {
  try {
    const m = await api("/api/mesh");
    if (!m.reachable) {
      pill("pill-mesh", "Maillage hors ligne", "");
      $("mesh-summary").innerHTML = "";
      $("mesh-raw").textContent = "Console mesh-llm injoignable : " + m.error;
      return;
    }
    const st = m.status, peers = m.ranked_peers || [];
    pill("pill-mesh", `Maillage : ${peers.length} pair(s)`, peers.length ? "ok" : "wait");
    const best = peers[0];
    // decode ceiling: one round trip per generated token per MeshLLM0 boundary (see docs/choix-techniques.md)
    if (best && best.rtt_ms > 0) $("s-ceil").textContent = (1000 / best.rtt_ms).toFixed(0) + " t/s max";
    const items = [["Pairs", peers.length], ["Ce nœud", st.node_id || "—"], ["Rôle", st.is_client ? "client" : "hôte"],
      ["Publication", st.publication_state || "—"], ["Version mesh-llm", st.version || "—"],
      ["Nœud recommandé", best ? (best.hostname || best.id) : "—"],
      ["VRAM · RTT", best ? `${best.vram_gb} Go · ${best.rtt_ms} ms` : "—"]];
    $("mesh-summary").innerHTML = "";
    items.forEach(([k, v]) => {
      const d = document.createElement("div"); d.className = "stat";
      d.innerHTML = "<span></span><b></b>"; d.firstChild.textContent = k; d.lastChild.textContent = String(v).length > 24 ? String(v).slice(0, 23) + "…" : String(v); d.title = String(v);
      $("mesh-summary").appendChild(d);
    });
    $("mesh-raw").textContent = peers.map((p, i) => `${i === 0 ? "★" : " "} ${(p.hostname || p.id).padEnd(28)} ${p.role.padEnd(8)} VRAM ${String(p.vram_gb).padStart(6)} Go  RTT ${String(p.rtt_ms).padStart(5)} ms  score ${p.score.toFixed(2)}  ${(p.serving_models || []).join(", ")}`).join("\n")
      + "\n\n" + JSON.stringify({ ...st, token: st.token ? "(jeton d'invitation masqué)" : undefined }, null, 2);
  } catch (e) { if (!quiet) toast(e.message, true); }
}

$("btn-recheck").onclick = (e) => busy(e.target, async () => { await api("/api/prereq", {}); toast("Vérification lancée"); });
$("btn-pick").onclick = (e) => busy(e.target, async () => { const r = await api("/api/pickfile", {}); if (r.path) $("f-model").value = r.path; });
$("btn-save").onclick = (e) => busy(e.target, async () => { cfg = await api("/api/config", readConfig()); toast("Configuration enregistrée"); });
$("btn-devices").onclick = (e) => busy(e.target, async () => {
  $("devices-out").textContent = "Détection en cours (démarrage d'un conteneur éphémère)…";
  let r;
  try { r = await api("/api/devices"); }
  catch (err) { $("devices-out").textContent = "Échec de la détection : " + err.message; throw err; }
  $("devices-out").textContent = "Carte(s) NVIDIA de l'hôte :\n" + (r.host || "aucune") + "\n\nPériphériques vus par le moteur :\n" + (r.engine || r.engine_error);
});
$("btn-start").onclick = (e) => busy(e.target, async () => { cfg = await api("/api/config", readConfig()); await api("/api/start", {}); toast("Moteur en cours de démarrage"); });
$("btn-stop").onclick = (e) => busy(e.target, async () => { await api("/api/stop", {}); toast("Moteur arrêté"); });
$("btn-test").onclick = (e) => busy(e.target, async () => {
  $("t-out").textContent = "Génération…";
  let r;
  try { r = await api("/api/test", { Prompt: $("t-prompt").value }); }
  catch (err) { $("t-out").textContent = "Échec du test : " + err.message; throw err; }
  $("t-out").textContent = r.text + `\n\n— ${r.tokens} tokens · ${r.tok_per_s.toFixed(1)} tokens/s · prompt ${r.prompt_tok_per_s.toFixed(1)} tokens/s · latence totale ${r.latency_ms} ms`;
  $("s-toks").textContent = r.tok_per_s.toFixed(1);
  $("s-lat").textContent = r.latency_ms + " ms";
  refreshLogs();
});
$("btn-mesh").onclick = (e) => busy(e.target, refreshMesh);
$("btn-copy-url").onclick = () => navigator.clipboard.writeText($("lm-url").textContent).then(() => toast("Adresse copiée"));
$("btn-diag").onclick = (e) => busy(e.target, async () => {
  const r = await api("/api/lmstudio");
  const ul = $("lm-findings"); ul.innerHTML = "";
  const add = (t) => { const li = document.createElement("li"); li.textContent = t; ul.appendChild(li); };
  if (!r.runtimes || !r.runtimes.length) add("Aucun runtime llama.cpp trouvé dans " + r.backends_dir);
  (r.runtimes || []).forEach((d) => { add("Runtime : " + d.dir); d.findings.forEach(add); });
  add("Injection native : " + (r.native_enabled ? "activée" : "désactivée") + " ; tunnel hôte vers le nœud : " + (r.host_tunnel ? "ouvert" : "fermé") +
      (r.native_enabled ? " (gardez MeshGPU ouvert tant que LM Studio utilise MeshLLM0)" : ""));
});
$("btn-native-on").onclick = (e) => busy(e.target, async () => { await api("/api/lmstudio/native", { Enable: true }); toast("Injection activée : redémarrez LM Studio"); });
$("btn-native-off").onclick = (e) => busy(e.target, async () => { await api("/api/lmstudio/native", { Enable: false }); toast("Injection désactivée"); });
$("btn-install").onclick = (e) => busy(e.target, async () => { const r = await api("/api/install", {}); toast("Installé : " + r.path); });
$("btn-quit").onclick = (e) => busy(e.target, async () => {
  await api("/api/quit", {});
  timers.forEach(clearInterval);
  document.body.innerHTML = '<main><h2>MeshGPU est fermé.</h2><p class="hint">Le moteur et ses processus ont été arrêtés. Vous pouvez fermer cet onglet.</p></main>';
});

refreshState();
refreshMesh(true);
const timers = [
  setInterval(refreshState, 3000),
  setInterval(() => refreshMesh(true), 10000),
  setInterval(() => { if (document.querySelector(".tab.active").dataset.tab === "engine") refreshLogs(); }, 4000),
];

$("btn-lm-oneclick").addEventListener("click", async () => {
  const cfg = `Base URL : ${$("lm-url").textContent}\nAPI key : meshgpu\nModèle : ${$("f-model") ? $("f-model").value.split(/[\\/]/).pop() : ""}`;
  try { await navigator.clipboard.writeText(cfg); toast("Configuration LM Studio copiée"); } catch (e) { prompt("Copiez :", cfg); }
});

function deployInput(dry) {
  return { console: $("dep-console").value.trim(), endpoint: $("dep-endpoint").value.trim(), node_addr: $("dep-addr").value.trim(),
    bundle_url: $("dep-url").value.trim(), sha256: $("dep-sha").value.trim(), dry_run: dry };
}
$("btn-deploy-dry").onclick = (e) => busy(e.target, async () => {
  const r = await api("/api/deploy", deployInput(true));
  $("dep-out").textContent = "Aperçu (secret et clé privée masqués) — empreinte : " + r.pin + "\n\n" + r.request;
});
$("btn-deploy").onclick = (e) => busy(e.target, async () => {
  $("dep-out").textContent = "Déploiement en cours…";
  let r;
  try { r = await api("/api/deploy", deployInput(false)); }
  catch (err) { $("dep-out").textContent = "Échec : " + err.message; throw err; }
  $("dep-out").textContent = `Plugin poussé (révision ${r.revision}). Empreinte du nœud : ${r.pin}\n` +
    "Configuration MeshGPU mise à jour (mode nœud). Au premier démarrage, le nœud télécharge le paquet ; suivez tests/run-node.sh.";
  cfg = null; refreshState();
  toast("Exécuteur déployé");
});
