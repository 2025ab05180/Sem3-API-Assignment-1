const $ = (id) => document.getElementById(id);
let nextRunAt = null;

async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail ? JSON.stringify(body.detail) : r.statusText);
  return body;
}

const fmtTime = (ts) => ts ? new Date(ts).toLocaleTimeString() : "-";
const badge = (type, name) => `<span class="badge b-${type}">${name}</span>`;
const trigger = (tags) => tags.includes("auto-scheduled") ? "schedule (cron)"
  : tags.includes("triggered-via-postman") ? "Postman"
  : tags.includes("triggered-via-app-api") ? "app API / dashboard"
  : tags.includes("triggered-via-api") ? "Python API client"
  : "manual (CLI)";

function toast(msg, isErr) {
  const t = $("toast");
  t.textContent = msg;
  t.className = "toast" + (isErr ? " err" : "");
  setTimeout(() => t.classList.add("hidden"), 6000);
}

async function loadStatus() {
  try {
    const s = await getJSON("/api/pipeline/status");
    const last = s.latest_run;
    $("st-state").innerHTML = last ? last.state.toUpperCase() : "NO RUNS";
    $("st-state").style.color = last && last.state_type === "COMPLETED" ? "var(--ok)" : "var(--navy)";
    $("st-run").textContent = last ? `${last.name} at ${fmtTime(last.start_time)}` : "-";
    $("st-total").textContent = s.total_executions;
    $("st-rate").textContent = `Success rate: ${s.success_rate_pct ?? "-"}%  |  scheduled ahead: ${s.run_counts.scheduled}`;
    $("st-dur").textContent = s.avg_duration_s ? `${s.avg_duration_s}s` : "-";
    nextRunAt = s.next_run ? new Date(s.next_run.expected_start_time) : null;
    $("st-next-hint").textContent = s.next_run ? `${s.next_run.name} at ${fmtTime(s.next_run.expected_start_time)} (${s.schedule})` : s.schedule;
  } catch (e) {
    $("st-state").textContent = "OFFLINE";
    $("st-run").textContent = e.message;
  }
}

function tickCountdown() {
  if (!nextRunAt) return;
  const secs = Math.max(0, Math.round((nextRunAt - new Date()) / 1000));
  $("st-next").textContent = `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, "0")}`;
}

async function loadHistory() {
  try {
    const runs = await getJSON("/api/pipeline/history?limit=8");
    $("history").querySelector("tbody").innerHTML = runs.map((r) => `<tr>
      <td>${r.name}</td><td>${fmtTime(r.start_time)}</td><td>${badge(r.state_type, r.state)}</td>
      <td>${r.duration_s.toFixed(1)}s</td>
      <td>${trigger(r.tags)}</td></tr>`).join("");
    const latest = runs.find((r) => r.state_type === "COMPLETED") || runs[0];
    if (latest) {
      loadTasks(latest);
      loadLogs(latest);
    }
  } catch (e) { /* status card already shows the error */ }
}

async function loadTasks(run) {
  const tasks = await getJSON(`/api/pipeline/runs/${run.id}/tasks`);
  $("task-run-name").textContent = `${run.name} - ${tasks.length} tasks`;
  $("tasks").querySelector("tbody").innerHTML = tasks.map((t, i) => `<tr>
    <td>${i + 1}</td><td>${t.name.replace(/-[0-9a-f]{3}$/, "")}</td>
    <td>${badge(t.state.toUpperCase(), t.state)}</td><td>${t.duration_s.toFixed(2)}s</td></tr>`).join("");
}

async function loadLogs(run) {
  const logs = await getJSON(`/api/pipeline/runs/${run.id}/logs?limit=200`);
  $("logs").textContent = logs
    .filter((l) => !l.message.startsWith("Finished in state") && !l.message.startsWith("Created task run"))
    .map((l) => `${fmtTime(l.timestamp)}  ${l.level.padEnd(7)} ${l.message}`).join("\n");
}

async function loadInfo() {
  try {
    const i = await getJSON("/api/app/info");
    const d = i.deployment;
    const rows = {
      "Application": i.application,
      "Flow": `${i.flow.name}`,
      "Deployment": `${d.name} (v${d.version})`,
      "Status": `${d.status}${d.paused ? " - paused" : ""}`,
      "Schedule": i.schedules.map((s) => `${s.cron} (${s.timezone}) ${s.active ? "active" : "inactive"}`).join(", "),
      "Entrypoint": d.entrypoint,
      "Tags": (d.tags || []).join(", "),
      "Last polled": d.last_polled ? new Date(d.last_polled).toLocaleString() : "-",
      "Prefect API": i.prefect_api,
    };
    $("app-info").innerHTML = Object.entries(rows).map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
    $("api-pill").textContent = i.prefect_api.includes("api.prefect.cloud") ? "Prefect Cloud" : "Prefect server";
  } catch (e) {
    $("app-info").innerHTML = `<dt>Error</dt><dd>${e.message}</dd>`;
  }
}

const CHART_LABELS = {
  "05": "Correlation", "06": "Contract", "07": "Internet", "08": "Tenure group", "09": "Charges",
  "11": "Cramer's V", "12": "Feature importance", "13": "ROC curves", "14": "Confusion matrix",
  "01": "Distributions", "03": "Target",
};

async function loadCharts() {
  const eda = await getJSON("/api/eda");
  const charts = eda.charts.filter((c) => CHART_LABELS[c.name.slice(0, 2)]);
  $("chart-tabs").innerHTML = charts.map((c, i) =>
    `<button data-url="${c.url}" class="${i === 0 ? "active" : ""}">${CHART_LABELS[c.name.slice(0, 2)]}</button>`).join("");
  const show = (btn) => {
    document.querySelectorAll("#chart-tabs button").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    $("chart-img").src = btn.dataset.url + "?t=" + Date.now();
  };
  document.querySelectorAll("#chart-tabs button").forEach((b) => b.onclick = () => show(b));
  const corr = document.querySelector("#chart-tabs button");
  if (corr) show(corr);
}

async function loadModels() {
  const m = await getJSON("/api/model/metrics");
  $("models").querySelector("tbody").innerHTML = Object.entries(m.models).map(([name, r]) => `<tr>
    <td>${name === m.selected_model ? "<b>" + name + " &#10003;</b>" : name}</td>
    <td>${r.accuracy}</td><td>${r.precision}</td><td>${r.recall}</td><td>${r.f1}</td>
    <td>${r.roc_auc}</td><td>${r.cv_roc_auc_mean}</td></tr>`).join("");
  $("model-note").textContent = `Test set: ${m.test_rows} customers (train ${m.train_rows}). Selected by ${m.selection_rule}. Trained ${m.trained_at.replace("T", " ")}.`;
}

const FIELDS = [
  ["tenure", "number", 2], ["MonthlyCharges", "number", 95.7], ["TotalCharges", "number", 189.4],
  ["Contract", ["Month-to-month", "One year", "Two year"]],
  ["InternetService", ["Fiber optic", "DSL", "No"]],
  ["PaymentMethod", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]],
  ["OnlineSecurity", ["No", "Yes", "No internet service"]], ["TechSupport", ["No", "Yes", "No internet service"]],
  ["OnlineBackup", ["No", "Yes", "No internet service"]], ["DeviceProtection", ["No", "Yes", "No internet service"]],
  ["StreamingTV", ["Yes", "No", "No internet service"]], ["StreamingMovies", ["Yes", "No", "No internet service"]],
  ["PaperlessBilling", ["Yes", "No"]], ["PhoneService", ["Yes", "No"]], ["MultipleLines", ["No", "Yes", "No phone service"]],
  ["gender", ["Female", "Male"]], ["SeniorCitizen", ["0", "1"]], ["Partner", ["Yes", "No"]], ["Dependents", ["No", "Yes"]],
];

function buildForm() {
  $("predict-form").innerHTML = FIELDS.map(([name, type, def]) => {
    const input = Array.isArray(type)
      ? `<select name="${name}">${type.map((o) => `<option>${o}</option>`).join("")}</select>`
      : `<input name="${name}" type="number" step="any" value="${def}">`;
    return `<label>${name}${input}</label>`;
  }).join("");
}

async function predict() {
  const fd = new FormData($("predict-form"));
  const body = {};
  for (const [k, v] of fd.entries()) {
    body[k] = ["tenure", "SeniorCitizen"].includes(k) ? parseInt(v, 10)
      : ["MonthlyCharges", "TotalCharges"].includes(k) ? parseFloat(v) : v;
  }
  const out = $("predict-out");
  try {
    const r = await getJSON("/api/predict", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    out.innerHTML = `<div class="label">Estimated churn probability</div>
      <div class="prob risk-${r.risk_level}">${(r.churn_probability * 100).toFixed(1)}%</div>
      <div>Risk level: <b class="risk-${r.risk_level}">${r.risk_level}</b> &middot; ${r.will_churn ? "likely to churn" : "likely to stay"}</div>
      <div class="hint">Model: ${r.model_used}, trained ${r.model_trained_at.replace("T", " ")}</div>`;
  } catch (e) {
    out.innerHTML = `<b class="risk-High">Request rejected:</b> ${e.message}`;
  }
  out.classList.remove("hidden");
}

async function runNow() {
  const btn = $("run-btn");
  btn.disabled = true;
  try {
    const r = await getJSON("/api/pipeline/run", { method: "POST" });
    toast(`Run '${r.flow_run_name}' created (${r.state}) - it will appear in the history shortly.`);
    setTimeout(refresh, 2000);
  } catch (e) {
    toast("Could not start run: " + e.message, true);
  }
  btn.disabled = false;
}

async function loadSummary() {
  try {
    const d = await getJSON("/api/dataset/summary");
    $("st-rows").textContent = d.rows.toLocaleString();
    const miss = Object.entries(d.missing_values_before_imputation).map(([k, v]) => `${v} ${k}`).join(", ");
    $("st-missing").textContent = `${d.columns} columns, ${miss || "no"} blanks imputed`;
  } catch (e) { /* pipeline has not run yet */ }
}

function refresh() {
  loadStatus();
  loadHistory();
  loadSummary();
}

buildForm();
$("predict-btn").onclick = predict;
$("run-btn").onclick = runNow;
loadInfo();
loadCharts().catch(() => {});
loadModels().catch(() => {});
refresh();
setInterval(refresh, 10000);
setInterval(tickCountdown, 1000);
