// dashboard.js - makes the dashboard page update itself.
// Every 2 seconds it asks the Flask server (app.py) for the latest data and
// redraws the numbers, the chart, the alerts and the buildings table.

const REFRESH_MS = 2000;
const COLOURS = { actual: "#2a78d6", predicted: "#eb6834", alert: "#d03b3b", grid: "#e4e3df", ink: "#52514e" };

let selectedBuilding = null;   // building_id shown in the chart
let lastTimeShown = null;      // so we only redraw when new data has arrived
let chart = null;

// ---------- small helpers ----------
const $ = (id) => document.getElementById(id);
const num = (x, digits = 0) => (x === null || x === undefined) ? "-" :
  Number(x).toLocaleString("en-GB", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const money = (x) => (x === null || x === undefined) ? "-" :
  "£" + Number(x).toLocaleString("en-GB", { minimumFractionDigits: 0, maximumFractionDigits: 0 });

function niceTime(ts) {             // "2017-10-23 08:00:00" -> "Mon 23 Oct 2017 08:00"
  const d = new Date(ts.replace(" ", "T"));
  return d.toLocaleDateString("en-GB", { weekday: "short", day: "2-digit", month: "short", year: "numeric" })
    + " " + ts.slice(11, 16);
}
function shortTime(ts) {            // "2017-10-23 08:00:00" -> "Mon 08:00"
  const d = new Date(ts.replace(" ", "T"));
  return d.toLocaleDateString("en-GB", { weekday: "short" }) + " " + ts.slice(11, 16);
}
async function getJSON(url) {
  const response = await fetch(url);
  return response.json();
}

// ---------- the chart (Chart.js) ----------
function makeChart() {
  chart = new Chart($("usage-chart"), {
    type: "line",
    data: { labels: [], datasets: [
      { label: "Actual", data: [], borderColor: COLOURS.actual, backgroundColor: COLOURS.actual,
        borderWidth: 2, tension: 0.2, pointRadius: [], pointBackgroundColor: [] },
      { label: "Predicted", data: [], borderColor: COLOURS.predicted, backgroundColor: COLOURS.predicted,
        borderWidth: 2, borderDash: [6, 4], tension: 0.2, pointRadius: 0 },
    ]},
    options: {
      responsive: true, maintainAspectRatio: false, animation: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { position: "top", align: "start", labels: { boxWidth: 14, color: COLOURS.ink } },
        tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${num(c.parsed.y, 1)} kWh` } },
      },
      scales: {
        x: { ticks: { maxTicksLimit: 9, color: COLOURS.ink }, grid: { display: false } },
        y: { beginAtZero: true, title: { display: true, text: "kWh per hour", color: COLOURS.ink },
             ticks: { color: COLOURS.ink }, grid: { color: COLOURS.grid } },
      },
    },
  });
}

async function updateChart() {
  if (!selectedBuilding) return;
  const rows = await getJSON(`/api/readings/${encodeURIComponent(selectedBuilding)}?hours=48`);
  chart.data.labels = rows.map((r) => shortTime(r.timestamp));
  chart.data.datasets[0].data = rows.map((r) => r.actual_kwh);
  chart.data.datasets[0].pointRadius = rows.map((r) => (r.is_high ? 4 : 0));
  chart.data.datasets[0].pointBackgroundColor = rows.map((r) => (r.is_high ? COLOURS.alert : COLOURS.actual));
  chart.data.datasets[1].data = rows.map((r) => r.predicted_kwh);
  chart.update();
}

// ---------- headline numbers and buildings table ----------
function updateOverview(data) {
  const t = data.totals;
  $("clock").textContent = niceTime(data.current_time);
  const modes = { "live": "Live replay", "fast": "Full-year replay", "live input": "Live meter input" };
  const live = data.mode === "live" || data.mode === "live input";
  $("mode").textContent = modes[data.mode] || data.mode;
  $("mode").className = "pill" + (live ? " live" : "");

  $("kpi-now").textContent = num(t.now_kwh) + " kWh";
  $("kpi-now-note").textContent = "expected " + num(t.now_predicted_kwh) + " kWh this hour";
  $("kpi-today").textContent = num(t.today_kwh) + " kWh";
  $("kpi-cost").textContent = money(t.today_cost_gbp);
  $("kpi-co2").textContent = num(t.today_co2_kg) + " kg";
  $("kpi-alerts").textContent = num(t.ongoing_alerts);
  $("kpi-alerts-note").textContent = num(t.alerts) + " alerts so far in this replay";
  document.querySelector(".kpi-alert").classList.toggle("has-alerts", t.ongoing_alerts > 0);

  // Building picker (filled once)
  const select = $("building-select");
  if (select.options.length === 0) {
    data.buildings.forEach((b) => select.add(new Option(b.short_name, b.building_id)));
    selectedBuilding = selectedBuilding || data.buildings[0].building_id;
    select.value = selectedBuilding;
  }

  // Buildings table
  $("building-rows").innerHTML = data.buildings.map((b) => {
    const alert = b.ongoing_alerts > 0;
    return `<tr data-id="${b.building_id}" class="${b.building_id === selectedBuilding ? "selected" : ""}">
      <td>${b.short_name}</td>
      <td class="num">${num(b.now_kwh)}</td>
      <td class="num">${num(b.now_predicted_kwh)}</td>
      <td class="num">${num(b.today_kwh)}</td>
      <td class="num">${num(b.today_kwh_per_m2, 3)}</td>
      <td class="num">${money(b.today_cost_gbp)}</td>
      <td class="num">${num(b.today_co2_kg)}</td>
      <td class="${alert ? "status-alert" : "status-ok"}">${alert ? "&#9888; Alert" : "&#10003; Normal"}</td>
    </tr>`;
  }).join("");

  $("year-totals").textContent = t.alerts
    ? `Extra electricity during all alerts in this replay: ${num(t.excess_kwh)} kWh, about ${money(t.excess_cost_gbp)} and ${num(t.excess_co2_kg)} kg CO2e.`
    : "";
}

// ---------- alerts and recommendations ----------
async function updateAlerts() {
  const onlySelected = $("only-selected").checked;
  const url = "/api/alerts?limit=15" + (onlySelected && selectedBuilding ? `&building=${encodeURIComponent(selectedBuilding)}` : "");
  const alerts = await getJSON(url);
  if (alerts.length === 0) {
    $("alert-list").innerHTML = '<li class="empty">No alerts yet.</li>';
    return;
  }
  $("alert-list").innerHTML = alerts.map((a) => `
    <li class="alert ${a.status}">
      <div class="alert-top">
        <span class="alert-title">&#9888; ${a.short_name}</span>
        <span class="badge ${a.status}">${a.status === "ongoing" ? "Ongoing" : "Ended"}</span>
      </div>
      <p class="alert-reason">${a.reason}</p>
      <p class="alert-action"><strong>Recommended action:</strong> ${a.recommendation}</p>
      <span class="alert-cost">Extra use: ${num(a.excess_kwh)} kWh, about ${money(a.excess_cost_gbp)} and ${num(a.excess_co2_kg)} kg CO2e</span>
    </li>`).join("");
}

// ---------- weekly insights ----------
async function updateInsights() {
  const d = await getJSON("/api/insights");
  $("insight-list").innerHTML = d.messages.length
    ? d.messages.map((m) => `<li>${m}</li>`).join("")
    : '<li class="empty">Week-on-week comparisons appear after two weeks of data.</li>';
  $("insight-rows").innerHTML = d.buildings.map((b) => {
    const ch = b.change_pct === null ? "-" : `${b.change_pct > 0 ? "+" : ""}${num(b.change_pct, 1)}%`;
    const cls = b.change_pct === null ? "" : (b.change_pct > 5 ? "up" : (b.change_pct < -5 ? "down" : ""));
    return `<tr><td>${b.building}</td><td class="num">${num(b.this_week_kwh)}</td>
      <td class="num ${cls}">${ch}</td><td class="num">${b.out_of_hours_pct === null ? "-" : num(b.out_of_hours_pct, 0) + "%"}</td>
      <td class="num">${b.alerts}</td></tr>`;
  }).join("");
}

// ---------- model accuracy (loaded once) ----------
async function loadModel() {
  const m = await getJSON("/api/model");
  $("model-note").textContent = `Random forest, ${m.features.length} features, trained on ${m.trained_on}. ` +
    `Error on unseen 2017 data (CV(RMSE)): average ${m.average_cvrmse_pct}%, all within the ASHRAE limit of ${m.ashrae_limit_pct}%.`;
  const max = Math.max(...m.buildings.map((b) => b.cvrmse_pct));
  $("model-bars").innerHTML = m.buildings.map((b) => `
    <div class="bar-row"><span>${b.building}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${(100 * b.cvrmse_pct / max).toFixed(1)}%"></div></div>
      <span class="num">${num(b.cvrmse_pct, 1)}%</span></div>`).join("");
}

// ---------- refresh loop ----------
async function refresh() {
  try {
    const data = await getJSON("/api/overview");
    if (!data.current_time) return;                       // stream not started yet
    if (data.current_time === lastTimeShown) return;      // nothing new since last time
    lastTimeShown = data.current_time;
    updateOverview(data);
    await Promise.all([updateChart(), updateAlerts(), updateInsights()]);
  } catch (error) {
    console.log("Waiting for the server...", error);
  }
}

function forceRefresh() { lastTimeShown = null; refresh(); }

// When the user picks another building (drop-down or table row)
$("building-select").addEventListener("change", (e) => { selectedBuilding = e.target.value; forceRefresh(); });
$("building-rows").addEventListener("click", (e) => {
  const row = e.target.closest("tr");
  if (!row) return;
  selectedBuilding = row.dataset.id;
  $("building-select").value = selectedBuilding;
  forceRefresh();
});
$("only-selected").addEventListener("change", forceRefresh);

makeChart();
loadModel().catch((e) => console.log("Model info not available yet", e));
refresh();
setInterval(refresh, REFRESH_MS);
