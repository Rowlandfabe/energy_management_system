// alerts.js - the alert history page: filter by building and period, download as CSV.
const $ = (id) => document.getElementById(id);
const num = (x, d = 0) => Number(x).toLocaleString("en-GB", { minimumFractionDigits: d, maximumFractionDigits: d });

async function load() {
  const building = $("building").value, period = $("period").value;
  const alerts = await (await fetch("/api/alerts?limit=100000" + (building ? `&building=${encodeURIComponent(building)}` : ""))).json();
  const shown = alerts.filter((a) => !period || a.period === period);
  $("download").href = "/api/alerts.csv" + (building ? `?building=${encodeURIComponent(building)}` : "");
  $("count").textContent = `${shown.length} alerts, extra cost about £${num(shown.reduce((s, a) => s + a.excess_cost_gbp, 0))}`;
  $("rows").innerHTML = shown.map((a) => `<tr>
    <td>${a.short_name}</td><td>${a.start_time.slice(0, 16)}</td><td class="num">${a.hours}</td><td>${a.period}</td>
    <td class="num">${num(a.excess_kwh)}</td><td class="num">£${num(a.excess_cost_gbp)}</td>
    <td class="reason">${a.reason}<br><strong>Action:</strong> ${a.recommendation}</td></tr>`).join("");
}

async function init() {
  const o = await (await fetch("/api/overview")).json();
  o.buildings.forEach((b) => $("building").add(new Option(b.short_name, b.building_id)));
  $("building").addEventListener("change", load);
  $("period").addEventListener("change", load);
  load();
}
init();
