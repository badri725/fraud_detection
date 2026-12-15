"use strict";
(() => {
  const form = document.getElementById("csv-form");
  const file = document.getElementById("csv-file");
  const button = document.getElementById("csv-submit");
  const status = document.getElementById("csv-status");
  const results = document.getElementById("csv-results");
  const performance = document.getElementById("csv-performance");
  const download = document.getElementById("csv-download");
  const maxBytes = 160 * 1024 * 1024;
  let objectUrl;
  function reset() {
    results.hidden = true;
    performance.hidden = true;
    download.removeAttribute("href");
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = undefined;
    status.textContent = "";
  }
  file.addEventListener("change", reset);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    reset();
    const selected = file.files[0];
    if (!selected) return;
    if (!selected.name.toLowerCase().endsWith(".csv")) {
      status.textContent = "Choose a .csv file.";
      return;
    }
    if (selected.size > maxBytes) {
      status.textContent = "Choose a file no bigger than 160 MiB, or split it first.";
      return;
    }
    const data = new FormData();
    data.append("file", selected);
    button.disabled = true;
    file.disabled = true;
    status.textContent = "Scoring your CSV. Large files can take a minute.";
    try {
      const response = await fetch("/api/predict-csv", {method: "POST", body: data});
      if (!response.ok) {
        const failure = await response.json().catch(() => ({}));
        throw new Error(failure.error || "The file could not be scored.");
      }
      const stats = JSON.parse(response.headers.get("X-Fraud-Summary"));
      const num = (key) => stats[key].toLocaleString();
      objectUrl = URL.createObjectURL(await response.blob());
      download.href = objectUrl;
      document.getElementById("csv-counts").textContent =
        num("scored") + " scored · " + num("flagged") + " flagged · " +
        num("not_flagged") + " not flagged · " + num("invalid") + " invalid";
      if (stats.labeled) {
        performance.hidden = false;
        performance.textContent = "Across " + num("labeled") + " labeled rows: " +
          num("true_positive") + " frauds caught · " + num("false_negative") +
          " missed · " + num("false_positive") + " false alarms. Results here describe the uploaded rows only.";
      }
      results.hidden = false;
      status.textContent = "Report ready.";
    } catch (err) {
      status.textContent = err.message;
    } finally {
      button.disabled = false;
      file.disabled = false;
    }
  });
  window.addEventListener("pagehide", () => { if (objectUrl) reset(); });
})();
