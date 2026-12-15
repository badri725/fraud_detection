"use strict";
const byId = (id) => document.getElementById(id);
const payload = byId("payload");
const submit = byId("submit");
const low = byId("load-low");
const high = byId("load-high");
const decision = byId("decision");
const numbers = byId("numbers");
const error = byId("error");

function setError(message = "") {
  error.textContent = message;
  error.hidden = !message;
}
function clearResult() {
  decision.textContent = "No prediction yet";
  decision.className = "decision";
  numbers.hidden = true;
}
function setBusy(busy) {
  submit.disabled = busy;
  low.disabled = busy;
  high.disabled = busy;
  payload.readOnly = busy;
}
async function fetchJson(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The request failed.");
  return data;
}
async function loadExample(name) {
  setError();
  setBusy(true);
  try {
    const data = await fetchJson("/api/examples/" + name);
    payload.value = JSON.stringify(data, null, 2);
    clearResult();
    payload.focus();
  } catch (err) {
    setError("Could not load the example. " + err.message);
  } finally {
    setBusy(false);
  }
}
low.addEventListener("click", () => loadExample("low-score"));
high.addEventListener("click", () => loadExample("high-score"));
payload.addEventListener("input", () => { clearResult(); setError(); });
byId("predict-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  setError();
  clearResult();
  let data;
  try {
    data = JSON.parse(payload.value);
  } catch {
    setError("That is not valid JSON. Load a sample for the expected format.");
    return;
  }
  setBusy(true);
  try {
    const result = await fetchJson("/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(data),
    });
    const flagged = result.decision === "flag_for_review";
    decision.textContent = flagged ? "Flag for review" : "Not flagged";
    decision.className = flagged ? "decision flag" : "decision ok";
    byId("score").textContent = result.score.toFixed(6);
    byId("cutoff").textContent = result.threshold.toFixed(6);
    numbers.hidden = false;
  } catch (err) {
    setError(err.message);
  } finally {
    setBusy(false);
  }
});
