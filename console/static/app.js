"use strict";

const element = (id) => document.getElementById(id);
const canvas = element("frame-canvas");
const context = canvas.getContext("2d");
const pixels = context.createImageData(canvas.width, canvas.height);
const modeButtons = [...document.querySelectorAll("[data-mode]")];
const actionLabels = new Map();

let session = null;
let recording = null;
let replayLoading = false;
let recordingUnavailable = false;
let mode = "manual";
let replaySource = "recording";
let replayIndex = 0;
let replayTimer;
let pending = false;
let running = false;
let scriptTimer;
let failure = null;
let activity = "Connecting to the session…";
let lastDrawnFrame = null;
let lastDrawnPalette = null;

function decodeBytes(encoded, length) {
  const bytes = atob(encoded);
  if (bytes.length !== length) throw new Error("The server returned invalid frame data.");
  return Uint8Array.from(bytes, (character) => character.charCodeAt(0));
}

function decodeFrame(frame) {
  if (!frame || !Number.isInteger(frame.tic) || typeof frame.state_id !== "string") {
    throw new Error("The server returned an invalid frame.");
  }
  return { ...frame, indices: decodeBytes(frame.indexed_b64, canvas.width * canvas.height) };
}

async function loadSnapshot(path, body) {
  const options = body === undefined ? { cache: "no-store" } : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const error = new Error(data?.error || `The server returned HTTP ${response.status}.`);
    error.status = response.status;
    throw error;
  }
  if (!data || !Array.isArray(data.allowed) || !Array.isArray(data.history) || !data.history.length) {
    throw new Error("The server returned an invalid session snapshot.");
  }
  const history = data.history.map(decodeFrame);
  const frame = history.find((row) => row.state_id === data.frame?.state_id);
  if (!frame || frame.tic !== data.frame.tic || frame.indexed_b64 !== data.frame.indexed_b64) {
    throw new Error("The current frame is missing from the snapshot history.");
  }
  return { ...data, frame, history, palette: decodeBytes(data.palette_b64, 256 * 3) };
}

function isRecordedSource(source) {
  return !source || /^recorded(?:[-_ ](?:demo|evidence))?$/i.test(source);
}

function actionName(action) {
  if (!action) return "Starting frame";
  if (typeof action === "object") return action.label || actionName(action.id || action.action);
  return actionLabels.get(action) || String(action).replaceAll(/[-_]+/g, " ");
}

function verificationLabel(frame) {
  if (!frame) return "Waiting for the session";
  const verification = frame.verification;
  if (!verification) return "Verification unavailable";
  if (typeof verification === "string") return verification;
  return verification.kind || verification.label || verification.status || "Verification details";
}

function setSession(snapshot) {
  session = snapshot;
  for (const action of session.allowed) actionLabels.set(action.id, action.label);
  renderActions();
  renderHistory();
}

function replaySnapshot() {
  return replaySource === "recording" && recording ? recording : session;
}

function renderFrame() {
  const snapshot = mode === "replay" ? replaySnapshot() : session;
  const frame = mode === "replay" ? snapshot?.history[replayIndex] : session?.frame;
  const placeholder = element("frame-placeholder");
  placeholder.hidden = Boolean(frame);
  if (!frame) placeholder.textContent = failure ? "Frame unavailable" : "Loading frame…";

  if (frame && (frame !== lastDrawnFrame || snapshot.palette !== lastDrawnPalette)) {
    for (let index = 0; index < frame.indices.length; index += 1) {
      const color = frame.indices[index] * 3;
      const offset = index * 4;
      pixels.data[offset] = snapshot.palette[color];
      pixels.data[offset + 1] = snapshot.palette[color + 1];
      pixels.data[offset + 2] = snapshot.palette[color + 2];
      pixels.data[offset + 3] = 255;
    }
    context.putImageData(pixels, 0, 0);
    lastDrawnFrame = frame;
    lastDrawnPalette = snapshot.palette;
  }

  canvas.setAttribute("aria-label", frame ? `DOOM framebuffer at tic ${frame.tic}` : "DOOM framebuffer awaiting data");
  element("frame-tic").textContent = frame?.tic ?? "—";
  element("head-tic").textContent = session?.frame.tic ?? "—";
  element("state-id").textContent = frame?.state_id || "—";
  element("state-id").title = frame?.state_id || "";
  element("verification-label").textContent = verificationLabel(frame);
  const verification = frame?.verification;
  const detail = typeof verification === "object" ? verification?.summary || verification?.detail || verification?.reference : "";
  element("verification-detail").textContent = detail || "";
  element("verification-fields").replaceChildren();
  const metadata = verification && typeof verification === "object" ? Object.entries({ ...verification, ...verification.metrics }) : [];
  for (const [key, value] of metadata) {
    if (["kind", "label", "status", "summary", "detail", "reference"].includes(key)) continue;
    if (!["string", "number", "boolean"].includes(typeof value) || value === "") continue;
    const row = document.createElement("div");
    const label = document.createElement("dt");
    const text = document.createElement("dd");
    label.textContent = key.replaceAll(/[-_]+/g, " ");
    text.textContent = typeof value === "boolean" ? (value ? "Yes" : "No") : value;
    row.append(label, text);
    element("verification-fields").append(row);
  }
  for (const button of element("history-list").querySelectorAll("button")) {
    button.setAttribute("aria-current", String(button.dataset.stateId === frame?.state_id));
  }
}

function renderActions() {
  const buttons = element("action-buttons");
  const existing = [...buttons.children];
  if (existing.length === session.allowed.length && session.allowed.every((action, index) =>
    existing[index].dataset.action === action.id && existing[index].textContent === action.label)) return;
  buttons.replaceChildren();
  for (const action of session.allowed) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = action.label;
    button.dataset.action = action.id;
    button.addEventListener("click", () => submitTurn(action.id));
    buttons.append(button);
  }
}

function renderHistory() {
  const list = element("history-list");
  const selected = list.contains(document.activeElement) ? document.activeElement.dataset.stateId : null;
  list.replaceChildren();
  const { history } = session;
  element("history-empty").hidden = true;
  element("history-count").textContent = `${history.length} ${history.length === 1 ? "frame" : "frames"}`;
  history.forEach((frame, index) => {
    const row = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "history-row";
    button.dataset.stateId = frame.state_id;
    button.title = frame.state_id;
    for (const [className, value] of [
      ["code muted", `TIC ${frame.tic}`],
      ["history-action", actionName(frame.action)],
      ["history-status", verificationLabel(frame)],
    ]) {
      const span = document.createElement("span");
      span.className = className;
      span.textContent = value;
      button.append(span);
    }
    button.addEventListener("click", () => {
      stopScript();
      mode = "replay";
      replaySource = "accepted";
      replayIndex = index;
      activity = `Viewing accepted tic ${frame.tic}.`;
      render();
    });
    row.append(button);
    list.append(row);
    if (frame.state_id === selected) button.focus({ preventScroll: true });
  });
}

function renderControls() {
  for (const button of modeButtons) {
    const active = button.dataset.mode === mode;
    button.setAttribute("aria-pressed", String(active));
    element(`${button.dataset.mode}-controls`).hidden = !active;
    button.disabled = pending;
  }
  const canSubmit = Boolean(session?.allowed.length) && !session.pending && !pending && !running;
  for (const button of element("action-buttons").children) button.disabled = !canSubmit;
  const manualEmpty = element("manual-empty");
  manualEmpty.hidden = Boolean(session?.allowed.length);
  manualEmpty.textContent = session?.pending ? "Waiting for the accepted successor." : session ? terminalStatus() : "Waiting for the session.";
  element("script-step").disabled = !canSubmit;
  element("script-run").disabled = !canSubmit;
  element("script-pause").disabled = !running;
  element("reset").disabled = !session || session.pending || pending;
  element("refresh-session").hidden = !session?.pending;
  element("refresh-session").disabled = pending;

  const usingRecording = replaySource === "recording" && Boolean(recording);
  const replayHistory = replaySnapshot()?.history || [];
  element("replay-title").textContent = usingRecording ? "Replay recording" : "Replay accepted frames";
  element("replay-description").textContent = replayLoading ? "Loading the full recording…" : usingRecording
    ? "Browse the full recorded sequence independently of the session."
    : "Browse the frames accepted in this session.";
  element("replay-recording").hidden = replaySource !== "accepted" || recordingUnavailable;
  element("replay-recording").disabled = replayLoading;
  element("replay-route").disabled = replayLoading;
  const range = element("replay-position");
  range.max = Math.max(0, replayHistory.length - 1);
  range.value = replayIndex;
  range.disabled = replayHistory.length < 2;
  range.setAttribute("aria-valuetext", replayHistory[replayIndex] ? `Tic ${replayHistory[replayIndex].tic}` : "No frames");
  element("replay-count").textContent = replayHistory.length ? `${replayIndex + 1} / ${replayHistory.length}` : "—";
  element("replay-back").disabled = replayIndex < 1;
  element("replay-next").disabled = replayIndex >= replayHistory.length - 1;
  element("replay-play").disabled = replayLoading || replayHistory.length < 2;
  element("replay-play").textContent = replayTimer ? "Pause playback" : "Play";
  element("retry").disabled = pending;
}

function render() {
  const source = mode === "replay" ? replaySnapshot()?.source : session?.source;
  const recordedSession = isRecordedSource(session?.source);
  element("source-badge").textContent = isRecordedSource(source) ? "Recorded demo" : source;
  element("source-detail").textContent = source ? `Runner source · ${source}` : "Recorded gameplay evidence";
  element("intro-detail").textContent = recordedSession
    ? "Drive a recorded gameplay sequence one tic at a time, run automatic turns, or review accepted frames."
    : "Advance gameplay one tic at a time, run automatic turns, or review accepted frames.";
  element("policy-description").textContent = session?.policy
    ? `${session.policy} reads the latest accepted image and chooses an admitted action.`
    : "The policy chooses one admitted action per turn.";
  element("activity").textContent = session?.pending && !pending ? `Turn in progress. ${activity}` : activity;
  element("error-box").hidden = !failure;
  element("error-message").textContent = failure?.message || "";
  element("retry").textContent = failure?.label || "Retry";
  renderControls();
  renderFrame();
}

function showDecision(action, detail) {
  element("decision-action").textContent = action;
  element("decision-detail").textContent = detail;
}

function stopScript() {
  running = false;
  clearTimeout(scriptTimer);
}

function terminalStatus() {
  return isRecordedSource(session?.source) ? "The recorded sequence is complete." : "No actions are available from this state.";
}

async function perform(request, progress, apply, retryLabel) {
  if (pending) return;
  const initiator = document.activeElement;
  pending = true;
  failure = null;
  activity = progress;
  render();
  try {
    apply(await loadSnapshot(request.path, request.body));
  } catch (error) {
    stopScript();
    activity = session ? `Showing the last received frame at tic ${session.frame.tic}.` : "Session unavailable.";
    failure = {
      message: error.message,
      label: error.status === 409 ? "Refresh session" : retryLabel,
      retry: error.status === 409 ? connect : () => perform(request, progress, apply, retryLabel),
    };
  } finally {
    pending = false;
    render();
    restoreFocus(initiator);
  }
}

function restoreFocus(initiator) {
  const active = document.activeElement;
  if (!initiator || initiator === document.body || (active !== document.body && active !== initiator)) return;
  if (initiator.isConnected && !initiator.disabled && !initiator.closest("[hidden]")) {
    initiator.focus({ preventScroll: true });
    return;
  }
  const nextAction = [...element("action-buttons").children].find((button) => !button.disabled);
  const target = failure ? element("retry") : initiator.dataset.action ? nextAction : null;
  (target || element("activity")).focus({ preventScroll: true });
}

function connect() {
  const viewedFrame = mode === "replay" ? replaySnapshot()?.history[replayIndex] : null;
  return perform({ path: "/api/session" }, "Connecting to the session…", (snapshot) => {
    setSession(snapshot);
    const viewedIndex = viewedFrame ? replaySnapshot().history.findIndex((frame) => frame.state_id === viewedFrame.state_id) : -1;
    if (viewedIndex === -1) resetReplayPosition();
    else replayIndex = viewedIndex;
    showDecision(actionName(session.frame.action), `Accepted state at tic ${session.frame.tic}.`);
    activity = session.pending ? `Accepted head is tic ${session.frame.tic}.` : `Session ready at tic ${session.frame.tic}.`;
  }, "Retry connection");
}

function submitTurn(action = null) {
  if (pending || session?.pending || !session?.allowed.length) return;
  const parent = session.frame;
  const scripted = action === null;
  const body = scripted ? { parent_id: parent.state_id, scripted: true } : { parent_id: parent.state_id, action };
  const policy = session.policy || "Autoplay";
  const choice = scripted ? policy : actionName(action);
  const progress = scripted ? "Waiting for the autoplay turn…" : `Submitting ${choice}…`;
  showDecision(choice, `Submitted from tic ${parent.tic}.`);
  return perform({ path: "/api/turn", body }, progress, (snapshot) => {
    if (snapshot.frame.state_id === parent.state_id) throw new Error("The turn did not advance the accepted state.");
    setSession(snapshot);
    showDecision(actionName(session.frame.action || action), `${scripted ? policy : "Manual"} · tic ${parent.tic} → ${session.frame.tic}`);
    activity = `Accepted tic ${session.frame.tic}.`;
    if (!session.allowed.length) activity += ` ${terminalStatus()}`;
    if (running && session.allowed.length) {
      scriptTimer = setTimeout(() => submitTurn(), 650);
    } else {
      stopScript();
    }
  }, "Retry same turn");
}

function resetSession() {
  if (!session || session.pending || pending) return;
  stopScript();
  stopReplay();
  return perform({ path: "/api/reset", body: {} }, "Restarting the session…", (snapshot) => {
    setSession(snapshot);
    resetReplayPosition();
    showDecision("Starting frame", `Accepted state at tic ${session.frame.tic}.`);
    activity = `Restarted at tic ${session.frame.tic}.`;
  }, "Retry restart");
}

function resetReplayPosition() {
  const frames = replaySnapshot()?.history || [];
  const index = frames.findIndex((frame) => frame.state_id === session?.frame.state_id || frame.tic === session?.frame.tic);
  replayIndex = Math.max(0, index);
}

async function openRecording() {
  stopReplay();
  replaySource = "recording";
  resetReplayPosition();
  if (recording || replayLoading || recordingUnavailable) {
    if (recording) selectReplayFrame(replayIndex);
    render();
    return;
  }
  replayLoading = true;
  render();
  try {
    const selected = element("replay-route").value;
    recording = await loadSnapshot(selected ? `/api/replay?recording=${encodeURIComponent(selected)}` : "/api/replay");
    if (mode === "replay" && replaySource === "recording") {
      resetReplayPosition();
      activity = "The full recording is available to browse.";
    }
  } catch (error) {
    recordingUnavailable = [404, 405].includes(error.status);
    if (!recordingUnavailable && mode === "replay" && replaySource === "recording") {
      activity = "The full recording is unavailable. Accepted frames are available below.";
      if (!failure) failure = { message: error.message, label: "Retry recording", retry: openRecording };
    }
  } finally {
    replayLoading = false;
    render();
  }
}

function selectReplayFrame(index) {
  const frames = replaySnapshot()?.history || [];
  if (!frames[index]) return;
  replayIndex = index;
  activity = `Viewing tic ${frames[index].tic}. Accepted head is tic ${session?.frame.tic ?? "—"}.`;
  render();
}

function stopReplay() {
  clearInterval(replayTimer);
  replayTimer = undefined;
}

for (const button of modeButtons) {
  button.addEventListener("click", () => {
    if (pending || mode === button.dataset.mode) return;
    stopScript();
    stopReplay();
    mode = button.dataset.mode;
    if (failure?.retry === openRecording) failure = null;
    activity = session ? `Accepted head is tic ${session.frame.tic}.` : "Session unavailable.";
    if (mode === "replay") {
      openRecording();
    } else {
      render();
    }
  });
}

element("script-step").addEventListener("click", () => submitTurn());
element("script-run").addEventListener("click", () => {
  if (pending || running || !session?.allowed.length) return;
  running = true;
  submitTurn();
});
element("script-pause").addEventListener("click", () => {
  stopScript();
  activity = pending ? "Pausing after the current turn…" : `Paused at tic ${session.frame.tic}.`;
  render();
});
element("reset").addEventListener("click", resetSession);
element("refresh-session").addEventListener("click", connect);
element("retry").addEventListener("click", () => {
  const retry = failure?.retry;
  if (!retry || pending) return;
  failure = null;
  retry();
});
element("replay-back").addEventListener("click", () => selectReplayFrame(replayIndex - 1));
element("replay-next").addEventListener("click", () => selectReplayFrame(replayIndex + 1));
element("replay-position").addEventListener("input", (event) => selectReplayFrame(Number(event.currentTarget.value)));
element("replay-recording").addEventListener("click", openRecording);
element("replay-route").addEventListener("change", () => {
  recording = null;
  recordingUnavailable = false;
  if (failure?.retry === openRecording) failure = null;
  openRecording();
});
element("replay-play").addEventListener("click", () => {
  if (replayTimer) {
    stopReplay();
    render();
    return;
  }
  const last = replaySnapshot().history.length - 1;
  if (replayIndex >= last) selectReplayFrame(0);
  replayTimer = setInterval(() => {
    if (replayIndex + 1 >= last) stopReplay();
    selectReplayFrame(replayIndex + 1);
  }, 100);
  render();
});

connect();
