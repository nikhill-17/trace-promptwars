(() => {
  let runId = null;
  let busy = false;
  let ended = false;
  let lastArrayKey = "";
  let healthTimer = null;

  const $ = (selector) => document.querySelector(selector);

  async function postJson(url, payload) {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Request failed");
    }
    return data;
  }

  function setBusy(isBusy) {
    busy = isBusy;
    $("#send").disabled = isBusy || ended;
    $("#solution").disabled = isBusy || ended;
    $("#reset").disabled = isBusy;
    $("#generate").disabled = isBusy;
    $("#default-problem").disabled = isBusy;
    $("#attempt").disabled = isBusy || ended;
    $("#loading").hidden = !isBusy;
  }

  function formatRoleLabel(msg) {
    if (msg.role === "user") return "You";
    if (msg.hint) return `Trace · Hint ${msg.hint}`;
    if (msg.clarification) return "Trace · Clarifying Question";
    if (msg.kind === "solution") return "Trace · Worked Solution";
    if (msg.kind === "redirect") return "Trace · Redirect";
    if (msg.kind === "correct") return "Trace · Correct";
    return "Trace";
  }

  function renderArrayIfChanged(problem) {
    $("#target").textContent = String(problem.target);
    const key = problem.array.join(",");
    if (key === lastArrayKey) return;
    lastArrayKey = key;

    const fragment = document.createDocumentFragment();
    problem.array.forEach((value, idx) => {
      const cell = document.createElement("div");
      cell.className = "cell";
      const strong = document.createElement("strong");
      strong.className = "cell-value";
      strong.textContent = String(value);
      const indexLabel = document.createElement("span");
      indexLabel.className = "cell-index";
      indexLabel.textContent = String(idx);
      cell.append(strong, indexLabel);
      fragment.append(cell);
    });
    $("#array").replaceChildren(fragment);
  }

  function renderState(state) {
    renderArrayIfChanged(state.problem);

    ended = Boolean(state.done);
    const maxTurns = state.limits ? state.limits.max_turns : 3;
    const maxHints = state.limits ? state.limits.max_hints : 2;
    const maxClarify = state.limits ? state.limits.max_clarifications : 1;

    $("#turns").textContent = `${state.turns} / ${maxTurns} turns`;
    $("#hints").textContent = `${state.hints} / ${maxHints} hints`;
    $("#clarifications").textContent = `${state.clarified ? 1 : 0} / ${maxClarify} clarification`;

    const list = state.messages.length
      ? state.messages
      : [
          {
            role: "assistant",
            kind: "intro",
            text: `Explain how Binary Search locates ${state.problem.target} in the sorted array, or ask for help if you are unsure where to start.`,
          },
        ];

    const msgFragment = document.createDocumentFragment();
    list.forEach((msg) => {
      const item = document.createElement("article");
      const extraClass =
        msg.role === "user"
          ? "user"
          : msg.kind === "redirect"
            ? "redirect"
            : msg.kind === "solution"
              ? "solution"
              : "";
      item.className = `message ${extraClass}`.trim();

      const header = document.createElement("div");
      header.className = "message-header";
      const roleTag = document.createElement("span");
      roleTag.className = "role-tag";
      roleTag.textContent = formatRoleLabel(msg);
      header.append(roleTag);

      if (msg.role === "assistant" && typeof msg.score === "number") {
        const scoreBadge = document.createElement("span");
        const tier = msg.score >= 8 ? "high" : msg.score >= 4 ? "mid" : "low";
        scoreBadge.className = `score-badge ${tier}`;
        scoreBadge.textContent = `Direction: ${msg.score} / 10`;
        header.append(scoreBadge);
      }

      const body = document.createElement("div");
      body.textContent = msg.text;
      item.append(header, body);
      msgFragment.append(item);
    });
    $("#messages").replaceChildren(msgFragment);

    $("#tutor-form").hidden = ended;
    const summaryEl = $("#summary");
    summaryEl.hidden = !ended;

    if (ended && state.summary) {
      const heading = document.createElement("h2");
      heading.id = "summary-heading";
      heading.textContent = "Understanding Summary";

      const labelBadge = document.createElement("div");
      labelBadge.className = "summary-label";
      labelBadge.textContent = state.summary.label;

      const reason = document.createElement("p");
      reason.textContent = state.summary.reason;

      const nextStep = document.createElement("p");
      const nextStrong = document.createElement("strong");
      nextStrong.textContent = "Recommended next step: ";
      nextStep.append(nextStrong, document.createTextNode(state.summary.next_step));

      const actionRow = document.createElement("div");
      actionRow.className = "actions";
      const newRunBtn = document.createElement("button");
      newRunBtn.type = "button";
      newRunBtn.textContent = "Start New Run";
      newRunBtn.addEventListener("click", () => startNewRun(true, "same"));
      actionRow.append(newRunBtn);

      summaryEl.replaceChildren(heading, labelBadge, reason, nextStep, actionRow);
    } else {
      summaryEl.replaceChildren();
    }
  }

  async function startNewRun(focusInput = false, mode = "same") {
    if (busy) return;
    setBusy(true);
    $("#error").textContent = "";
    try {
      const payload = runId ? { mode, previous: runId } : { mode };
      const state = await postJson("/api/run", payload);
      runId = state.id;
      renderState(state);
      $("#attempt").value = "";
      if (focusInput) $("#attempt").focus();
    } catch (err) {
      $("#error").textContent = err.message;
    } finally {
      setBusy(false);
    }
  }

  async function submitTurn(showSolution = false) {
    if (busy || ended || !runId) return;
    setBusy(true);
    $("#error").textContent = "";
    const attemptInput = $("#attempt");
    try {
      const state = await postJson("/api/turn", {
        id: runId,
        message: showSolution ? "Show me the answer" : attemptInput.value,
        show: showSolution,
      });
      runId = state.id;
      renderState(state);
      if (!showSolution) {
        attemptInput.value = "";
      }
      if (state.done) {
        const summaryBtn = $("#summary button");
        if (summaryBtn) summaryBtn.focus();
      } else {
        attemptInput.focus();
      }
    } catch (err) {
      $("#error").textContent = err.message;
      attemptInput.focus();
    } finally {
      setBusy(false);
    }
  }

  function scheduleHealthRetry() {
    if (healthTimer) clearTimeout(healthTimer);
    healthTimer = setTimeout(() => {
      if (!document.hidden) refreshHealth();
    }, 30000);
  }

  async function refreshHealth() {
    const pill = $("#connection");
    try {
      const response = await fetch("/api/health");
      const data = await response.json();
      pill.textContent = data.message;
      pill.className = `pill ${data.ready ? "pill-ready" : "pill-offline"}`;
      if (!data.ready) scheduleHealthRetry();
    } catch {
      pill.textContent = "Server unavailable";
      pill.className = "pill pill-offline";
      scheduleHealthRetry();
    }
  }

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && $("#connection").classList.contains("pill-offline")) {
      refreshHealth();
    }
  });

  $("#tutor-form").addEventListener("submit", (event) => {
    event.preventDefault();
    submitTurn(false);
  });

  $("#attempt").addEventListener("keydown", (event) => {
    if (event.isComposing) return;
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      submitTurn(false);
    }
  });

  $("#solution").addEventListener("click", () => submitTurn(true));
  $("#reset").addEventListener("click", () => startNewRun(true, "same"));
  $("#generate").addEventListener("click", () => startNewRun(true, "random"));
  $("#default-problem").addEventListener("click", () => startNewRun(true, "default"));

  refreshHealth();
  startNewRun(false, "default");
})();
