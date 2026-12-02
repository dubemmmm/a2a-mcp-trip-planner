const form = document.querySelector("#trip-form");
const planner = document.querySelector(".planner-shell");
const progressPanel = document.querySelector("#progress-panel");
const resultPanel = document.querySelector("#result-panel");
const submitButton = document.querySelector("#submit-button");
const formMessage = document.querySelector("#form-message");
const interestError = document.querySelector("#interest-error");
const transportError = document.querySelector("#transport-error");
const progressTitle = document.querySelector("#progress-title");
const progressCopy = document.querySelector("#progress-copy");
const eventTimeline = document.querySelector("#event-timeline");
const resultContent = document.querySelector("#result-content");
const resultMeta = document.querySelector("#result-meta");
const resultTitle = document.querySelector("#result-title");
const resultSummary = document.querySelector("#result-summary");
const startDate = document.querySelector("#start-date");
const endDate = document.querySelector("#end-date");
const responseSchema = "trip-plan.v1";

const today = new Date();
const localToday = new Date(today.getTime() - today.getTimezoneOffset() * 60000)
  .toISOString().slice(0, 10);
startDate.min = localToday;
endDate.min = localToday;

function addDays(dateString, days) {
  const value = new Date(`${dateString}T12:00:00`);
  value.setDate(value.getDate() + days);
  return value.toISOString().slice(0, 10);
}

startDate.addEventListener("change", () => {
  if (!startDate.value) return;
  endDate.min = addDays(startDate.value, 1);
  if (!endDate.value || endDate.value <= startDate.value) {
    endDate.value = addDays(startDate.value, 4);
  }
});

// ---- Tester note: the weather provider only forecasts a few days ahead ----
// OpenWeather's free forecast runs 5 days from now and the weather tool
// (agents_local/tools/weather.py) buckets it by UTC date, so the window is
// counted from today's UTC date. The last day is only partly covered.
const FORECAST_DAYS_AHEAD = 5;
const forecastWindowEnd = addDays(new Date().toISOString().slice(0, 10), FORECAST_DAYS_AHEAD);
const forecastWindow = document.querySelector("#forecast-window");
const dateHint = document.querySelector("#date-hint");
forecastWindow.textContent =
  `Today that means ${formatDate(localToday)} to ${formatDate(forecastWindowEnd)}. ` +
  "Pick a departure and return inside those dates to test weather end to end.";

function updateDateHint() {
  dateHint.className = "date-hint";
  dateHint.textContent = "";
  if (!startDate.value || !endDate.value) return;
  if (startDate.value > forecastWindowEnd) {
    dateHint.classList.add("hint-none");
    dateHint.textContent = "Your dates start after the forecast window, so this plan will have no live weather.";
  } else if (endDate.value > forecastWindowEnd) {
    dateHint.classList.add("hint-partial");
    dateHint.textContent =
      `Only ${formatDate(startDate.value)} to ${formatDate(forecastWindowEnd)} of this trip can get live weather.`;
  } else {
    dateHint.classList.add("hint-full");
    dateHint.textContent = "Your dates are inside the forecast window, so the whole trip can get live weather.";
  }
}
startDate.addEventListener("change", updateDateHint);
endDate.addEventListener("change", updateDateHint);

// ---- Trip wallet: what each agent costs, animated from payment events ----
const SVG_NS = "http://www.w3.org/2000/svg";
const AGENT_NAMES = { concierge: "Concierge", travel: "Travel", local: "Local", transit: "Transit" };
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const walletPanel = document.querySelector("#wallet-panel");
const walletRemaining = document.querySelector("#wallet-remaining");
const walletSub = document.querySelector("#wallet-sub");
const walletMode = document.querySelector("#wallet-mode");
const coinLayer = document.querySelector("#coin-layer");
const networkBill = document.querySelector("#network-bill");
let usdPerCredit = 0.01;
const LOOKUP_NAMES = {
  search_flights: "Flight search", search_hotels: "Hotel search", find_attractions: "Places search",
  recommend_restaurants: "Restaurant search", get_weather_forecast: "Weather forecast",
  get_route: "Route lookup", compare_modes: "Route comparison",
};

// The price list under the form, from the server's rate sheets.
async function loadRates() {
  let card;
  try {
    const response = await fetch("/api/rates");
    if (!response.ok) return;
    card = await response.json();
  } catch {
    return;
  }
  usdPerCredit = card.usd_per_credit || usdPerCredit;
  const rows = document.querySelector("#rate-rows");
  rows.replaceChildren();
  for (const [name, rate] of Object.entries(card.agents)) {
    const row = document.createElement("tr");
    const head = billCell("th", AGENT_NAMES[name] || name);
    head.scope = "row";
    const lookups = Object.entries(rate.lookups_mc)
      .map(([tool, mc]) => `${LOOKUP_NAMES[tool] || tool} ${credits(mc)}`)
      .join(", ");
    row.append(
      head,
      billCell("td", rate.model || "Not set"),
      billCell("td", `$${rate.input_usd_per_mtok.toFixed(2)}`),
      billCell("td", `$${rate.output_usd_per_mtok.toFixed(2)}`),
      billCell("td", rate.base_fee_mc ? `${credits(rate.base_fee_mc)} credits` : "None"),
      billCell("td", lookups ? `${lookups} credits each` : "None"),
    );
    rows.append(row);
  }
  document.querySelector("#rates").hidden = false;
}

const economy = { active: false, simulated: true, budget: 0, agents: new Map(), holds: new Map() };
const shownNumbers = new Map();
document.querySelectorAll("[data-wallet-agent] [data-detail]").forEach((detail) => {
  detail.dataset.initial = detail.textContent;
});

function credits(mc) {
  return (mc / 1000).toFixed(2);
}

function blankAgentCosts() {
  return { spent: 0, held: 0, base: 0, llm: 0, api: 0, jobs: 0, turns: 0, tokensIn: 0, tokensOut: 0, lookups: 0, itemized: false, estimated: false, capped: false, skipped: false };
}

function resetEconomy() {
  economy.active = false;
  economy.budget = 0;
  economy.holds.clear();
  economy.agents.clear();
  for (const name of Object.keys(AGENT_NAMES)) economy.agents.set(name, blankAgentCosts());
  shownNumbers.forEach((state) => cancelAnimationFrame(state.frame));
  shownNumbers.clear();
  coinLayer.replaceChildren();
  walletPanel.hidden = true;
  walletPanel.classList.remove("is-over");
  networkBill.hidden = true;
  document.querySelectorAll("[data-wallet-agent]").forEach((card) => {
    card.classList.remove("is-holding", "is-skipped", "just-paid");
    card.querySelector("[data-spent]").textContent = "0.00";
    const detail = card.querySelector("[data-detail]");
    detail.textContent = detail.dataset.initial;
  });
  document.querySelectorAll("[data-cost-for]").forEach((label) => { label.textContent = ""; });
  document.querySelectorAll("#wallet-meter span").forEach((segment) => { segment.style.width = "0%"; });
}

// Count a number up or down to its new value instead of snapping to it.
function tweenCredits(element, targetMc, suffix = "") {
  const state = shownNumbers.get(element) || { value: 0, frame: 0 };
  cancelAnimationFrame(state.frame);
  shownNumbers.set(element, state);
  if (reduceMotion || document.hidden) {
    state.value = targetMc;
    element.textContent = credits(targetMc) + suffix;
    return;
  }
  const from = state.value;
  const startedAt = performance.now();
  const step = (now) => {
    const progress = Math.min(1, (now - startedAt) / 900);
    state.value = from + (targetMc - from) * (1 - Math.pow(1 - progress, 3));
    element.textContent = credits(state.value) + suffix;
    if (progress < 1) state.frame = requestAnimationFrame(step);
  };
  state.frame = requestAnimationFrame(step);
}

function renderWallet() {
  let spent = 0;
  let held = 0;
  economy.agents.forEach((costs) => { spent += costs.spent; held += costs.held; });
  const committed = spent + held;
  const over = committed > economy.budget;
  tweenCredits(walletRemaining, Math.max(0, economy.budget - committed));
  walletPanel.classList.toggle("is-over", over);
  walletSub.textContent = over
    ? `Over the ${credits(economy.budget)} budget by ${credits(committed - economy.budget)}`
    : `of ${credits(economy.budget)} (${dollars(economy.budget)}). ${credits(spent)} paid, ${credits(held)} on hold`;

  const scale = Math.max(economy.budget, committed) || 1;
  economy.agents.forEach((costs, name) => {
    for (const kind of ["spent", "held"]) {
      const segment = document.querySelector(`#wallet-meter [data-seg="${name}"][data-kind="${kind}"]`);
      if (segment) segment.style.width = `${(costs[kind] / scale) * 100}%`;
    }
    const card = document.querySelector(`[data-wallet-agent="${name}"]`);
    tweenCredits(card.querySelector("[data-spent]"), costs.spent);
    card.classList.toggle("is-holding", costs.held > 0);
    card.classList.toggle("is-skipped", costs.skipped && costs.jobs === 0);
    const nodeCost = document.querySelector(`[data-cost-for="${name}"]`);
    if (nodeCost && (costs.spent > 0 || costs.held > 0)) tweenCredits(nodeCost, costs.spent, " cr");
  });
}

function setCostDetail(agent, text) {
  const detail = document.querySelector(`[data-wallet-agent="${agent}"] [data-detail]`);
  if (detail) detail.textContent = text;
}

function flashPaid(agent) {
  const card = document.querySelector(`[data-wallet-agent="${agent}"]`);
  if (!card) return;
  card.classList.remove("just-paid");
  void card.offsetWidth;
  card.classList.add("just-paid");
}

// Send a coin along the edge: out to the specialist for a hold, back for a refund.
function flyCoin(agent, kind) {
  const edge = document.querySelector(`.graph-edge[data-edge="${agent}"]`);
  if (reduceMotion || document.hidden || !edge) return;
  const length = edge.getTotalLength();
  if (!length) return;
  const coin = document.createElementNS(SVG_NS, "circle");
  coin.setAttribute("r", "6");
  coin.setAttribute("class", `coin coin-${kind}`);
  coinLayer.append(coin);
  const startedAt = performance.now();
  const step = (now) => {
    const progress = Math.min(1, (now - startedAt) / 850);
    const eased = progress < 0.5 ? 2 * progress * progress : 1 - Math.pow(-2 * progress + 2, 2) / 2;
    const point = edge.getPointAtLength(length * (kind === "refund" ? 1 - eased : eased));
    coin.setAttribute("cx", point.x);
    coin.setAttribute("cy", point.y);
    if (progress < 1) requestAnimationFrame(step);
    else coin.remove();
  };
  requestAnimationFrame(step);
}

function floatCost(agent, mc) {
  const node = document.querySelector(`.agent-node[data-agent="${agent}"]`);
  const position = /translate\(([\d.]+)[ ,]+([\d.]+)\)/.exec(node?.getAttribute("transform") || "");
  if (reduceMotion || document.hidden || !position) return;
  const label = document.createElementNS(SVG_NS, "text");
  label.setAttribute("class", "cost-float");
  label.setAttribute("x", position[1]);
  label.setAttribute("y", String(Number(position[2]) - 46));
  label.textContent = credits(mc);
  label.addEventListener("animationend", () => label.remove());
  coinLayer.append(label);
}

function count(value) {
  return Math.round(value).toLocaleString("en-US");
}

function dollars(mc) {
  return `$${((mc / 1000) * usdPerCredit).toFixed(2)}`;
}

function tokenDetail(costs) {
  return `${count(costs.tokensIn)} tokens read, ${count(costs.tokensOut)} written`;
}

function itemizedDetail(costs) {
  return `${tokenDetail(costs)}, ${costs.lookups} lookup${costs.lookups === 1 ? "" : "s"}. ` +
    `Fee ${credits(costs.base)}, model ${credits(costs.llm)}, data ${credits(costs.api)}` +
    (costs.capped ? ", capped at its quote" : "") +
    (costs.estimated ? " (estimated)" : "");
}

// Returns true when the event was a wallet event.
function applyEconomyEvent(event) {
  const data = event.data || {};
  if (event.kind === "budget.opened") {
    economy.active = true;
    economy.budget = data.budget_mc || 0;
    economy.simulated = Boolean(data.simulated);
    walletMode.textContent = economy.simulated ? "simulated credits" : "ledger credits";
    walletPanel.hidden = false;
    renderWallet();
    return true;
  }
  if (!event.kind.startsWith("payment.")) return false;
  const costs = economy.agents.get(event.agent);
  if (!economy.active || !costs) return true;

  if (event.kind === "payment.quoted") {
    setCostDetail(event.agent, `Quoted up to ${credits(data.ceiling_mc || 0)} for this task`);
  } else if (event.kind === "payment.reserved") {
    const amount = data.amount_mc || 0;
    economy.holds.set(data.reservation_id, { amount });
    costs.held += amount;
    setCostDetail(
      event.agent,
      `${credits(amount)} on hold while it works` + (data.counter ? " (countered down to fit the budget)" : "")
    );
    flyCoin(event.agent, "hold");
  } else if (event.kind === "payment.captured" || event.kind === "payment.released") {
    const hold = economy.holds.get(data.reservation_id);
    const heldAmount = hold ? hold.amount : data.held_mc || 0;
    economy.holds.delete(data.reservation_id);
    costs.held = Math.max(0, costs.held - heldAmount);
    const charged = event.kind === "payment.captured" ? data.charged_mc || 0 : 0;
    if (event.kind === "payment.captured") {
      costs.spent += charged;
      costs.jobs += 1;
      if (typeof data.base_mc === "number") {
        costs.itemized = true;
        costs.base += data.base_mc;
        costs.llm += data.llm_mc || 0;
        costs.api += data.api_mc || 0;
        costs.estimated = costs.estimated || Boolean(data.estimated);
        const usage = data.usage || {};
        costs.tokensIn += usage.input_tokens || 0;
        costs.tokensOut += usage.output_tokens || 0;
        for (const calls of Object.values(usage.tool_calls || {})) costs.lookups += calls;
        // A specialist can never charge more than the ceiling it quoted.
        costs.capped = costs.capped || data.base_mc + (data.llm_mc || 0) + (data.api_mc || 0) > charged;
      }
      setCostDetail(event.agent, costs.itemized ? itemizedDetail(costs) : `Paid for ${costs.jobs} task${costs.jobs === 1 ? "" : "s"}`);
      floatCost(event.agent, charged);
      flashPaid(event.agent);
    } else {
      setCostDetail(event.agent, "Hold returned, nothing charged");
    }
    if (heldAmount > charged) flyCoin(event.agent, "refund");
  } else if (event.kind === "payment.rejected") {
    costs.skipped = true;
    setCostDetail(
      event.agent,
      data.reason === "trip_budget_exhausted" ? "Not hired: its quote was more than the wallet had left" : "Not hired for this trip"
    );
  } else if (event.kind === "payment.metered") {
    const charged = data.charged_mc || 0;
    costs.spent += charged;
    costs.llm += charged;
    costs.turns += 1;
    costs.itemized = true;
    costs.tokensIn += data.input_tokens || 0;
    costs.tokensOut += data.output_tokens || 0;
    setCostDetail(event.agent, `${costs.turns} model turn${costs.turns === 1 ? "" : "s"} so far. ${tokenDetail(costs)}`);
    floatCost(event.agent, charged);
    flashPaid(event.agent);
  }
  renderWallet();
  return true;
}

function billCell(tag, text) {
  const cell = document.createElement(tag);
  cell.textContent = text;
  return cell;
}

function renderNetworkBill() {
  if (!economy.active) {
    networkBill.hidden = true;
    return;
  }
  const rows = document.querySelector("#bill-rows");
  rows.replaceChildren();
  let total = 0;
  let estimated = false;
  let capped = false;
  economy.agents.forEach((costs, name) => {
    total += costs.spent;
    estimated = estimated || costs.estimated;
    capped = capped || costs.capped;
    const row = document.createElement("tr");
    const head = billCell("th", AGENT_NAMES[name]);
    head.scope = "row";
    const swatch = document.createElement("i");
    swatch.style.background = `var(--agent-${name})`;
    head.prepend(swatch);
    let work = costs.skipped ? "Not hired" : "Not called";
    if (name === "concierge") work = `${costs.turns} model turn${costs.turns === 1 ? "" : "s"}`;
    else if (costs.jobs) work = `${costs.jobs} job${costs.jobs === 1 ? "" : "s"}, ${costs.lookups} lookup${costs.lookups === 1 ? "" : "s"}`;
    const part = (mc) => (costs.itemized ? credits(mc) : "–");
    const tokens = (value) => (costs.tokensIn || costs.tokensOut ? count(value) : "–");
    row.append(head, billCell("td", work), billCell("td", tokens(costs.tokensIn)), billCell("td", tokens(costs.tokensOut)), billCell("td", part(costs.base)), billCell("td", part(costs.llm)), billCell("td", part(costs.api)), billCell("td", credits(costs.spent) + (costs.capped ? " *" : "")));
    rows.append(row);
  });
  document.querySelector("#bill-total").textContent = `${credits(total)} credits, about ${dollars(total)}`;
  const left = economy.budget - total;
  document.querySelector("#bill-meta").textContent =
    `${credits(economy.budget)} credit budget, ` +
    (left >= 0 ? `${credits(left)} left` : `${credits(-left)} over`);
  document.querySelector("#bill-note").textContent = economy.simulated
    ? "No money moved: the wallet is play money with a budget drawn at random for this trip. The prices are real. " +
      "One credit is one US cent, tokens are priced at each model's list price and lookups at what the data provider charges. " +
      "Each agent quoted a ceiling, that amount was held, and it was paid for the tokens and lookups it used plus its fee, with the rest of the hold returned." +
      (capped ? " * This agent's usage came to more than the ceiling it quoted, so it was paid the ceiling and absorbed the rest." : "") +
      (estimated ? " Charges marked estimated used the rate sheet's estimate because the specialist reported no usage." : "")
    : "Settled through the ledger service: quotes were reserved from the Concierge wallet and captured by each specialist.";
  networkBill.hidden = false;
}

const agentStates = new Map();
const STATUS_LABELS = {
  queued: "Queued", requested: "Hired", submitted: "Task accepted", working: "Working",
  completed: "Done", failed: "Failed", skipped: "Not hired",
};

function resetLiveView() {
  agentStates.clear();
  resetEconomy();
  eventTimeline.replaceChildren();
  progressPanel.classList.remove("is-complete");
  progressTitle.textContent = "Planning your trip";
  progressCopy.textContent = "Connecting the Concierge to the specialist agents.";
  document.querySelectorAll(".agent-node").forEach((node) => {
    node.classList.remove("queued", "requested", "submitted", "working", "completed", "failed", "skipped");
  });
  document.querySelectorAll(".graph-edge").forEach((edge) => {
    edge.classList.remove("active", "completed", "failed");
  });
  document.querySelectorAll("[data-status-for]").forEach((label) => {
    label.textContent = label.dataset.statusFor === "concierge" ? "Queued" : "Waiting";
  });
}

function agentForTool(toolName) {
  if (toolName === "call_travel_agent") return "travel";
  if (toolName === "call_local_experience_agent") return "local";
  if (toolName === "call_transit_agent") return "transit";
  return null;
}

function setAgentState(agent, status) {
  const node = document.querySelector(`.agent-node[data-agent="${agent}"]`);
  if (!node) return;
  const normalized = status === "requested" ? "requested" : status;
  node.classList.remove("queued", "requested", "submitted", "working", "completed", "failed", "skipped");
  node.classList.add(normalized);
  agentStates.set(agent, normalized);
  const label = document.querySelector(`[data-status-for="${agent}"]`);
  if (label) label.textContent = STATUS_LABELS[normalized] || normalized.replaceAll("_", " ");

  if (agent !== "concierge") {
    const edge = document.querySelector(`.graph-edge[data-edge="${agent}"]`);
    if (edge) {
      edge.classList.remove("active", "completed", "failed");
      if (normalized !== "skipped") {
        edge.classList.add(normalized === "completed" ? "completed" : normalized === "failed" ? "failed" : "active");
      }
    }
  }
}

function appendTimelineEvent(event) {
  const item = document.createElement("li");
  item.className = `timeline-event event-${event.status || "info"}`;
  if (event.kind.startsWith("payment.") || event.kind === "budget.opened") item.classList.add("event-payment");
  const dot = document.createElement("span");
  dot.className = "timeline-dot";
  const body = document.createElement("span");
  body.className = "timeline-body";
  const heading = document.createElement("span");
  heading.className = "timeline-message";
  heading.textContent = event.message;
  const meta = document.createElement("span");
  meta.className = "timeline-meta";
  const time = new Date(event.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  meta.textContent = `${AGENT_NAMES[event.agent] || event.agent}, ${time}`;
  body.append(heading, meta);

  const preview = event.data?.preview;
  if (preview) {
    const detail = document.createElement("span");
    detail.className = "timeline-preview";
    detail.textContent = preview;
    body.append(detail);
  }
  item.append(dot, body);
  eventTimeline.prepend(item);
  while (eventTimeline.children.length > 24) eventTimeline.lastElementChild.remove();
}

function applyPlannerEvent(event) {
  let agent = event.agent;
  if (applyEconomyEvent(event)) {
    if (event.status) setAgentState(agent, event.status);
    appendTimelineEvent(event);
    return;
  }
  if (event.kind === "tool.called") {
    const delegatedAgent = agentForTool(event.data?.tool_name);
    if (delegatedAgent) {
      agent = delegatedAgent;
      setAgentState(agent, "requested");
    }
  } else if (event.status && agentStates.get(agent) !== "completed") {
    setAgentState(agent, event.status);
  }

  if (event.kind === "agent.artifact") {
    progressTitle.textContent = `${AGENT_NAMES[agent] || agent} delivered its research`;
    progressCopy.textContent = "The Concierge is adding it to the itinerary.";
  } else if (event.kind === "tool.called") {
    progressTitle.textContent = "The Concierge is hiring agents";
    progressCopy.textContent = event.message;
  } else if (event.kind === "agent.status" && event.status === "working") {
    progressTitle.textContent = `${AGENT_NAMES[agent] || agent} is working`;
    progressCopy.textContent = agent === "concierge"
      ? "Reading your trip and deciding which agents to hire."
      : "Searching live services for your trip.";
  }
  appendTimelineEvent(event);
}

// A plan runs on the server whether or not this page is watching. The stream
// numbers its events, so the browser's automatic reconnect resumes where it
// left off, and a reloaded page replays the plan from the start.
function streamPlan(streamUrl) {
  return new Promise((resolve, reject) => {
    const source = new EventSource(streamUrl);
    let settled = false;
    let failures = 0;
    const finish = (settle, value) => {
      settled = true;
      source.close();
      settle(value);
    };

    source.addEventListener("planner", (message) => {
      failures = 0;
      const event = JSON.parse(message.data);
      applyPlannerEvent(event);
      if (event.kind === "plan.completed") finish(resolve, event.data.result);
      else if (event.kind === "plan.failed") finish(reject, new Error(event.message));
    });
    source.onerror = () => {
      if (settled) return;
      failures += 1;
      if (source.readyState === EventSource.CLOSED || failures > 6) {
        finish(reject, new Error(
          "Lost the connection to your plan. Reload the page to pick it up again."
        ));
        return;
      }
      progressCopy.textContent = "Connection lost. Reconnecting to your plan.";
    };
  });
}

function selectedValues(name) {
  return [...form.querySelectorAll(`input[name="${name}"]:checked`)].map((input) => input.value);
}

function validateChoices() {
  const interests = selectedValues("interests");
  const modes = selectedValues("transport_modes");
  interestError.textContent = interests.length ? "" : "Pick at least one interest.";
  transportError.textContent = modes.length ? "" : "Pick at least one way of getting around.";
  return interests.length > 0 && modes.length > 0;
}

function formatDate(dateString) {
  return new Intl.DateTimeFormat("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  }).format(new Date(`${dateString}T00:00:00Z`));
}

function renderTripSummary(plan) {
  const items = [
    ["Route", `${plan.origin} to ${plan.destination}`],
    ["Dates", `${formatDate(plan.start_date)} to ${formatDate(plan.end_date)}`],
    ["Travelers", String(plan.travelers)],
    ["Budget", `$${Number(plan.budget.total_budget_usd).toLocaleString("en-US")}`],
  ];
  resultSummary.replaceChildren();
  for (const [label, value] of items) {
    const item = document.createElement("div");
    const itemLabel = document.createElement("dt");
    const itemValue = document.createElement("dd");
    itemLabel.textContent = label;
    itemValue.textContent = value;
    item.append(itemLabel, itemValue);
    resultSummary.append(item);
  }
}

// ---- Visitor: who is signed in and how many plans they have left ----
const visitorBar = document.querySelector("#visitor-bar");
const visitorSummary = document.querySelector("#visitor-summary");
const stubFacts = document.querySelector("#stub-facts");
const stubNote = document.querySelector("#stub-note");
const startOver = document.querySelector("#start-over");
let visitor = { auth_enabled: false, plans_left: null, plans_allowed: null };

function goToSignIn() {
  window.location.assign("/login");
}

async function loadVisitor() {
  const response = await fetch("/api/me", { headers: { Accept: "application/json" } });
  if (response.status === 401) {
    goToSignIn();
    return null;
  }
  if (!response.ok) throw new Error("The server did not answer. Reload the page to try again.");
  return response.json();
}

function plansLeftText(state) {
  if (state.plans_left === null) return "No limit";
  return `${state.plans_left} of ${state.plans_allowed}`;
}

function renderVisitor(state) {
  visitor = state;
  const outOfPlans = state.plans_left === 0;
  visitorBar.hidden = !state.auth_enabled;
  stubFacts.hidden = !state.auth_enabled;
  if (state.auth_enabled) {
    visitorSummary.textContent = state.plans_left === null
      ? state.username
      : `${state.username}, ${state.plans_left} plan${state.plans_left === 1 ? "" : "s"} left`;
    document.querySelector("#visitor-name").textContent = state.username;
    document.querySelector("#plans-left").textContent = plansLeftText(state);
  }
  submitButton.disabled = outOfPlans;
  startOver.hidden = outOfPlans;
  if (outOfPlans) {
    stubNote.textContent = "The one plan for this visit has been used.";
  } else if (state.plans_left === 1) {
    stubNote.textContent =
      "This uses your one plan and takes about a minute. If planning fails, you keep the plan.";
  } else {
    stubNote.textContent = "Planning takes about a minute while live services answer.";
  }
}

async function refreshVisitor() {
  try {
    const state = await loadVisitor();
    if (state) renderVisitor(state);
  } catch {
    // The page still works with what it already knows.
  }
}

function showPanel(panel) {
  for (const candidate of [planner, progressPanel, resultPanel]) candidate.hidden = candidate !== panel;
  window.scrollTo({ top: 0, behavior: reduceMotion ? "auto" : "smooth" });
}

function showResult(result, { stored = false } = {}) {
  if (result.schema_version !== responseSchema || !result.plan) {
    throw new Error("The server sent a plan this page cannot read. Reload the page and try again.");
  }
  resultTitle.textContent = result.plan.title;
  window.TripPlanRenderer.render(result.plan, resultContent);
  renderTripSummary(result.plan);
  if (stored) networkBill.hidden = true;
  else renderNetworkBill();
  resultMeta.textContent = stored
    ? "This is the itinerary from your plan. It stays here whenever you sign in."
    : `Four agents planned this in ${result.duration_seconds.toFixed(0)} seconds.`;
  showPanel(resultPanel);
}

async function followPlan(streamUrl) {
  showPanel(progressPanel);
  resetLiveView();
  const result = await streamPlan(streamUrl);
  progressPanel.classList.add("is-complete");
  progressTitle.textContent = "Your itinerary is ready";
  progressCopy.textContent = "The Concierge has combined the agents' research into one plan.";
  await new Promise((resolve) => window.setTimeout(resolve, 700));
  showResult(result);
}

function showFailure(error) {
  showPanel(planner);
  formMessage.textContent = error.message;
  formMessage.scrollIntoView({ block: "center" });
}

async function watchPlan(streamUrl) {
  submitButton.disabled = true;
  refreshVisitor().then(() => { submitButton.disabled = true; });
  try {
    await followPlan(streamUrl);
  } catch (error) {
    showFailure(error);
  }
  await refreshVisitor();
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  formMessage.textContent = "";
  if (submitButton.disabled) return;
  if (!form.reportValidity() || !validateChoices()) return;

  const data = new FormData(form);
  const payload = {
    origin: data.get("origin").trim(),
    destination: data.get("destination").trim(),
    start_date: data.get("start_date"),
    end_date: data.get("end_date"),
    travelers: Number(data.get("travelers")),
    budget_usd: Number(data.get("budget_usd")),
    interests: selectedValues("interests"),
    lodging_style: data.get("lodging_style"),
    pace: data.get("pace"),
    transport_modes: selectedValues("transport_modes"),
    notes: data.get("notes").trim() || null,
  };

  submitButton.disabled = true;
  submitButton.textContent = "Sending your trip";
  let response;
  let body;
  try {
    response = await fetch("/api/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json", "Prefer": "respond-async" },
      body: JSON.stringify(payload),
    });
    body = await response.json();
  } catch {
    formMessage.textContent = "The server did not answer. Check your connection and try again. Your plan was not used.";
    submitButton.disabled = false;
    submitButton.textContent = "Plan my trip";
    return;
  }
  submitButton.textContent = "Plan my trip";

  if (response.status === 401) {
    goToSignIn();
    return;
  }
  // 202: the plan started. 409: one is already running, so watch that one.
  if ((response.status === 202 || response.status === 409) && body.stream_url) {
    await watchPlan(body.stream_url);
    return;
  }
  if (response.ok) {
    try {
      showResult(body);
    } catch (error) {
      showFailure(error);
    }
  } else {
    formMessage.textContent = body.error || "The trip could not be planned. Try again.";
  }
  await refreshVisitor();
});

startOver.addEventListener("click", () => showPanel(planner));
form.addEventListener("change", () => {
  if (interestError.textContent || transportError.textContent) validateChoices();
});

document.querySelector("#sign-out").addEventListener("click", async () => {
  try {
    await fetch("/logout", { method: "POST" });
  } finally {
    goToSignIn();
  }
});

// On load: pick up a plan that is still running, or show the one already made.
(async function start() {
  let state;
  try {
    state = await loadVisitor();
  } catch (error) {
    formMessage.textContent = error.message;
    return;
  }
  if (!state) return;
  renderVisitor(state);
  loadRates();
  if (state.active_plan) {
    await watchPlan(state.active_plan.stream_url);
  } else if (state.last_result) {
    try {
      showResult(state.last_result, { stored: true });
    } catch {
      // An itinerary saved by an older version; the form is still usable.
    }
  }
})();
