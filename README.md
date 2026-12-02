# Trip Planner — Multi-Agent Network

A small network of three agents that plan a trip together: a **Concierge** that
talks to the user and runs the show, a **Travel** agent that handles flights and
hotels, and a **Local Experience** agent that handles attractions, restaurants,
and weather. They coordinate over A2A, each reaches its own tools over MCP, and
the whole thing is built on the OpenAI Agents SDK.

Read the accompanying Medium article: [Three Agents, One Protocol: What I
Learned Building with A2A and
MCP](https://medium.com/@chidubem.onwuchuluba/three-agents-one-protocol-what-i-learned-building-with-a2a-and-mcp-d64ac084272c).

The rest of this README is mostly about *why* it's shaped the way it is. If you
just want to run it, skip to [Running it](#running-it).

## The design

### Three agents, because the work actually splits three ways

I didn't start with "let's build a multi-agent system" — that's usually a
mistake. I started with the work. Planning a trip has three clusters of
concerns that barely overlap: *getting there and sleeping somewhere* (flights,
hotels, cost), *what to do once you're there* (sights, food, weather), and
*holding the whole thing together* (knowing the user, deciding what to ask for,
turning a pile of options into an itinerary).

Those clusters have different tools, different external APIs, and honestly
different reasoning needs. So they became three agents. The Concierge runs on a
stronger model because synthesis and planning are the hard part; the two
specialists run on a cheaper model because their job is mostly "call the right
tool and report back cleanly." That split is a real cost lever, not decoration.

If the work hadn't split this cleanly, I'd have kept it a single agent. The
network earns its keep here because each specialist can be developed, tested,
deployed, and scaled on its own.

### Every agent is the same four rings

This is the part I'm happiest with. Each agent is built as four concentric
layers, and each layer only knows about the one directly inside it:

```
Ring 4   A2A server      a2a_servers/travel.py     how other agents reach this one
Ring 3   SDK Agent       agents_travel/agent.py    the LLM, its instructions, its model
Ring 2   MCP server      mcp_servers/travel.py     how this agent reaches its tools
Ring 1   Domain tools    agents_travel/tools/      plain async functions that do the work
```

Ring 1 is just code. `search_flights(client, origin=..., destination=...)`
takes a client, calls SerpApi, and returns typed `FlightOption` models. It has
never heard of an LLM or a protocol, which means I can unit-test it in
milliseconds with a mocked HTTP client. Most of the actual logic lives here on
purpose.

Each ring out wraps the one below in a protocol it didn't previously care
about. Ring 2 describes those functions as MCP tools (JSON schemas in, JSON
text out). Ring 3 hands those tools to an LLM with a system prompt. Ring 4
publishes that whole agent to the network. The payoff: I can grab a tool
function directly in a test, *or* talk to it through MCP, *or* drive the full
agent over A2A — same core, three depths of integration. The parallel
`tools/ → mcp_servers/ → agents_*/ → a2a_servers/` folders aren't three separate
systems, they're the same agent viewed at four distances.

### MCP is how an agent reaches its own tools

MCP sits at ring 2 and answers one question: *how does this agent call its
tools?* A couple of choices worth calling out:

- **Two transports, same server.** In development the agent spawns its MCP
  server as a subprocess over stdio (`python -m mcp_servers.travel`). In
  deployment you point it at an HTTP URL instead and the server runs as its own
  process. The agent builder picks based on whether you pass `mcp_url` — nothing
  else changes. Co-located or remote is a deployment decision, not a rewrite.
- **The builder returns the server, it doesn't start it.** `build_travel_agent`
  hands back an *unstarted* MCP server object and lets the caller open it as a
  context manager. That keeps the lifecycle honest — whoever runs the agent owns
  starting and stopping its tools — and it's why the A2A executor opens the MCP
  servers for exactly the span of one task and closes them after.
- **Tools always return one JSON text block.** Pydantic models go out via
  `model_dump_json()`, everything else through `json.dumps`. It's the boring
  convention the Agents SDK already expects, so there's no custom glue between
  "tool returned a thing" and "the model can read it."

### A2A is how the agents reach each other

A2A sits at ring 4 and answers a different question: *how does one agent hand
work to another?* A bare function call can't carry identity, discovery, auth,
streaming progress, or long-running task state — A2A exists for exactly that.

- **Each agent publishes an Agent Card** at
  `/.well-known/agent-card.json` listing its skills with descriptions and
  examples. That's how the Concierge learns what a specialist can do without
  anyone hardcoding it.
- **One executor bridges protocol and agent.** `OpenAIAgentExecutor` is the seam:
  it pulls the user's text out of the incoming A2A message, runs it through our
  normal agent runner, and pushes status updates (`submitted → working →
  completed`) onto the event queue as it goes, then attaches the final answer as
  an artifact. Streaming clients see progress live; everyone gets the same result
  shape at the end.
- **Task state lives in memory, for now.** `InMemoryTaskStore` is plenty for the
  current scope. I left a clear note where it gets swapped for a database-backed
  store once we need tasks to survive a restart or support real "the agent needs
  more info from you" pauses.

### The nicest trick: a whole agent looks like one function

Here's where the three ideas snap together. The Concierge needs to call the
specialists — but I didn't want its prompt cluttered with URLs, discovery, retry
logic, or streaming. So the entire A2A round-trip (discover the card → submit the
task → await the result) is wrapped inside a single function tool:

```python
@function_tool(name_override="call_travel_agent", ...)
async def call_travel_agent(request: str) -> str:
    ...  # discovery, submission, awaiting, timeouts, error handling — all hidden
```

From the Concierge LLM's point of view, `call_travel_agent("find ATL→LIS for
May 10 under $800")` is just a function that takes English and returns English.
The URLs are closed over so they never appear as parameters. This is the
"you *can* model another agent as a tool" idea taken seriously — except the real
A2A protocol is still running underneath, not faked away.

So a full request runs **two nested tool-use loops**:

```
User → Concierge LLM
        └─ calls call_travel_agent(...)          (a function tool)
              └─ A2A: discover → submit → await   (agent ↔ agent)
                    └─ Travel LLM
                          └─ calls search_flights(...)   (an MCP tool)
                                └─ search_flights(client, ...) → SerpApi
```

The Concierge thinks it called a function. That "function" was a different agent
across the network running its own tool loop. Function tools are the glue, MCP
points inward to each agent's tools, A2A points sideways between agents.

### Decisions that show up everywhere

A few smaller calls that you'll see repeated throughout the code, with the
reasoning:

- **Dependencies are always injected.** `build_server(places_client,
  weather_client)`, `build_local_agent(mcp_server=...)`, `build_delegation_tools(
  client_factory=...)` — every layer takes its collaborators as arguments. That's
  the single reason the test suite can exercise the whole stack without touching
  a real API or model.
- **Typed from end to end.** Pydantic domain models are the contract between
  rings, and mypy runs strict across the source. The type *is* the API between a
  tool and the thing calling it.
- **Fail before the wire, not after.** The A2A client checks the skill exists on
  the card, the payload isn't empty, and it's under 100 KB — all before a single
  byte leaves the process. Caller bugs (a typo'd skill id, an interpolation that
  produced an empty string) die instantly instead of after a network round-trip.
- **Timeouts are layered, and deliberately.** The agent runner caps wall time per
  run; delegation sets its own per-call budget; and the HTTP client's *read*
  timeout is set to `None` on purpose, so a slow streaming response never gets
  cut off at the transport level — the application-level budget is the only thing
  allowed to call time.
- **Parallel delegations don't share a connection pool.** When the Concierge
  fires off both specialists in one turn (it's told they're independent), each
  call gets its own httpx client, so one finishing and closing can't yank the
  pool out from under the other.
- **Defaults, not errors, for unknown users.** Asking the store for a first-time
  user's preferences returns sensible defaults instead of raising. The Concierge
  can call it on anyone without a "does this user exist?" dance first.
- **Servers boot even with missing keys.** An MCP server starts fine without its
  API key; the individual tool reports the missing key only when it's actually
  called. Makes partial-config deployments and smoke tests painless.

## Running it

### Setup

```bash
python -m venv .venv
. .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
cp .env.example .env                  # fill in OPENAI_API_KEY at minimum
```

### Develop

```bash
pytest          # full suite, ~10s
mypy            # strict type-check across the source tree
```

### Run an MCP server (stdio, for Agents-SDK dev)

```bash
python -m mcp_servers.local
python -m mcp_servers.travel
python -m mcp_servers.concierge
```

### Run an A2A server (the deployment surface)

Each agent ships a uvicorn-ready ASGI app at `a2a_servers.<agent>:_uvicorn_app`:

```bash
uvicorn a2a_servers.local:_uvicorn_app --factory --env-file .env --host 0.0.0.0 --port 8001
uvicorn a2a_servers.travel:_uvicorn_app --factory --env-file .env --host 0.0.0.0 --port 8002
uvicorn a2a_servers.concierge:_uvicorn_app --factory --env-file .env --host 0.0.0.0 --port 8003
uvicorn a2a_servers.transit:_uvicorn_app --factory --env-file .env --host 0.0.0.0 --port 8004
```

### Run the ledger (agent economy)

Agent-to-agent calls are being made paid: each agent has a wallet, the
specialist quotes a price, the Concierge's credits are held in escrow while the
work runs, and they are paid out only if the task completes. The ledger is the
only thing that moves credits; agents hold keys, not money. Set the
`AGENT_KEY_*` and `ECONOMY_ADMIN_KEY` values in `.env`, then:

```bash
uvicorn economy.service:_uvicorn_app --factory --env-file .env --host 127.0.0.1 --port 8005
```

On startup it creates the four wallets and grants the Concierge its daily
allowance (`ECONOMY_DAILY_ALLOWANCE_MC`, in millicredits). A background sweeper
returns holds nobody settled. Amounts are integers in millicredits
(1 credit = 1000 mc). Agents call it through `economy.client.LedgerClient`.

An agent joins the economy when its `AGENT_KEY_<NAME>` is set:

- A **specialist** with a key publishes its prices on its Agent Card, answers
  quote requests, and only runs tasks that carry a held reservation. It
  captures the metered cost (tokens + tool calls, capped at the quote) on
  success and releases the hold on failure or cancellation. Without a key it
  runs free and its card shows no prices.
- The **Concierge** with a key pays per trip: for each priced specialist it
  asks for a quote, applies its spend policy (`ECONOMY_MAX_CALL_MC` per call,
  `ECONOMY_MAX_TRIP_MC` per trip, plus the daily cap and balance), counters
  once if the quote is too high, reserves, delegates, and settles. A call it
  cannot afford is not an error: the tool returns `NOT CALLED: ...` with the
  reason, and successful paid calls end with a receipt line.

### Run the public web app

Start the Travel, Local Experience, and Transit A2A servers, then run:

```bash
uvicorn web.app:app --env-file .env --host 127.0.0.1 --port 8080 --reload
```

Open `http://127.0.0.1:8080`. The structured form calls the three specialist
agents as tools and the Concierge aggregates their results into a validated
`TripPlanResponse`. The UI renders budget, provider alerts, flight and hotel
options, weather, daily activities, transport details, and booking next steps
as dedicated components rather than displaying free-form Markdown.

#### Notes for testers

- **Live weather only reaches about 5 days ahead.** The Local Experience agent
  gets weather from OpenWeather's free 5-day forecast, so only dates from today
  to roughly five days out get a live forecast (the form shows the exact dates).
  To test weather end to end, pick a departure and return inside that window.
  A trip partly or wholly outside it is still planned; its weather section is
  marked partial or unavailable instead of being guessed.
- **Flights, hotels, places and routes are not tied to that window.**
  Attractions and restaurants (Google Places) and routes (Google Routes) do not
  depend on the trip dates.
- **A slow provider no longer drops the call.** Agents wait up to
  `MCP_TOOL_TIMEOUT_SECONDS` (default 30) for one tool call. The Agents SDK
  default of 5 seconds was shorter than a slow flight search.

#### Visitor accounts (sign-in and one plan each)

The sign-in page prints a public guest username and password
(`WEB_DEMO_USERNAME` / `WEB_DEMO_PASSWORD`, default `guest` / `atlas-demo`).
Everyone who signs in with it gets their own guest account with one plan,
remembered by a cookie on their device and by their network address, so
signing in again, clearing cookies or opening a private window does not give a
second plan. Two limits to know: visitors on one network (an office, a
household) share the one plan, and behind a reverse proxy every visitor looks
like the proxy, so either run uvicorn with `--proxy-headers` or set
`WEB_DEMO_LIMIT_BY_ADDRESS=false` to limit by device only. Blank the username
or password to turn the guest sign-in off. Named accounts, below, work
alongside it.

The web app asks every visitor to sign in, and each account may plan **one**
trip. Accounts live in `visitors.db` (set `WEB_VISITORS_DB` to move it) and
are managed from the command line:

```bash
python -m web.visitors add ada                    # one plan; prints a generated password
python -m web.visitors add ada --password s3cret-1 --plans 3
python -m web.visitors add me --unlimited         # no limit, for you
python -m web.visitors list                       # who has used their plan
python -m web.visitors reset ada                  # give ada their plan back
python -m web.visitors remove ada
```

You can also set `WEB_OWNER_USERNAME` and `WEB_OWNER_PASSWORD` in `.env`; that
account is created at startup with no plan limit. `WEB_AUTH_ENABLED=false`
turns sign-in off for local development.

How the allowance behaves:

- The plan is taken when planning starts, after the request has passed
  validation and the rate limits. A plan that fails is given back.
- The finished itinerary is saved with the account, so a visitor who signs in
  again sees it even though they cannot plan another.
- A plan keeps running on the server if the page is closed or reloaded; the
  page picks it up again and replays what it missed.
- Passwords are stored as salted scrypt hashes, sessions as hashed tokens in an
  HTTP-only cookie (`WEB_SESSION_HOURS`, default 12). Sign-in is limited to 8
  attempts per address every 10 minutes.

Serve the app over HTTPS when it is public: the session cookie is only marked
`Secure` when the request arrives over HTTPS.

#### Rate limits

Every plan spends model tokens and provider searches, so there are limits at
three levels. All are environment variables; `0` turns a rate limit off.

| Level | Setting | Default | When it is hit |
|---|---|---|---|
| Web app | `WEB_PLANS_PER_CLIENT_PER_HOUR` | 6 | `429` with `Retry-After`, shown on the form |
| Web app | `WEB_PLANS_PER_DAY` | 60 | same, for all clients together |
| Web app | `WEB_MAX_TOKENS_PER_PLAN` | 120000 | the Concierge run is stopped and the plan fails |
| Each agent | `AGENT_TASKS_PER_MINUTE` / `AGENT_TASKS_PER_DAY` | 10 / 300 | the task is rejected before any model call; the Concierge plans without that agent |
| Each agent | `AGENT_MAX_TOKENS_PER_TASK` | 60000 | the task is stopped and fails |
| Travel | `TRAVEL_MAX_SEARCHES` | 5 | further SerpApi searches in that task are refused |
| Transit | `TRANSIT_MAX_ROUTE_REQUESTS` | 8 | further Google Routes lookups in that task are refused |

Counts are kept in memory per process, so they reset on restart and are not
shared between replicas.

#### The trip wallet (simulated agent economy)

**What a credit is.** One credit is one US cent of real running cost
(`USD_PER_CREDIT` in `economy/pricing.py`). Model tokens are priced at the
providers' list prices and each data lookup at what its provider charges, so
a trip's bill reads as what it cost to run plus each agent's small fee. A
typical trip comes to roughly 25 to 30 credits (about $0.27), and each plan
opens a wallet of 30 to 45 credits. The prices are constants at the bottom of
`economy/pricing.py` with the date they were checked; update them there when
a provider changes its prices or you change models. Lookups that fail are not
charged. The page explains all of this to visitors under the form ("How the
agents pay each other") and lists tokens read and written per agent on the
final bill. Older text below that gives specific credit amounts predates
this pricing.

Without `AGENT_KEY_CONCIERGE` the web app simulates the economy so the cost of
each agent is visible without running the ledger. Each plan opens a wallet with
a random budget between `ECONOMY_SIM_BUDGET_MIN_MC` and
`ECONOMY_SIM_BUDGET_MAX_MC` (6 to 10 credits by default). Then, per delegation:

1. the specialist's ceiling is quoted from its price sheet,
2. that amount is held from the wallet while the specialist works,
3. the specialist's metered charge (base fee + tokens + tool calls, which it
   already attaches to its response) is captured, capped at the hold, and the
   rest of the hold returns to the wallet.

The Concierge's own model usage is charged after every model turn. A specialist
whose quote no longer fits is countered down or not hired, exactly as with the
real ledger. Only the opening budget is random; every charge is real usage
priced in simulated credits, and no credits move anywhere. The live view
animates the wallet, and the result page itemises the bill per agent. Set
`ECONOMY_SIM_ENABLED=false` to turn it off. With the ledger configured, the
same panel shows the real quotes, holds and captures instead.

Each one exposes:
- `GET /.well-known/agent-card.json` — Agent Card discovery
- `POST /` — JSON-RPC dispatcher (send_message, get_task, subscribe, …)

### Calling another agent from code

```python
from a2a.client import ClientFactory
from shared.a2a_client import AgentDiscovery, submit_task, await_task

async with AgentDiscovery() as discovery:
    card = await discovery.discover("http://travel:8002")  # cached after first hit
    client = ClientFactory().create(card)
    try:
        handle = await submit_task(
            client, card,
            skill_id="search_flights",
            payload="Find ATL to LIS for May 10, under $800",
        )
        result = await await_task(handle, timeout_seconds=120)
        print(result.combined_text)
    finally:
        await client.close()
```

Validation runs before the network call: an unknown `skill_id`, an empty
payload, or a payload over 100 KB all fail fast with typed errors. `await_task`
defaults to streaming; pass `mode="poll"` (with the `client`) for environments
that can't hold a long-lived stream open, and you get back the same
`TaskResult` either way.

## Layout

```
shared/                       # cross-agent contracts and tools
├── config.py                 # typed Settings, get_api_key()
├── logging_setup.py
├── tracing.py
├── models.py                 # the domain types that cross every boundary
├── agent_runner.py           # run_agent_task: logging + timeout + error normalization
├── output_validation.py      # validate_agent_output (uses SDK output_type)
├── clients/brave.py
├── tools/web_search.py
└── a2a_client/               # the A2A client side
    ├── discovery.py          # AgentDiscovery — fetch + cache Agent Cards
    ├── submission.py         # submit_task + pre-flight validation
    └── awaiting.py           # await_task in stream or poll mode

agents_local/                 # Local Experience: clients, tools, agent builder
agents_travel/                # Travel: clients, tools, agent builder
agents_concierge/             # Concierge: store, user-data tools, delegation, agent builder
mcp_servers/                  # ring 2 — one MCP server per agent
a2a_servers/                  # ring 4 — one A2A server per agent

economy/                      # agent economy: the ledger and its service
├── ledger.py                 # Ledger — wallets, quotes, escrowed reservations, journal
├── service.py                # HTTP service on :8005, agent-key auth, expiry sweeper
├── client.py                 # LedgerClient — typed errors, fail-closed
├── pricing.py                # PricingPolicy + price sheets — quote ceilings, metered charges
├── card.py                   # the pricing extension on Agent Cards
├── protocol.py               # quote / reservation / receipt shapes carried in A2A metadata
├── policy.py                 # SpendPolicy — accept, counter once, or reject
├── payer.py                  # Concierge side: quote, decide, reserve, settle (per trip)
├── payee.py                  # specialist side: quote, verify payment, capture or release
├── models.py
└── errors.py

shared/tests/                 # mirrors the source tree
```

## Build status

Built in layers, inside-out — tools first, then the protocol wrappers, then the
orchestration on top.

| Layer | Status |
|---|---|
| 1 Shared foundations (config, logging, models, runner) | done |
| 2.1 Travel tools (SerpApi) | done |
| 2.2 Local Experience tools (Google Places + OpenWeather) | done |
| 2.3 Concierge tools (SQLite) | done |
| 2.4 MCP server wrapping (stdio + HTTP) | done |
| 3.1 Agent initialization | done |
| 3.2 Agent task execution | done |
| 3.3 Output validation | done |
| 4   A2A server (per agent) | done |
| 5.1 Agent discovery | done |
| 5.2 Task submission | done |
| 5.3 Task polling and streaming | done |
| 5.4 Input-required handling | deferred (needs the server-side pause/resume) |
| 6   Concierge orchestration (delegation tools + orchestrating agent) | in progress |
| E1  Agent economy: ledger + service | done |
| E2  Pricing on Agent Cards + metering | done |
| E3  Paid delegation (quote → reserve → settle) | done |
| E4  Budget-aware Concierge + wallet UI | next |
