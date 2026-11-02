const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
  "Access-Control-Max-Age": "86400"
};

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8", ...cors }
  });
}

async function ensureSchema(db) {
  await db.batch([
    db.prepare(`CREATE TABLE IF NOT EXISTS training_runs (
      run_id TEXT NOT NULL,
      run_attempt INTEGER NOT NULL,
      status TEXT NOT NULL DEFAULT 'queued',
      started_at TEXT,
      updated_at TEXT NOT NULL,
      run_url TEXT,
      cycle INTEGER,
      trial INTEGER,
      epoch INTEGER NOT NULL DEFAULT 0,
      total_epochs INTEGER,
      best_epoch INTEGER,
      train_loss REAL,
      validation_loss REAL,
      replay_count INTEGER,
      segment_count INTEGER,
      warm_started INTEGER,
      player_disjoint INTEGER,
      payload TEXT,
      PRIMARY KEY (run_id, run_attempt)
    )`),
    db.prepare(`CREATE TABLE IF NOT EXISTS training_epochs (
      run_id TEXT NOT NULL,
      run_attempt INTEGER NOT NULL,
      trial INTEGER NOT NULL,
      epoch INTEGER NOT NULL,
      train_loss REAL,
      validation_loss REAL,
      created_at TEXT NOT NULL,
      PRIMARY KEY (run_id, run_attempt, trial, epoch)
    )`)
  ]);
}

async function readTelemetry(db) {
  await ensureSchema(db);
  const current = await db.prepare(
    "SELECT * FROM training_runs ORDER BY updated_at DESC LIMIT 1"
  ).first();
  if (!current) {
    return { schema_version: 1, status: "idle", generated_at: new Date().toISOString(),
      training_cycles: 0, comparison_due_at: 7, latest: null, history: [],
      note: "Live telemetry endpoint is ready. Waiting for the next training run." };
  }

  const epochs = await db.prepare(`
    SELECT e.run_id, e.trial, e.epoch, e.train_loss, e.validation_loss, r.cycle
    FROM training_epochs e
    LEFT JOIN training_runs r ON r.run_id = e.run_id AND r.run_attempt = e.run_attempt
    WHERE e.run_id IN (
      SELECT run_id FROM training_runs ORDER BY updated_at DESC LIMIT 5
    )
    AND e.trial = COALESCE(r.trial, 1)
    ORDER BY r.cycle ASC, e.epoch ASC
  `).all();

  const historyResult = await db.prepare(
    "SELECT run_id, run_attempt, status, started_at, updated_at, cycle, replay_count, segment_count, warm_started, validation_loss FROM training_runs ORDER BY updated_at DESC LIMIT 50"
  ).all();

  const payload = current.payload ? JSON.parse(current.payload) : {};
  const latest = {
    ...payload,
    run_id: current.run_id,
    run_attempt: current.run_attempt,
    run_url: current.run_url,
    started_at: current.started_at,
    finished_at: payload.finished_at || (current.status === "trained" ? current.updated_at : null),
    cycle: current.cycle,
    epoch: current.epoch,
    total_epochs: current.total_epochs,
    best_epoch: current.best_epoch,
    train_loss: current.train_loss,
    validation_loss: current.validation_loss,
    replay_count: current.replay_count,
    segment_count: current.segment_count,
    warm_started: current.warm_started === null ? null : Boolean(current.warm_started),
    player_disjoint: current.player_disjoint === null ? null : Boolean(current.player_disjoint),
    epoch_history: (epochs.results || []).map(row => ({
      run_id: row.run_id, cycle: row.cycle, trial: row.trial,
      epoch: row.epoch, train_loss: row.train_loss, validation_loss: row.validation_loss
    })),
    status: current.status
  };

  return {
    schema_version: 1,
    generated_at: new Date().toISOString(),
    status: current.status,
    training_cycles: current.cycle || 0,
    comparison_due_at: 7,
    latest,
    history: (historyResult.results || []).map(row => ({
      run_id: row.run_id, run_attempt: row.run_attempt, cycle: row.cycle,
      started_at: row.started_at, finished_at: row.updated_at,
      replay_count: row.replay_count, segment_count: row.segment_count,
      warm_started: row.warm_started === null ? null : Boolean(row.warm_started),
      validation_loss: row.validation_loss, status: row.status
    })),
    note: "Live epoch telemetry from the replay training workflow. No replay files, player identifiers, or model weights are stored."
  };
}

async function readWorkflowSnapshot(db) {
  await db.prepare(`CREATE TABLE IF NOT EXISTS workflow_snapshots (
    run_id TEXT NOT NULL,
    run_attempt INTEGER NOT NULL,
    status TEXT NOT NULL,
    conclusion TEXT,
    run_url TEXT,
    run_number INTEGER,
    updated_at TEXT NOT NULL,
    jobs_json TEXT NOT NULL,
    PRIMARY KEY (run_id, run_attempt)
  )`).run();
  const row = await db.prepare("SELECT * FROM workflow_snapshots ORDER BY updated_at DESC LIMIT 1").first();
  if (!row) return { status: "unknown", latest: null, generated_at: new Date().toISOString() };
  let jobs = [];
  try { jobs = JSON.parse(row.jobs_json || "[]"); } catch {}
  return { status: row.status, latest: { run_id: row.run_id, run_attempt: row.run_attempt,
    conclusion: row.conclusion, run_url: row.run_url, run_number: row.run_number,
    updated_at: row.updated_at, jobs }, generated_at: new Date().toISOString() };
}

async function ingestWorkflowSnapshot(request, env) {
  if (!env.INGEST_TOKEN) return json({ error: "INGEST_TOKEN secret is not configured." }, 503);
  if ((request.headers.get("Authorization") || "") !== `Bearer ${env.INGEST_TOKEN}`)
    return json({ error: "Unauthorized" }, 401);
  if (!env.DB) return json({ error: "D1 binding DB is not configured." }, 503);
  const data = await request.json();
  const runId = String(data.run_id || "");
  const attempt = Number(data.run_attempt || 1);
  if (!runId || !Number.isInteger(attempt) || attempt < 1 || !Array.isArray(data.jobs))
    return json({ error: "Invalid workflow snapshot." }, 400);
  if (data.jobs.length > 100) return json({ error: "Too many jobs." }, 400);
  const jobs = data.jobs.map(job => ({
    name: String(job.name || "Unnamed job").slice(0, 180),
    status: String(job.status || "unknown").slice(0, 32),
    conclusion: job.conclusion ? String(job.conclusion).slice(0, 32) : null,
    steps: Array.isArray(job.steps) ? job.steps.slice(0, 200).map(step => ({
      name: String(step.name || "Unnamed step").slice(0, 220),
      status: String(step.status || "unknown").slice(0, 32),
      conclusion: step.conclusion ? String(step.conclusion).slice(0, 32) : null
    })) : []
  }));
  await env.DB.prepare(`CREATE TABLE IF NOT EXISTS workflow_snapshots (
    run_id TEXT NOT NULL, run_attempt INTEGER NOT NULL, status TEXT NOT NULL,
    conclusion TEXT, run_url TEXT, run_number INTEGER, updated_at TEXT NOT NULL,
    jobs_json TEXT NOT NULL, PRIMARY KEY (run_id, run_attempt)
  )`).run();
  const now = new Date().toISOString();
  await env.DB.prepare(`INSERT INTO workflow_snapshots
    (run_id, run_attempt, status, conclusion, run_url, run_number, updated_at, jobs_json)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(run_id, run_attempt) DO UPDATE SET status=excluded.status,
    conclusion=excluded.conclusion, run_url=excluded.run_url, run_number=excluded.run_number,
    updated_at=excluded.updated_at, jobs_json=excluded.jobs_json`)
    .bind(runId, attempt, String(data.status || "completed"), data.conclusion || null,
      data.run_url || null, Number(data.run_number || 0), now, JSON.stringify(jobs)).run();
  return json({ ok: true, run_id: runId, jobs: jobs.length });
}

async function ingest(request, env) {
  if (!env.INGEST_TOKEN) return json({ error: "INGEST_TOKEN secret is not configured." }, 503);
  const auth = request.headers.get("Authorization") || "";
  if (auth !== `Bearer ${env.INGEST_TOKEN}`) return json({ error: "Unauthorized" }, 401);

  let data;
  try { data = await request.json(); }
  catch { return json({ error: "Request body must be valid JSON." }, 400); }

  const runId = String(data.run_id || "");
  const attempt = Number(data.run_attempt || 1);
  const event = String(data.event || "");
  if (!runId || !Number.isInteger(attempt) || attempt < 1 ||
      !["started", "epoch", "completed", "failed"].includes(event)) {
    return json({ error: "Invalid run_id, run_attempt, or event." }, 400);
  }

  if (!env.DB) return json({ error: "D1 binding DB is not configured." }, 503);

  await ensureSchema(env.DB);
  const previous = await env.DB.prepare(
    "SELECT * FROM training_runs WHERE run_id = ? AND run_attempt = ?"
  ).bind(runId, attempt).first();

  const now = data.timestamp || new Date().toISOString();
  const status = event === "started" ? "in_progress" :
    event === "completed" ? "trained" : event === "failed" ? "failure" : "in_progress";
  const trial = Number(data.trial || previous?.trial || 1);
  const epoch = Number(data.epoch || previous?.epoch || 0);
  const payload = { ...(previous?.payload ? JSON.parse(previous.payload) : {}), ...data };
  const boolInt = value => value === undefined || value === null ? null : (value ? 1 : 0);

  await env.DB.prepare(`INSERT INTO training_runs
    (run_id, run_attempt, status, started_at, updated_at, run_url, cycle, trial, epoch,
     total_epochs, best_epoch, train_loss, validation_loss, replay_count, segment_count,
     warm_started, player_disjoint, payload)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(run_id, run_attempt) DO UPDATE SET
      status=excluded.status, started_at=COALESCE(excluded.started_at, training_runs.started_at),
      updated_at=excluded.updated_at,
      run_url=COALESCE(excluded.run_url, training_runs.run_url),
      cycle=COALESCE(excluded.cycle, training_runs.cycle),
      trial=excluded.trial, epoch=MAX(training_runs.epoch, excluded.epoch),
      total_epochs=COALESCE(excluded.total_epochs, training_runs.total_epochs),
      best_epoch=COALESCE(excluded.best_epoch, training_runs.best_epoch),
      train_loss=COALESCE(excluded.train_loss, training_runs.train_loss),
      validation_loss=COALESCE(excluded.validation_loss, training_runs.validation_loss),
      replay_count=COALESCE(excluded.replay_count, training_runs.replay_count),
      segment_count=COALESCE(excluded.segment_count, training_runs.segment_count),
      warm_started=COALESCE(excluded.warm_started, training_runs.warm_started),
      player_disjoint=COALESCE(excluded.player_disjoint, training_runs.player_disjoint),
      payload=excluded.payload`)
    .bind(runId, attempt, status, data.started_at || previous?.started_at || now, now,
      data.run_url || previous?.run_url || null, data.cycle ?? previous?.cycle ?? null,
      trial, epoch, data.total_epochs ?? previous?.total_epochs ?? null,
      data.best_epoch ?? previous?.best_epoch ?? null, data.train_loss ?? previous?.train_loss ?? null,
      data.validation_loss ?? previous?.validation_loss ?? null,
      data.replay_count ?? previous?.replay_count ?? null,
      data.segment_count ?? previous?.segment_count ?? null,
      boolInt(data.warm_started) ?? previous?.warm_started ?? null,
      boolInt(data.player_disjoint) ?? previous?.player_disjoint ?? null,
      JSON.stringify(payload)).run();

  if (event === "epoch" && Number.isInteger(Number(data.epoch)) &&
      Number.isFinite(Number(data.train_loss)) && Number.isFinite(Number(data.validation_loss))) {
    await env.DB.prepare(`INSERT INTO training_epochs
      (run_id, run_attempt, trial, epoch, train_loss, validation_loss, created_at)
      VALUES (?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(run_id, run_attempt, trial, epoch) DO UPDATE SET
        train_loss=excluded.train_loss, validation_loss=excluded.validation_loss,
        created_at=excluded.created_at`)
      .bind(runId, attempt, trial, Number(data.epoch), Number(data.train_loss),
        Number(data.validation_loss), now).run();
  }

  // Backfill epoch rows from the aggregate payload published after training.
  if (Array.isArray(data.epoch_history)) {
    const statements = data.epoch_history.filter(row => Number.isInteger(Number(row.epoch)) &&
      Number.isFinite(Number(row.train_loss)) && Number.isFinite(Number(row.validation_loss))).slice(0, 1000)
      .map(row => env.DB.prepare(`INSERT INTO training_epochs
        (run_id, run_attempt, trial, epoch, train_loss, validation_loss, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(run_id, run_attempt, trial, epoch) DO UPDATE SET
          train_loss=excluded.train_loss, validation_loss=excluded.validation_loss,
          created_at=excluded.created_at`)
        .bind(runId, attempt, Number(data.trial || 1), Number(row.epoch),
          Number(row.train_loss), Number(row.validation_loss), now));
    if (statements.length) await env.DB.batch(statements);
  }
  return json({ ok: true, event, run_id: runId, run_attempt: attempt });
}


const APP_ORIGIN = "https://anton4ik837-eng.github.io";
const TRACKER_URL = APP_ORIGIN + "/Osu-Daliy-Tracker/training.html";
const OWNER = "anton4ik837-eng";
const DATA_REPO = "anton4ik837-eng/Osu-Replay-Dataset";
const TRAINING_WORKFLOW = "replay-model-training.yml";
const COLLECTOR_WORKFLOW = "server-replay-collector.yml";

function b64url(bytes) {
  let s = ""; for (const b of new Uint8Array(bytes)) s += String.fromCharCode(b);
  return btoa(s).replace(/=/g, "").replace(/\+/g, "-").replace(/\//g, "_");
}
function fromB64url(s) {
  s = s.replace(/-/g, "+").replace(/_/g, "/");
  return Uint8Array.from(atob(s + "=".repeat((4 - s.length % 4) % 4)), c => c.charCodeAt(0));
}
async function hmac(secret, value) {
  const key = await crypto.subtle.importKey("raw", new TextEncoder().encode(secret), {name:"HMAC",hash:"SHA-256"}, false, ["sign","verify"]);
  return new Uint8Array(await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(value)));
}
async function issueSession(login, secret) {
  const payload = b64url(new TextEncoder().encode(JSON.stringify({login, exp:Math.floor(Date.now()/1000)+3600})));
  const sig = b64url(await hmac(secret, payload));
  return payload + "." + sig;
}
async function readSession(request, secret) {
  const token = (request.headers.get("Authorization") || "").replace(/^Bearer\s+/i, "");
  const parts = token.split(".");
  if (parts.length !== 2) return null;
  const expected = await hmac(secret, parts[0]);
  const actual = fromB64url(parts[1]);
  if (expected.length !== actual.length || !crypto.subtle) return null;
  let ok = false;
  const key = await crypto.subtle.importKey("raw", new TextEncoder().encode(secret), {name:"HMAC",hash:"SHA-256"}, false, ["verify"]);
  ok = await crypto.subtle.verify("HMAC", key, actual, new TextEncoder().encode(parts[0]));
  if (!ok) return null;
  try { const p=JSON.parse(new TextDecoder().decode(fromB64url(parts[0]))); return p.exp > Date.now()/1000 ? p : null; } catch { return null; }
}
async function oauthStart(env) {
  if (!env.GITHUB_CLIENT_ID) return json({error:"GITHUB_CLIENT_ID is not configured"},503);
  const state = b64url(crypto.getRandomValues(new Uint8Array(24)));
  const url = new URL("https://github.com/login/oauth/authorize");
  url.searchParams.set("client_id", env.GITHUB_CLIENT_ID);
  url.searchParams.set("redirect_uri", "https://osu-ai-training-telemetry.anton4ik837.workers.dev/auth/github/callback");
  url.searchParams.set("state", state);
  const headers = new Headers({Location:url.toString(),"Cache-Control":"no-store"});
  headers.append("Set-Cookie", "osu_oauth_state="+state+"; HttpOnly; Secure; SameSite=Lax; Path=/auth/github/callback; Max-Age=600");
  return new Response(null,{status:302,headers});
}
async function oauthCallback(request, env) {
  if (!env.GITHUB_CLIENT_ID || !env.GITHUB_CLIENT_SECRET || !env.DB) return new Response("GitHub OAuth is not configured.",{status:503});
  const url=new URL(request.url), state=url.searchParams.get("state")||"", code=url.searchParams.get("code")||"";
  const cookie=(request.headers.get("Cookie")||"").split(";").map(x=>x.trim()).find(x=>x.startsWith("osu_oauth_state="))?.slice(16)||"";
  const clear="osu_oauth_state=; HttpOnly; Secure; SameSite=Lax; Path=/auth/github/callback; Max-Age=0";
  if (!state || state!==cookie || !code) return new Response("OAuth state validation failed.",{status:400,headers:{"Set-Cookie":clear}});
  const exchange=await fetch("https://github.com/login/oauth/access_token",{method:"POST",headers:{"Accept":"application/json","Content-Type":"application/json"},body:JSON.stringify({client_id:env.GITHUB_CLIENT_ID,client_secret:env.GITHUB_CLIENT_SECRET,code})});
  const tokenData=await exchange.json();
  if (!exchange.ok || !tokenData.access_token) return new Response("GitHub OAuth exchange failed.",{status:502,headers:{"Set-Cookie":clear}});
  const profileResponse=await fetch("https://api.github.com/user",{headers:{Authorization:"Bearer "+tokenData.access_token,Accept:"application/vnd.github+json","User-Agent":"Osu-AI-Training-Panel"}});
  const profile=await profileResponse.json();
  if (!profileResponse.ok || !profile.login) return new Response("Could not verify GitHub identity.",{status:502,headers:{"Set-Cookie":clear}});
  const ticket=b64url(crypto.getRandomValues(new Uint8Array(32)));
  const hash=b64url(await crypto.subtle.digest("SHA-256",new TextEncoder().encode(ticket)));
  await env.DB.prepare("CREATE TABLE IF NOT EXISTS oauth_tickets (ticket_hash TEXT PRIMARY KEY, login TEXT NOT NULL, expires_at INTEGER NOT NULL)").run();
  await env.DB.prepare("INSERT INTO oauth_tickets(ticket_hash,login,expires_at) VALUES(?,?,?)").bind(hash,profile.login,Math.floor(Date.now()/1000)+180).run();
  return new Response(null,{status:302,headers:{"Location":TRACKER_URL+"?auth_ticket="+encodeURIComponent(ticket),"Cache-Control":"no-store","Set-Cookie":clear}});
}
async function exchangeTicket(request, env) {
  if (!env.DB || !env.SESSION_SECRET) return json({error:"Authentication storage is not configured."},503);
  let body; try {body=await request.json()} catch {return json({error:"Invalid JSON"},400)}
  const ticket=String(body.ticket||"");
  if (ticket.length<30 || ticket.length>200) return json({error:"Invalid ticket"},400);
  const hash=b64url(await crypto.subtle.digest("SHA-256",new TextEncoder().encode(ticket)));
  const row=await env.DB.prepare("SELECT login,expires_at FROM oauth_tickets WHERE ticket_hash=?").bind(hash).first();
  await env.DB.prepare("DELETE FROM oauth_tickets WHERE ticket_hash=?").bind(hash).run();
  if (!row || row.expires_at<Math.floor(Date.now()/1000)) return json({error:"Login ticket expired"},401);
  const session=await issueSession(row.login,env.SESSION_SECRET);
  return json({login:row.login,is_admin:row.login.toLowerCase()===OWNER,session,expires_in:3600});
}
async function authMe(request,env) {
  if (!env.SESSION_SECRET) return json({authenticated:false},200);
  const s=await readSession(request,env.SESSION_SECRET);
  return json(s?{authenticated:true,login:s.login,is_admin:s.login.toLowerCase()===OWNER}:{authenticated:false},s?200:401);
}
async function requireAdmin(request, env) {
  if (!env.SESSION_SECRET) return { error: json({error:"SESSION_SECRET is not configured"},503) };
  const session = await readSession(request, env.SESSION_SECRET);
  if (!session || session.login.toLowerCase() !== OWNER)
    return { error: json({error:"Admin access required"},403) };
  return { session };
}
async function ensureNightSchedule(db) {
  await db.prepare(`CREATE TABLE IF NOT EXISTS night_training_schedule (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    enabled INTEGER NOT NULL DEFAULT 0,
    start_time TEXT NOT NULL DEFAULT '23:00',
    end_time TEXT NOT NULL DEFAULT '07:00',
    timezone TEXT NOT NULL DEFAULT 'Asia/Almaty',
    last_window_date TEXT,
    last_dispatch_at TEXT,
    last_run_id TEXT,
    lease_until INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
  )`).run();
  await db.prepare(`INSERT OR IGNORE INTO night_training_schedule
    (id, enabled, start_time, end_time, timezone, updated_at)
    VALUES (1,0,'23:00','07:00','Asia/Almaty',?)`).bind(new Date().toISOString()).run();
}
async function getNightSchedule(db) {
  await ensureNightSchedule(db);
  const row = await db.prepare("SELECT enabled,start_time,end_time,timezone,last_window_date,last_dispatch_at,last_run_id,updated_at FROM night_training_schedule WHERE id=1").first();
  return {...row, enabled:Boolean(row.enabled)};
}
function validClock(value) { return typeof value === "string" && /^(?:[01]\d|2[0-3]):[0-5]\d$/.test(value); }
async function adminNightSchedule(request, env, save=false) {
  const auth = await requireAdmin(request,env);
  if (auth.error) return auth.error;
  if (!env.DB) return json({error:"D1 binding DB is not configured"},503);
  await ensureNightSchedule(env.DB);
  if (!save) return json({ok:true,schedule:await getNightSchedule(env.DB)});
  let body; try { body=await request.json(); } catch { return json({error:"Invalid JSON"},400); }
  const enabled=body.enabled===true;
  const start=String(body.start_time||""), end=String(body.end_time||"");
  if (!validClock(start)||!validClock(end)||start===end)
    return json({error:"Укажи корректное время начала и окончания; они не должны совпадать."},400);
  await env.DB.prepare(`UPDATE night_training_schedule SET enabled=?,start_time=?,end_time=?,
    timezone='Asia/Almaty',updated_at=? WHERE id=1`)
    .bind(enabled?1:0,start,end,new Date().toISOString()).run();
  return json({ok:true,schedule:await getNightSchedule(env.DB)});
}
async function ensureCollectorSchedule(db) {
  await db.prepare(`CREATE TABLE IF NOT EXISTS replay_collector_schedule (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    last_slot TEXT,
    lease_until INTEGER NOT NULL DEFAULT 0,
    last_dispatch_at TEXT,
    updated_at TEXT NOT NULL
  )`).run();
  await db.prepare("INSERT OR IGNORE INTO replay_collector_schedule (id,updated_at) VALUES (1,?)")
    .bind(new Date().toISOString()).run();
}
async function githubCollectorWorkflowRuns(env) {
  const response=await fetch("https://api.github.com/repos/"+DATA_REPO+"/actions/workflows/"+COLLECTOR_WORKFLOW+"/runs?per_page=20",{
    headers:{Authorization:"Bearer "+env.GITHUB_ACTIONS_TOKEN,Accept:"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28","User-Agent":"Osu-Replay-Collector-Scheduler"}
  });
  if(!response.ok) throw new Error("GitHub collector status query failed: HTTP "+response.status);
  const data=await response.json();
  return data.workflow_runs||[];
}
async function dispatchReplayCollector(env) {
  const response=await fetch("https://api.github.com/repos/"+DATA_REPO+"/actions/workflows/"+COLLECTOR_WORKFLOW+"/dispatches",{
    method:"POST",headers:{Authorization:"Bearer "+env.GITHUB_ACTIONS_TOKEN,Accept:"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28","Content-Type":"application/json","User-Agent":"Osu-Replay-Collector-Scheduler"},
    body:JSON.stringify({ref:"main",inputs:{dry_run:"false"}})
  });
  if(response.status!==204) throw new Error("Replay collector dispatch failed: HTTP "+response.status+" "+(await response.text()).slice(0,300));
}
async function runReplayCollectorScheduler(env) {
  // Automatic replay collection is paused to preserve GitHub Actions minutes.
  return;
  if (!env.DB || !env.GITHUB_ACTIONS_TOKEN) return;
  await ensureCollectorSchedule(env.DB);
  const now=Date.now(), iso=new Date(now).toISOString();
  const lock=await env.DB.prepare("UPDATE replay_collector_schedule SET lease_until=? WHERE id=1 AND lease_until<?")
    .bind(now+50000,now).run();
  if (!lock.meta?.changes) return;
  try {
    const d=new Date(now), minute=d.getUTCMinutes();
    const slotMinute=minute>=47?47:minute>=17?17:47;
    const slotDate=new Date(Date.UTC(d.getUTCFullYear(),d.getUTCMonth(),d.getUTCDate(),d.getUTCHours(),slotMinute));
    if (slotMinute===47 && minute<17) slotDate.setUTCHours(slotDate.getUTCHours()-1);
    const slot=slotDate.toISOString().slice(0,16);
    const state=await env.DB.prepare("SELECT last_slot FROM replay_collector_schedule WHERE id=1").first();
    if (state?.last_slot===slot) return;
    const runs=await githubCollectorWorkflowRuns(env);
    const active=runs.find(run=>run.status==="queued"||run.status==="in_progress");
    if (active) {
      await env.DB.prepare("UPDATE replay_collector_schedule SET last_slot=?,updated_at=? WHERE id=1")
        .bind(slot,iso).run();
      return;
    }
    await dispatchReplayCollector(env);
    await env.DB.prepare("UPDATE replay_collector_schedule SET last_slot=?,last_dispatch_at=?,updated_at=? WHERE id=1")
      .bind(slot,iso,iso).run();
  } finally {
    await env.DB.prepare("UPDATE replay_collector_schedule SET lease_until=0 WHERE id=1").run();
  }
}
async function githubWorkflowRuns(env) {
  const response=await fetch("https://api.github.com/repos/"+DATA_REPO+"/actions/workflows/"+TRAINING_WORKFLOW+"/runs?event=workflow_dispatch&per_page=20",{
    headers:{Authorization:"Bearer "+env.GITHUB_ACTIONS_TOKEN,Accept:"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28","User-Agent":"Osu-AI-Night-Scheduler"}
  });
  if(!response.ok) throw new Error("GitHub workflow status query failed: HTTP "+response.status);
  const data=await response.json();
  return data.workflow_runs||[];
}
async function dispatchNightCycle(env) {
  const response=await fetch("https://api.github.com/repos/"+DATA_REPO+"/actions/workflows/"+TRAINING_WORKFLOW+"/dispatches",{
    method:"POST",headers:{Authorization:"Bearer "+env.GITHUB_ACTIONS_TOKEN,Accept:"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28","Content-Type":"application/json","User-Agent":"Osu-AI-Night-Scheduler"},
    body:JSON.stringify({ref:"main",inputs:{training_mode:"continue",epochs:"200",patience:"20",trials:"1",nightly:"true"}})
  });
  if(response.status!==204) throw new Error("Night training dispatch failed: HTTP "+response.status+" "+(await response.text()).slice(0,300));
}
function localClockParts(date, timezone) {
  const parts=new Intl.DateTimeFormat("en-CA",{timeZone:timezone,year:"numeric",month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit",hourCycle:"h23"}).formatToParts(date);
  const p=Object.fromEntries(parts.map(x=>[x.type,x.value]));
  return {date:p.year+"-"+p.month+"-"+p.day,clock:p.hour+":"+p.minute};
}
function inWindow(clock,start,end) {
  return start<end ? clock>=start&&clock<end : clock>=start||clock<end;
}
async function runNightScheduler(env) {
  if (!env.DB || !env.GITHUB_ACTIONS_TOKEN) return;
  await ensureNightSchedule(env.DB);
  const now=Date.now(), iso=new Date(now).toISOString();
  const lock=await env.DB.prepare("UPDATE night_training_schedule SET lease_until=? WHERE id=1 AND lease_until<?")
    .bind(now+50000,now).run();
  if (!lock.meta?.changes) return;
  try {
    const cfg=await getNightSchedule(env.DB);
    if (!cfg.enabled) return;
    const local=localClockParts(new Date(now),cfg.timezone);
    if (!inWindow(local.clock,cfg.start_time,cfg.end_time)) return;
    const windowDate=cfg.start_time<cfg.end_time||local.clock>=cfg.start_time?local.date:
      localClockParts(new Date(now-86400000),cfg.timezone).date;
    const collectorRuns=await githubCollectorWorkflowRuns(env);
    if (collectorRuns.some(run=>run.status==="queued"||run.status==="in_progress")) return;
    const runs=await githubWorkflowRuns(env);
    const nightly=runs.filter(run=>String(run.display_title||"").toLowerCase().includes("nightly ai training"));
    const latest=nightly.sort((a,b)=>new Date(b.created_at)-new Date(a.created_at))[0];
    if (!latest) {
      if (cfg.last_window_date===windowDate) return;
      await dispatchNightCycle(env);
      await env.DB.prepare("UPDATE night_training_schedule SET last_window_date=?,last_dispatch_at=?,last_run_id=NULL,lease_until=0,updated_at=? WHERE id=1")
        .bind(windowDate,iso,iso).run();
      return;
    }
    if (latest.status!=="completed") return;
    if (latest.conclusion!=="success") {
      await env.DB.prepare("UPDATE night_training_schedule SET last_run_id=?,updated_at=? WHERE id=1").bind(String(latest.id),iso).run();
      return;
    }
    if (cfg.last_run_id===String(latest.id)) {
      if (cfg.last_window_date!==windowDate) {
        await env.DB.prepare("UPDATE night_training_schedule SET last_window_date=?,last_dispatch_at=NULL,last_run_id=NULL WHERE id=1")
          .bind(windowDate).run();
      } else {
        await dispatchNightCycle(env);
        await env.DB.prepare("UPDATE night_training_schedule SET last_dispatch_at=?,last_run_id=NULL,updated_at=? WHERE id=1")
          .bind(iso,iso).run();
      }
      return;
    }
    if (!cfg.last_dispatch_at || new Date(latest.created_at).getTime()>=new Date(cfg.last_dispatch_at).getTime()-60000) {
      await env.DB.prepare("UPDATE night_training_schedule SET last_run_id=?,updated_at=? WHERE id=1")
        .bind(String(latest.id),iso).run();
    }
  } finally {
    await env.DB.prepare("UPDATE night_training_schedule SET lease_until=0 WHERE id=1").run();
  }
}

async function dispatchTraining(request,env) {
  if (!env.SESSION_SECRET) return json({error:"SESSION_SECRET is not configured"},503);
  const s=await readSession(request,env.SESSION_SECRET);
  if (!s || s.login.toLowerCase()!==OWNER) return json({error:"Admin access required"},403);
  if (!env.GITHUB_ACTIONS_TOKEN) return json({error:"GITHUB_ACTIONS_TOKEN is not configured"},503);
  let b; try {b=await request.json()} catch {return json({error:"Invalid JSON"},400)}
  const mode=String(b.training_mode||"continue"), epochs=Number(b.epochs), patience=Number(b.patience), trials=Number(b.trials);
  if (!["continue","fresh"].includes(mode) || !Number.isInteger(epochs)||epochs<50||epochs>400 ||
      !Number.isInteger(patience)||patience<5||patience>50 || !Number.isInteger(trials)||trials<1||trials>5)
    return json({error:"Invalid training settings"},400);
  const response=await fetch("https://api.github.com/repos/"+DATA_REPO+"/actions/workflows/"+TRAINING_WORKFLOW+"/dispatches",{
    method:"POST",headers:{Authorization:"Bearer "+env.GITHUB_ACTIONS_TOKEN,Accept:"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28","Content-Type":"application/json","User-Agent":"Osu-AI-Training-Panel"},
    body:JSON.stringify({ref:"main",inputs:{training_mode:mode,epochs:String(epochs),patience:String(patience),trials:String(trials)}})
  });
  if(response.status!==204) return json({error:"GitHub workflow dispatch failed",status:response.status,detail:(await response.text()).slice(0,500)},502);
  return json({ok:true,message:"Training workflow dispatched"});
}

export default {
  async scheduled(controller, env, ctx) { ctx.waitUntil((async()=>{ await runReplayCollectorScheduler(env); await runNightScheduler(env); })()); },
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/auth/github/start") return oauthStart(env);
    if (request.method === "GET" && url.pathname === "/auth/github/callback") {
      try { return await oauthCallback(request,env); } catch(e) { return new Response("OAuth callback failed: "+String(e),{status:500}); }
    }
    if (request.method === "POST" && url.pathname === "/api/auth/exchange") {
      try { return await exchangeTicket(request,env); } catch(e) { return json({error:"Ticket exchange failed"},500); }
    }
    if (request.method === "GET" && url.pathname === "/api/auth/me") return authMe(request,env);
    if (request.method === "GET" && url.pathname === "/api/admin/night-training") {
      try { return await adminNightSchedule(request,env,false); } catch(e) { return json({error:"Schedule read failed",detail:String(e)},500); }
    }
    if (request.method === "POST" && url.pathname === "/api/admin/night-training") {
      try { return await adminNightSchedule(request,env,true); } catch(e) { return json({error:"Schedule save failed",detail:String(e)},500); }
    }
    if (request.method === "POST" && url.pathname === "/api/admin/training/dispatch") {
      try { return await dispatchTraining(request,env); } catch(e) { return json({error:"Training dispatch failed"},500); }
    }
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: cors });
    if (request.method === "GET" && (url.pathname === "/" || url.pathname === "/health")) {
      return json({ ok: true, service: "osu-ai-training-telemetry", database_bound: Boolean(env.DB),
        ingest_secret_configured: Boolean(env.INGEST_TOKEN) });
    }
    if (request.method === "GET" && url.pathname === "/api/workflow") {
      if (!env.DB) return json({ error: "D1 binding DB is not configured." }, 503);
      try { return json(await readWorkflowSnapshot(env.DB)); }
      catch (error) { return json({ error: "Workflow snapshot read failed.", detail: String(error) }, 500); }
    }
    if (request.method === "POST" && url.pathname === "/api/workflow") {
      try {
        // This route is also used for live training events because the legacy
        // /api/telemetry path is blocked by the edge before reaching the Worker.
        const probe = await request.clone().json();
        if (["started", "epoch", "completed", "failed"].includes(String(probe.event || "")))
          return await ingest(request, env);
        return await ingestWorkflowSnapshot(request, env);
      } catch (error) {
        return json({ error: "Workflow/telemetry ingest failed.", detail: String(error) }, 500);
      }
    }
    if (request.method === "GET" && url.pathname === "/api/telemetry") {
      if (!env.DB) return json({ error: "D1 binding DB is not configured." }, 503);
      try { return json(await readTelemetry(env.DB)); }
      catch (error) { return json({ error: "Telemetry read failed.", detail: String(error) }, 500); }
    }
    if (request.method === "POST" && url.pathname === "/api/telemetry") {
      try { return await ingest(request, env); }
      catch (error) { return json({ error: "Telemetry ingest failed.", detail: String(error) }, 500); }
    }
    return json({ error: "Not found" }, 404);
  }
};
