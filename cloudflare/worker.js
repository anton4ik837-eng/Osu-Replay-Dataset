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

  const epochs = await db.prepare(
    "SELECT trial, epoch, train_loss, validation_loss FROM training_epochs WHERE run_id = ? AND run_attempt = ? AND trial = ? ORDER BY epoch"
  ).bind(current.run_id, current.run_attempt, current.trial || 1).all();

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
    finished_at: current.status === "trained" ? current.updated_at : null,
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
      status=excluded.status, updated_at=excluded.updated_at,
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

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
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
      try { return await ingestWorkflowSnapshot(request, env); }
      catch (error) { return json({ error: "Workflow snapshot ingest failed.", detail: String(error) }, 500); }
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
