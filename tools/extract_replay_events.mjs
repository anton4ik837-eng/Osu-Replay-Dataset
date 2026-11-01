#!/usr/bin/env node
/**
 * Extract privacy-minimised replay frame events.
 * Beatmap joins are preserved; identifying player fields are never exported.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import { ScoreDecoder } from 'osu-parsers';

const ROOT = process.cwd();
const INPUTS = [
  { dir: path.join(ROOT, 'replays', 'standard'), prefix: 'std_', mode: 'standard', byte: 0 },
  { dir: path.join(ROOT, 'replays', 'mania'), prefix: 'mania_', mode: 'mania', byte: 3 },
];
const OUTPUT = path.join(ROOT, 'processed', 'events');
const PARSER_VERSION = 'osu-parsers-4.1.7-events-v3';
const PLAYER_SALT = process.env.REPLAY_PLAYER_SALT || '';

function finite(value) {
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

function readOsuString(bytes, offset) {
  if (offset >= bytes.length) return { value: "", end: offset };
  const marker = bytes[offset++];
  if (marker === 0) return { value: "", end: offset };
  if (marker !== 0x0b) throw new Error("invalid replay string marker");
  let length = 0, shift = 0;
  while (offset < bytes.length && shift <= 28) {
    const value = bytes[offset++];
    length |= (value & 0x7f) << shift;
    if ((value & 0x80) === 0) {
      const end = offset + length;
      if (end > bytes.length) throw new Error("invalid replay string length");
      return { value: new TextDecoder().decode(bytes.subarray(offset, end)), end };
    }
    shift += 7;
  }
  throw new Error("invalid replay string length");
}

function replayPlayerName(bytes) {
  // .osr header: mode byte + version int32 + beatmap hash + player name.
  const beatmap = readOsuString(bytes, 5);
  return readOsuString(bytes, beatmap.end).value.trim();
}

function pseudonymizeParticipant(token) {
  if (!token) return null;
  const value = "osu-consent-participant:" + token;
  return PLAYER_SALT
    ? crypto.createHmac("sha256", PLAYER_SALT).update(value).digest("hex")
    : crypto.createHash("sha256").update(value).digest("hex");
}

function replayResult(info, mode) {
  const counts = {
    count_300: finite(info?.count300),
    count_100: finite(info?.count100),
    count_50: finite(info?.count50),
    count_geki: finite(info?.countGeki),
    count_katu: finite(info?.countKatu),
    count_miss: finite(info?.countMiss),
  };
  let accuracy = finite(info?.accuracy);
  if (accuracy === null) {
    const c300 = counts.count_300 ?? 0;
    const c100 = counts.count_100 ?? 0;
    const c50 = counts.count_50 ?? 0;
    const miss = counts.count_miss ?? 0;
    if (mode === 'standard') {
      const total = c300 + c100 + c50 + miss;
      accuracy = total > 0 ? (300 * c300 + 100 * c100 + 50 * c50) / (300 * total) : null;
    } else {
      const geki = counts.count_geki ?? 0;
      const katu = counts.count_katu ?? 0;
      const total = geki + c300 + katu + c100 + c50 + miss;
      accuracy = total > 0
        ? (320 * geki + 300 * c300 + 200 * katu + 100 * c100 + 50 * c50) / (320 * total)
        : null;
    }
  }
  const mods = info?.mods;
  return {
    accuracy,
    accuracy_percent: accuracy === null ? null : accuracy * 100,
    rank: typeof info?.rank === 'string' ? info.rank : null,
    total_score: finite(info?.totalScore ?? info?.score),
    max_combo: finite(info?.maxCombo),
    perfect_combo: typeof info?.perfect === 'boolean' ? info.perfect : null,
    passed: typeof info?.passed === 'boolean' ? info.passed : null,
    total_hits: finite(info?.totalHits) ?? (mode === 'standard'
      ? (counts.count_300 ?? 0) + (counts.count_100 ?? 0) + (counts.count_50 ?? 0) + (counts.count_miss ?? 0)
      : (counts.count_geki ?? 0) + (counts.count_300 ?? 0) + (counts.count_katu ?? 0)
        + (counts.count_100 ?? 0) + (counts.count_50 ?? 0) + (counts.count_miss ?? 0)),
    counts,
    mods: typeof mods === 'string' ? mods
      : (mods && typeof mods.toString === 'function' ? mods.toString() : null),
  };
}

function readButtonState(frame) {
  const raw = Number(frame?.buttonState);
  if (Number.isFinite(raw)) {
    return {
      left1: Boolean(raw & 1),
      right1: Boolean(raw & 2),
      left2: Boolean(raw & 4),
      right2: Boolean(raw & 8),
      smoke: Boolean(raw & 16),
    };
  }
  const state = frame?.buttonState;
  if (!state || typeof state !== 'object') return null;
  const result = {};
  for (const key of ['mouseLeft', 'mouseRight', 'mouseLeft1', 'mouseLeft2', 'mouseRight1', 'mouseRight2', 'smoke']) {
    try {
      if (typeof frame[key] === 'boolean') result[key] = frame[key];
      else if (typeof state[key] === 'boolean') result[key] = state[key];
    } catch {}
  }
  return Object.keys(result).length ? result : null;
}

async function main() {
  await fs.mkdir(OUTPUT, { recursive: true });
  const decoder = new ScoreDecoder();
  let processed = 0, skipped = 0, failed = 0, grouped = 0;

  for (const group of INPUTS) {
    let names = [];
    try {
      names = (await fs.readdir(group.dir))
        .filter(name => name.toLowerCase().endsWith('.osr'))
        .sort();
    } catch {
      continue;
    }

    for (const name of names) {
      const id = name.slice(0, -4);
      // Accept both legacy sequential IDs and anonymised 128-bit UUID IDs.
      if (!new RegExp('^' + group.prefix + '(?:\\d{6}|[a-f0-9]{32}|\\d{6}_[a-f0-9]{12})$', 'i').test(id)) {
        console.error('SKIP invalid replay filename:', name);
        skipped++;
        continue;
      }

      const sourcePath = path.join(group.dir, name);
      const outputPath = path.join(OUTPUT, id + '.json');
      try {
        const bytes = await fs.readFile(sourcePath);
        if (bytes.length < 2 || bytes[0] !== group.byte) {
          throw new Error('mode byte does not match folder');
        }

        const score = await decoder.decodeFromPath(sourcePath, true);
        const replay = score?.replay;
        const info = score?.info ?? {};
        if (!replay || !Array.isArray(replay.frames) || replay.frames.length === 0) {
          throw new Error('parser returned no replay frames');
        }
        if (Number.isFinite(replay.mode) && replay.mode !== group.byte) {
          throw new Error('parsed replay mode does not match folder');
        }

        const frames = replay.frames.map((frame, index) => {
          const position = frame?.position;
          return {
            index,
            time: finite(frame?.startTime),
            interval: finite(frame?.interval),
            x: finite(position?.x ?? frame?.mouseX),
            y: finite(position?.y ?? frame?.mouseY),
            buttons: readButtonState(frame),
          };
        });
        if (frames.some(frame => frame.time === null)) {
          throw new Error('frame timestamps are missing or invalid');
        }

        const playerName = replayPlayerName(bytes);
        const participantMatch = playerName.match(/^participant_([a-f0-9]{12})$/i);
        const participantToken = participantMatch ? participantMatch[1].toLowerCase() : null;
        const userId = Number(info.userId);
        let playerGroup = null;
        let playerGroupSource = null;
        if (Number.isSafeInteger(userId) && userId > 0 && PLAYER_SALT) {
          playerGroup = crypto.createHmac('sha256', PLAYER_SALT).update('osu-user-id:' + userId).digest('hex');
          playerGroupSource = 'osu_user_id_hmac';
        } else if (participantToken) {
          playerGroup = pseudonymizeParticipant(participantToken);
          playerGroupSource = 'consent_participant_token';
        } else if (playerName && PLAYER_SALT) {
          // Legacy .osr files may still contain the original nickname. It is
          // never exported; only a keyed pseudonym is stored. Name changes can
          // split one account into multiple groups, so this is best-effort.
          const normalizedName = playerName.normalize('NFKC').toLocaleLowerCase('en-US');
          playerGroup = crypto.createHmac('sha256', PLAYER_SALT)
            .update('osu-legacy-player-name:' + normalizedName).digest('hex');
          playerGroupSource = 'legacy_player_name_hmac';
        }
        const beatmapId = Number(info.beatmapId);
        const payload = {
          schema_version: 1,
          replay_id: id,
          mode: group.mode,
          parser_version: PARSER_VERSION,
          beatmap_id: Number.isSafeInteger(beatmapId) && beatmapId > 0 ? beatmapId : null,
          beatmap_md5: typeof info.beatmapHashMD5 === 'string' ? info.beatmapHashMD5 : null,
          score_result: replayResult(info, group.mode),
          player_group: playerGroup,
          player_group_source: playerGroupSource,
          frame_count: frames.length,
          duration_ms: finite(replay.length) ?? frames.reduce((max, frame) => Math.max(max, frame.time), 0),
          frames,
          limitations: [
            'No beatmap was joined; hit offsets and map-dependent skill features are not inferred.',
            'Raw replay files may contain identifying metadata; this derived file omits player names, user IDs, and replay hashes.',
            'player_group is a pseudonym derived from an osu! account ID, anonymized consent token, or keyed legacy nickname; nickname-based grouping may split accounts after a rename.',
          ],
        };

        await fs.writeFile(outputPath, JSON.stringify(payload) + '\n', { flag: 'w' });
        if (playerGroup) grouped++;
        console.log('OK', id, 'frames=' + frames.length, 'player_group=' + (playerGroup ? 'yes' : 'no'));
        processed++;
      } catch (error) {
        console.error('FAIL', id + ':', error?.message || String(error));
        failed++;
      }
    }
  }

  console.log(JSON.stringify({ processed, skipped, failed, player_groups: grouped, parser_version: PARSER_VERSION }));
  if (failed) process.exitCode = 1;
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
, 'i').test(id)) {
        console.error('SKIP invalid replay filename:', name);
        skipped++;
        continue;
      }

      const sourcePath = path.join(group.dir, name);
      const outputPath = path.join(OUTPUT, id + '.json');
      try {
        const bytes = await fs.readFile(sourcePath);
        if (bytes.length < 2 || bytes[0] !== group.byte) {
          throw new Error('mode byte does not match folder');
        }

        const score = await decoder.decodeFromPath(sourcePath, true);
        const replay = score?.replay;
        const info = score?.info ?? {};
        if (!replay || !Array.isArray(replay.frames) || replay.frames.length === 0) {
          throw new Error('parser returned no replay frames');
        }
        if (Number.isFinite(replay.mode) && replay.mode !== group.byte) {
          throw new Error('parsed replay mode does not match folder');
        }

        const frames = replay.frames.map((frame, index) => {
          const position = frame?.position;
          return {
            index,
            time: finite(frame?.startTime),
            interval: finite(frame?.interval),
            x: finite(position?.x ?? frame?.mouseX),
            y: finite(position?.y ?? frame?.mouseY),
            buttons: readButtonState(frame),
          };
        });
        if (frames.some(frame => frame.time === null)) {
          throw new Error('frame timestamps are missing or invalid');
        }

        const playerName = replayPlayerName(bytes);
        const participantMatch = playerName.match(/^participant_([a-f0-9]{12})$/i);
        const participantToken = participantMatch ? participantMatch[1].toLowerCase() : null;
        const userId = Number(info.userId);
        let playerGroup = null;
        let playerGroupSource = null;
        if (Number.isSafeInteger(userId) && userId > 0 && PLAYER_SALT) {
          playerGroup = crypto.createHmac('sha256', PLAYER_SALT).update('osu-user-id:' + userId).digest('hex');
          playerGroupSource = 'osu_user_id_hmac';
        } else if (participantToken) {
          playerGroup = pseudonymizeParticipant(participantToken);
          playerGroupSource = 'consent_participant_token';
        } else if (playerName && PLAYER_SALT) {
          // Legacy .osr files may still contain the original nickname. It is
          // never exported; only a keyed pseudonym is stored. Name changes can
          // split one account into multiple groups, so this is best-effort.
          const normalizedName = playerName.normalize('NFKC').toLocaleLowerCase('en-US');
          playerGroup = crypto.createHmac('sha256', PLAYER_SALT)
            .update('osu-legacy-player-name:' + normalizedName).digest('hex');
          playerGroupSource = 'legacy_player_name_hmac';
        }
        const beatmapId = Number(info.beatmapId);
        const payload = {
          schema_version: 1,
          replay_id: id,
          mode: group.mode,
          parser_version: PARSER_VERSION,
          beatmap_id: Number.isSafeInteger(beatmapId) && beatmapId > 0 ? beatmapId : null,
          beatmap_md5: typeof info.beatmapHashMD5 === 'string' ? info.beatmapHashMD5 : null,
          score_result: replayResult(info, group.mode),
          player_group: playerGroup,
          player_group_source: playerGroupSource,
          frame_count: frames.length,
          duration_ms: finite(replay.length) ?? frames.reduce((max, frame) => Math.max(max, frame.time), 0),
          frames,
          limitations: [
            'No beatmap was joined; hit offsets and map-dependent skill features are not inferred.',
            'Raw replay files may contain identifying metadata; this derived file omits player names, user IDs, and replay hashes.',
            'player_group is a pseudonym derived from an osu! account ID, anonymized consent token, or keyed legacy nickname; nickname-based grouping may split accounts after a rename.',
          ],
        };

        await fs.writeFile(outputPath, JSON.stringify(payload) + '\n', { flag: 'w' });
        if (playerGroup) grouped++;
        console.log('OK', id, 'frames=' + frames.length, 'player_group=' + (playerGroup ? 'yes' : 'no'));
        processed++;
      } catch (error) {
        console.error('FAIL', id + ':', error?.message || String(error));
        failed++;
      }
    }
  }

  console.log(JSON.stringify({ processed, skipped, failed, player_groups: grouped, parser_version: PARSER_VERSION }));
  if (failed) process.exitCode = 1;
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
, 'i').test(id)) {
        console.error('SKIP invalid replay filename:', name);
        skipped++;
        continue;
      }

      const sourcePath = path.join(group.dir, name);
      const outputPath = path.join(OUTPUT, id + '.json');
      try {
        const bytes = await fs.readFile(sourcePath);
        if (bytes.length < 2 || bytes[0] !== group.byte) {
          throw new Error('mode byte does not match folder');
        }

        const score = await decoder.decodeFromPath(sourcePath, true);
        const replay = score?.replay;
        const info = score?.info ?? {};
        if (!replay || !Array.isArray(replay.frames) || replay.frames.length === 0) {
          throw new Error('parser returned no replay frames');
        }
        if (Number.isFinite(replay.mode) && replay.mode !== group.byte) {
          throw new Error('parsed replay mode does not match folder');
        }

        const frames = replay.frames.map((frame, index) => {
          const position = frame?.position;
          return {
            index,
            time: finite(frame?.startTime),
            interval: finite(frame?.interval),
            x: finite(position?.x ?? frame?.mouseX),
            y: finite(position?.y ?? frame?.mouseY),
            buttons: readButtonState(frame),
          };
        });
        if (frames.some(frame => frame.time === null)) {
          throw new Error('frame timestamps are missing or invalid');
        }

        const playerName = replayPlayerName(bytes);
        const participantMatch = playerName.match(/^participant_([a-f0-9]{12})$/i);
        const participantToken = participantMatch ? participantMatch[1].toLowerCase() : null;
        const userId = Number(info.userId);
        let playerGroup = null;
        let playerGroupSource = null;
        if (Number.isSafeInteger(userId) && userId > 0 && PLAYER_SALT) {
          playerGroup = crypto.createHmac('sha256', PLAYER_SALT).update('osu-user-id:' + userId).digest('hex');
          playerGroupSource = 'osu_user_id_hmac';
        } else if (participantToken) {
          playerGroup = pseudonymizeParticipant(participantToken);
          playerGroupSource = 'consent_participant_token';
        } else if (playerName && PLAYER_SALT) {
          // Legacy .osr files may still contain the original nickname. It is
          // never exported; only a keyed pseudonym is stored. Name changes can
          // split one account into multiple groups, so this is best-effort.
          const normalizedName = playerName.normalize('NFKC').toLocaleLowerCase('en-US');
          playerGroup = crypto.createHmac('sha256', PLAYER_SALT)
            .update('osu-legacy-player-name:' + normalizedName).digest('hex');
          playerGroupSource = 'legacy_player_name_hmac';
        }
        const beatmapId = Number(info.beatmapId);
        const payload = {
          schema_version: 1,
          replay_id: id,
          mode: group.mode,
          parser_version: PARSER_VERSION,
          beatmap_id: Number.isSafeInteger(beatmapId) && beatmapId > 0 ? beatmapId : null,
          beatmap_md5: typeof info.beatmapHashMD5 === 'string' ? info.beatmapHashMD5 : null,
          score_result: replayResult(info, group.mode),
          player_group: playerGroup,
          player_group_source: playerGroupSource,
          frame_count: frames.length,
          duration_ms: finite(replay.length) ?? frames.reduce((max, frame) => Math.max(max, frame.time), 0),
          frames,
          limitations: [
            'No beatmap was joined; hit offsets and map-dependent skill features are not inferred.',
            'Raw replay files may contain identifying metadata; this derived file omits player names, user IDs, and replay hashes.',
            'player_group is a pseudonym derived from an osu! account ID, anonymized consent token, or keyed legacy nickname; nickname-based grouping may split accounts after a rename.',
          ],
        };

        await fs.writeFile(outputPath, JSON.stringify(payload) + '\n', { flag: 'w' });
        if (playerGroup) grouped++;
        console.log('OK', id, 'frames=' + frames.length, 'player_group=' + (playerGroup ? 'yes' : 'no'));
        processed++;
      } catch (error) {
        console.error('FAIL', id + ':', error?.message || String(error));
        failed++;
      }
    }
  }

  console.log(JSON.stringify({ processed, skipped, failed, player_groups: grouped, parser_version: PARSER_VERSION }));
  if (failed) process.exitCode = 1;
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
, 'i').test(id)) {
        console.error('SKIP invalid replay filename:', name);
        skipped++;
        continue;
      }

      const sourcePath = path.join(group.dir, name);
      const outputPath = path.join(OUTPUT, id + '.json');
      try {
        const bytes = await fs.readFile(sourcePath);
        if (bytes.length < 2 || bytes[0] !== group.byte) {
          throw new Error('mode byte does not match folder');
        }

        const score = await decoder.decodeFromPath(sourcePath, true);
        const replay = score?.replay;
        const info = score?.info ?? {};
        if (!replay || !Array.isArray(replay.frames) || replay.frames.length === 0) {
          throw new Error('parser returned no replay frames');
        }
        if (Number.isFinite(replay.mode) && replay.mode !== group.byte) {
          throw new Error('parsed replay mode does not match folder');
        }

        const frames = replay.frames.map((frame, index) => {
          const position = frame?.position;
          return {
            index,
            time: finite(frame?.startTime),
            interval: finite(frame?.interval),
            x: finite(position?.x ?? frame?.mouseX),
            y: finite(position?.y ?? frame?.mouseY),
            buttons: readButtonState(frame),
          };
        });
        if (frames.some(frame => frame.time === null)) {
          throw new Error('frame timestamps are missing or invalid');
        }

        const playerName = replayPlayerName(bytes);
        const participantMatch = playerName.match(/^participant_([a-f0-9]{12})$/i);
        const participantToken = participantMatch ? participantMatch[1].toLowerCase() : null;
        const userId = Number(info.userId);
        let playerGroup = null;
        let playerGroupSource = null;
        if (Number.isSafeInteger(userId) && userId > 0 && PLAYER_SALT) {
          playerGroup = crypto.createHmac('sha256', PLAYER_SALT).update('osu-user-id:' + userId).digest('hex');
          playerGroupSource = 'osu_user_id_hmac';
        } else if (participantToken) {
          playerGroup = pseudonymizeParticipant(participantToken);
          playerGroupSource = 'consent_participant_token';
        } else if (playerName && PLAYER_SALT) {
          // Legacy .osr files may still contain the original nickname. It is
          // never exported; only a keyed pseudonym is stored. Name changes can
          // split one account into multiple groups, so this is best-effort.
          const normalizedName = playerName.normalize('NFKC').toLocaleLowerCase('en-US');
          playerGroup = crypto.createHmac('sha256', PLAYER_SALT)
            .update('osu-legacy-player-name:' + normalizedName).digest('hex');
          playerGroupSource = 'legacy_player_name_hmac';
        }
        const beatmapId = Number(info.beatmapId);
        const payload = {
          schema_version: 1,
          replay_id: id,
          mode: group.mode,
          parser_version: PARSER_VERSION,
          beatmap_id: Number.isSafeInteger(beatmapId) && beatmapId > 0 ? beatmapId : null,
          beatmap_md5: typeof info.beatmapHashMD5 === 'string' ? info.beatmapHashMD5 : null,
          score_result: replayResult(info, group.mode),
          player_group: playerGroup,
          player_group_source: playerGroupSource,
          frame_count: frames.length,
          duration_ms: finite(replay.length) ?? frames.reduce((max, frame) => Math.max(max, frame.time), 0),
          frames,
          limitations: [
            'No beatmap was joined; hit offsets and map-dependent skill features are not inferred.',
            'Raw replay files may contain identifying metadata; this derived file omits player names, user IDs, and replay hashes.',
            'player_group is a pseudonym derived from an osu! account ID, anonymized consent token, or keyed legacy nickname; nickname-based grouping may split accounts after a rename.',
          ],
        };

        await fs.writeFile(outputPath, JSON.stringify(payload) + '\n', { flag: 'w' });
        if (playerGroup) grouped++;
        console.log('OK', id, 'frames=' + frames.length, 'player_group=' + (playerGroup ? 'yes' : 'no'));
        processed++;
      } catch (error) {
        console.error('FAIL', id + ':', error?.message || String(error));
        failed++;
      }
    }
  }

  console.log(JSON.stringify({ processed, skipped, failed, player_groups: grouped, parser_version: PARSER_VERSION }));
  if (failed) process.exitCode = 1;
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
