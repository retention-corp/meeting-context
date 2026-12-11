#!/usr/bin/env node
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { loadBusConfig, readLiveSnippet } from './live-bus-lib.mjs';

function emit(obj) {
  process.stdout.write(JSON.stringify(obj) + '\n');
}

function userStateDir() {
  const uid = typeof process.getuid === 'function' ? process.getuid() : 'user';
  return path.join(os.tmpdir(), `meeting-context-agy-hook-${uid}`);
}

function hasInjectedCurrentTurn(convId, turnKey) {
  const stateDir = userStateDir();
  const markFile = path.join(stateDir, `${convId}.txt`);
  if (fs.existsSync(markFile) && fs.readFileSync(markFile, 'utf8') === turnKey) {
    return true;
  }
  fs.mkdirSync(stateDir, { recursive: true, mode: 0o700 });
  fs.writeFileSync(markFile, turnKey);
  return false;
}

try {
  const payload = JSON.parse(fs.readFileSync(0, 'utf8') || '{}');
  const { busDir, freshnessSec, tailTurns } = loadBusConfig();
  const snippet = readLiveSnippet(busDir, freshnessSec, tailTurns);
  if (!snippet) {
    emit({});
    process.exit(0);
  }

  const convId = String(payload.conversationId || 'default').replace(/[^a-zA-Z0-9_-]/g, '') || 'default';
  const turnKey = `${snippet.sessionId}:${String(payload.lastUserInput || '')}`;
  if (hasInjectedCurrentTurn(convId, turnKey)) {
    emit({});
    process.exit(0);
  }

  emit({
    injectSteps: [
      {
        systemMessage: {
          systemMessage: snippet.text,
        },
      },
    ],
  });
} catch {
  emit({});
  process.exit(0);
}
