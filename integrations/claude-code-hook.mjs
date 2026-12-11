#!/usr/bin/env node
import fs from 'node:fs';
import { loadBusConfig, readLiveSnippet } from './live-bus-lib.mjs';

try {
  try {
    fs.readFileSync(0, 'utf8');
  } catch {}
  const { busDir, freshnessSec, tailTurns } = loadBusConfig();
  const snippet = readLiveSnippet(busDir, freshnessSec, tailTurns);
  if (!snippet) process.exit(0);
  console.log(
    JSON.stringify({
      hookSpecificOutput: {
        hookEventName: 'UserPromptSubmit',
        additionalContext: snippet.text,
      },
    }),
  );
} catch {
  process.exit(0);
}
