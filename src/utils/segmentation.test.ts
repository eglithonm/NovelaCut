import assert from 'node:assert/strict';
import test from 'node:test';

import { DEMO_DIALOGUE_CUES, DEMO_EPISODE_DURATION_SEC } from './demoEpisode';
import {
  buildPlaylistManifestJson,
  computeNarrativeSegmentation,
  formatTime,
  validateServerUrl,
} from './segmentation';

test('anti-orphan DP segmentation splits 6m15s into balanced 60s-120s parts with 100% coverage', () => {
  const res = computeNarrativeSegmentation(
    DEMO_EPISODE_DURATION_SEC,
    { minSec: 60, targetSec: 90, maxSec: 120 },
    DEMO_DIALOGUE_CUES
  );

  assert.equal(res.coverageVerified, true);
  assert.equal(res.wordSplitViolations, 0);
  assert.ok(res.parts.length >= 4 && res.parts.length <= 5, `Expected 4-5 parts, got ${res.parts.length}`);

  let prevEnd = 0;
  for (const part of res.parts) {
    assert.ok(part.durationSec >= 60 && part.durationSec <= 120, `Part ${part.partIndex} out of bounds: ${part.durationSec}s`);
    assert.ok(Math.abs(part.startSec - prevEnd) < 0.01, 'Adjacent parts must be strictly continuous');
    prevEnd = part.endSec;
  }
  assert.ok(Math.abs(prevEnd - DEMO_EPISODE_DURATION_SEC) < 0.05);
  assert.equal(res.parts[0].outputFilename, `01_Parte_1_de_${res.parts.length}.mp4`);
});

test('short video (75s) stays as a single part 01_Parte_1_de_1.mp4', () => {
  const res = computeNarrativeSegmentation(75, { minSec: 60, targetSec: 90, maxSec: 120 }, []);
  assert.equal(res.parts.length, 1);
  assert.equal(res.parts[0].outputFilename, '01_Parte_1_de_1.mp4');
  assert.equal(res.coverageVerified, true);
});

test('manual cut overrides produce exact ordered parts', () => {
  const res = computeNarrativeSegmentation(
    240,
    { minSec: 60, targetSec: 90, maxSec: 120 },
    [],
    [82.5, 165.0]
  );
  assert.equal(res.parts.length, 3);
  assert.equal(res.parts[0].endSec, 82.5);
  assert.equal(res.parts[1].startSec, 82.5);
  assert.equal(res.parts[1].endSec, 165);
  assert.equal(res.parts[2].endSec, 240);
  assert.equal(res.parts[0].manualOverride, true);
});

test('validateServerUrl allows http/https and rejects javascript/data URLs', () => {
  assert.equal(validateServerUrl('http://localhost:8000/').normalized, 'http://localhost:8000');
  assert.equal(validateServerUrl('https://abc-xyz.trycloudflare.com').valid, true);
  assert.equal(validateServerUrl('javascript:alert(1)').valid, false);
  assert.equal(validateServerUrl('data:text/html,hi').valid, false);
  assert.equal(validateServerUrl('').valid, false);
});

test('buildPlaylistManifestJson emits valid ordered JSON manifest without continuity hook', () => {
  assert.equal(formatTime(125), '02:05');
  const seg = computeNarrativeSegmentation(180, { minSec: 60, targetSec: 90, maxSec: 120 }, []);
  const parsed = JSON.parse(buildPlaylistManifestJson('novela.mp4', seg));
  assert.equal(parsed.total_parts, seg.parts.length);
  assert.equal(parsed.posting_sequence[0].order, 1);
  assert.equal('has_continuity_hook' in parsed.posting_sequence[0], false);
});
