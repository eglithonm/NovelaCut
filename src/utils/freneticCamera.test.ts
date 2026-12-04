import assert from 'node:assert/strict';
import test from 'node:test';

import {
  DEFAULT_FRENETIC_CAMERA_SETTINGS,
  SEQUENCE_BADGE_DURATION_SEC,
  SEQUENCE_BADGE_LEFT_PCT,
  SEQUENCE_BADGE_TOP_PCT,
  computeFreneticViewportFrame,
  computeSequenceBadgeOpacity,
  evaluateFreneticMotion,
} from './freneticCamera';

test('frenetic camera hits ~80% face zoom, abrupt pull-backs, and continuous L/R + U/D motion', () => {
  const faceWidthIn16_9 = 0.095; // ~182px em 1920x1080 -> 80% da tela 9:16 pede cropWidthRatio ~0.119 (zoom ~2.66x)
  const zooms: number[] = [];
  const xs: number[] = [];
  const ys: number[] = [];

  for (let i = 0; i < 240; i++) {
    const t = i / 30;
    const frame = computeFreneticViewportFrame({
      tSec: t,
      anchorXRatio: 0.30,
      anchorYRatio: 0.34,
      faceWidthRatioIn16_9: faceWidthIn16_9,
      settings: DEFAULT_FRENETIC_CAMERA_SETTINGS,
    });
    zooms.push(frame.zoom);
    xs.push(frame.centerXRatio);
    ys.push(frame.centerYRatio);

    // Frame crop nunca ultrapassa limites [0, 1]
    assert.ok(frame.leftRatio >= -1e-6 && frame.leftRatio + frame.cropWidthRatio <= 1 + 1e-6);
    assert.ok(frame.topRatio >= -1e-6 && frame.topRatio + frame.cropHeightRatio <= 1 + 1e-6);
  }

  // Confirma close-up agressivo (~80% rosto) e recuo brusco
  assert.ok(Math.max(...zooms) >= 2.5, `Expected close-up zoom >= 2.5x, got ${Math.max(...zooms)}`);
  assert.ok(Math.min(...zooms) <= 1.2, `Expected wide pull-back <= 1.2x, got ${Math.min(...zooms)}`);
  // Confirma movimento constante horizontal e vertical
  assert.ok(Math.max(...xs) - Math.min(...xs) > 0.04);
  assert.ok(Math.max(...ys) - Math.min(...ys) > 0.08);
});

test('frenetic motion never sits completely static across consecutive frames', () => {
  let movingPairs = 0;
  const totalPairs = 120;
  let prev = evaluateFreneticMotion(0, 0.10);

  for (let i = 1; i <= totalPairs; i++) {
    const cur = evaluateFreneticMotion(i / 30, 0.10);
    const delta =
      Math.abs(cur.zoom - prev.zoom) +
      Math.abs(cur.panXNorm - prev.panXNorm) +
      Math.abs(cur.panYNorm - prev.panYNorm);
    if (delta > 0.001) movingPairs += 1;
    prev = cur;
  }

  assert.equal(movingPairs, totalPairs, 'Camera must be 100% in motion across all frames');
});

test('sequence badge constants match proportionally centered position and strict 5s duration', () => {
  assert.equal(SEQUENCE_BADGE_DURATION_SEC, 5.0);
  assert.equal(SEQUENCE_BADGE_LEFT_PCT, 14.5);
  assert.equal(SEQUENCE_BADGE_TOP_PCT, 19.5);

  assert.equal(computeSequenceBadgeOpacity(0.0, 90), 0);
  assert.ok(computeSequenceBadgeOpacity(0.5, 90) > 0.9);
  assert.ok(computeSequenceBadgeOpacity(4.5, 90) > 0.9);
  assert.ok(computeSequenceBadgeOpacity(4.9, 90) > 0);
  assert.equal(computeSequenceBadgeOpacity(5.0, 90), 0);
  assert.equal(computeSequenceBadgeOpacity(15.0, 90), 0);
});
