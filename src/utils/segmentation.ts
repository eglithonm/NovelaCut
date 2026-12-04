import type {
  DialogueCue,
  NarrativePart,
  SegmentationBounds,
  SegmentationResult,
} from '../types/studio';

interface CutCandidate {
  timeSec: number;
  score: number;
  alignedWithScene: boolean;
  cliffhanger: boolean;
  reasonLabel: string;
}

export function formatTime(seconds: number): string {
  const safe = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
  const mins = Math.floor(safe / 60);
  const secs = Math.floor(safe % 60);
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export function formatTimePrecise(seconds: number): string {
  const safe = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
  const mins = Math.floor(safe / 60);
  const secs = Math.floor(safe % 60);
  const tenths = Math.floor((safe - Math.floor(safe)) * 10);
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${tenths}`;
}

export function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function validateServerUrl(raw: string): { valid: boolean; normalized: string; error?: string } {
  const trimmed = raw.trim().replace(/\/+$/, '');
  if (!trimmed) {
    return { valid: false, normalized: '', error: 'Informe uma URL começando com http:// ou https://.' };
  }
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return { valid: false, normalized: '', error: 'Protocolo não permitido. Use apenas http:// ou https://.' };
    }
    return { valid: true, normalized: `${parsed.origin}${parsed.pathname}`.replace(/\/+$/, '') };
  } catch {
    return { valid: false, normalized: '', error: 'URL inválida. Exemplo: http://localhost:8000' };
  }
}

function isInsideWord(tSec: number, cues: DialogueCue[], eps = 0.015): boolean {
  for (const cue of cues) {
    for (const w of cue.words) {
      if (w.startSec + eps < tSec && tSec < w.endSec - eps) {
        return true;
      }
    }
  }
  return false;
}

function snippetsForInterval(cues: DialogueCue[], startSec: number, endSec: number): [string, string] {
  const matching = cues.filter((c) => c.endSec > startSec + 0.05 && c.startSec < endSec - 0.05);
  if (matching.length === 0) return ['', ''];
  return [matching[0].text, matching[matching.length - 1].text];
}

function buildPartsFromCutPoints(
  totalDurationSec: number,
  cutCandidates: CutCandidate[],
  cues: DialogueCue[],
  warnings: string[],
  manualOverride: boolean
): SegmentationResult {
  const nParts = cutCandidates.length - 1;
  const pad = Math.max(2, String(nParts).length);
  const parts: NarrativePart[] = [];
  let violations = 0;

  for (let i = 0; i < nParts; i++) {
    const start = cutCandidates[i];
    const end = cutCandidates[i + 1];
    const partNum = i + 1;
    const isLast = i === nParts - 1;

    if (!isLast && isInsideWord(end.timeSec, cues)) {
      violations += 1;
    }
    const [openingSnippet, closingSnippet] = snippetsForInterval(cues, start.timeSec, end.timeSec);
    const filename = `${String(partNum).padStart(pad, '0')}_Parte_${partNum}_de_${nParts}.mp4`;

    parts.push({
      partIndex: partNum,
      totalParts: nParts,
      startSec: Number(start.timeSec.toFixed(3)),
      endSec: Number(end.timeSec.toFixed(3)),
      durationSec: Number(Math.max(0.1, end.timeSec - start.timeSec).toFixed(3)),
      outputFilename: filename,
      cutScore: Math.round(end.score),
      cutReasonLabel: isLast ? 'Fim do episódio' : manualOverride ? 'Corte manual ajustado' : end.reasonLabel,
      alignedWithScene: end.alignedWithScene,
      cliffhanger: end.cliffhanger,
      manualOverride,
      openingSnippet,
      closingSnippet,
    });
  }

  return {
    totalDurationSec: Number(totalDurationSec.toFixed(3)),
    parts,
    cutPointsSec: cutCandidates.slice(1, -1).map((c) => Number(c.timeSec.toFixed(3))),
    warnings,
    coverageVerified:
      parts.length > 0 &&
      Math.abs(parts[0].startSec) < 0.01 &&
      Math.abs(parts[parts.length - 1].endSec - totalDurationSec) < 0.05,
    wordSplitViolations: violations,
  };
}

/**
 * Segmentador Narrativo Global via Programação Dinâmica 2D (Anti-Parte-Órfã).
 * Garante 100% de cobertura contínua sem lacunas, equilibrando todas as partes dentro de [minSec, maxSec].
 */
export function computeNarrativeSegmentation(
  totalDurationSec: number,
  bounds: SegmentationBounds = { minSec: 60, targetSec: 90, maxSec: 120 },
  cues: DialogueCue[] = [],
  manualCutPointsSec?: number[] | null
): SegmentationResult {
  const safeDuration = Math.max(1, totalDurationSec);
  const minSec = Math.max(15, Math.min(bounds.minSec, bounds.targetSec));
  const maxSec = Math.max(bounds.targetSec, bounds.maxSec);
  const targetSec = Math.max(minSec, Math.min(maxSec, bounds.targetSec));
  const warnings: string[] = [];

  if (manualCutPointsSec && manualCutPointsSec.length > 0) {
    const valid = Array.from(
      new Set(
        manualCutPointsSec
          .filter((t) => Number.isFinite(t) && t > 2 && t < safeDuration - 2)
          .map((t) => Number(t.toFixed(2)))
      )
    ).sort((a, b) => a - b);

    const pts: CutCandidate[] = [
      { timeSec: 0, score: 100, alignedWithScene: true, cliffhanger: false, reasonLabel: 'Início' },
      ...valid.map((t) => ({
        timeSec: t,
        score: 100,
        alignedWithScene: false,
        cliffhanger: false,
        reasonLabel: 'Corte manual',
      })),
      { timeSec: safeDuration, score: 100, alignedWithScene: true, cliffhanger: false, reasonLabel: 'Fim' },
    ];
    return buildPartsFromCutPoints(safeDuration, pts, cues, warnings, true);
  }

  if (safeDuration <= maxSec) {
    if (safeDuration < minSec) {
      warnings.push(`Vídeo abaixo de ${minSec}s: preservado como parte única (1/1).`);
    }
    return buildPartsFromCutPoints(
      safeDuration,
      [
        { timeSec: 0, score: 100, alignedWithScene: true, cliffhanger: false, reasonLabel: 'Início' },
        { timeSec: safeDuration, score: 100, alignedWithScene: true, cliffhanger: false, reasonLabel: 'Fim' },
      ],
      cues,
      warnings,
      false
    );
  }

  const rawCandidates: CutCandidate[] = [
    { timeSec: 0, score: 100, alignedWithScene: true, cliffhanger: false, reasonLabel: 'Início' },
  ];

  // 1. Candidatos naturais a partir das pausas entre falas / trocas de cena
  for (let i = 0; i < cues.length; i++) {
    const cur = cues[i];
    const nxt = cues[i + 1];
    const gap = nxt ? Math.max(0, nxt.startSec - cur.endSec) : Math.max(0, safeDuration - cur.endSec);
    const t = Number(Math.min(safeDuration - 0.5, cur.endSec + gap * 0.5).toFixed(3));
    if (t <= 2 || t >= safeDuration - 2) continue;

    const sceneBonus = cur.isSceneCutAfter ? 30 : 0;
    const silenceBonus = 22 * Math.min(1, gap / 1.2);
    const punctBonus = ['.', '!', '?', '...'].includes(cur.endPunctuation) ? 25 : 8;
    const speakerBonus = nxt && nxt.speaker !== cur.speaker ? 10 : 0;
    const cliffBonus = cur.isCliffhanger ? 13 : 0;
    const score = Math.min(100, sceneBonus + silenceBonus + punctBonus + speakerBonus + cliffBonus);

    const reasons: string[] = [];
    if (cur.isSceneCutAfter) reasons.push('Troca de cena');
    if (cur.isCliffhanger) reasons.push('Gancho dramático');
    if (gap >= 0.6) reasons.push(`Pausa ${gap.toFixed(1)}s`);
    if (reasons.length === 0) reasons.push('Fim de frase');

    rawCandidates.push({
      timeSec: t,
      score,
      alignedWithScene: Boolean(cur.isSceneCutAfter),
      cliffhanger: Boolean(cur.isCliffhanger),
      reasonLabel: reasons.join(' · '),
    });
  }

  // 2. Grade auxiliar determinística para vídeos locais sem transcrição carregada ainda
  const gridStep = cues.length === 0 ? 2.0 : 5.0;
  for (let t = gridStep; t < safeDuration - 2; t += gridStep) {
    if (!isInsideWord(t, cues)) {
      rawCandidates.push({
        timeSec: Number(t.toFixed(3)),
        score: cues.length === 0 ? 74 : 42,
        alignedWithScene: false,
        cliffhanger: false,
        reasonLabel: cues.length === 0 ? 'Equilíbrio sequencial' : 'Pausa neutra',
      });
    }
  }

  rawCandidates.push({
    timeSec: safeDuration,
    score: 100,
    alignedWithScene: true,
    cliffhanger: false,
    reasonLabel: 'Fim',
  });

  // Ordena e deduplica mantendo maior score dentro de 0.4s
  rawCandidates.sort((a, b) => a.timeSec - b.timeSec);
  const candidates: CutCandidate[] = [];
  for (const c of rawCandidates) {
    if (candidates.length === 0) {
      candidates.push(c);
      continue;
    }
    const prev = candidates[candidates.length - 1];
    if (c.timeSec === safeDuration) {
      if (prev.timeSec === safeDuration) {
        candidates[candidates.length - 1] = c;
      } else {
        candidates.push(c);
      }
    } else if (c.timeSec - prev.timeSec < 0.4) {
      if (c.score > prev.score && prev.timeSec > 0) {
        candidates[candidates.length - 1] = c;
      }
    } else {
      candidates.push(c);
    }
  }

  const m = candidates.length;
  const kMin = Math.max(1, Math.ceil(safeDuration / maxSec));
  const kMax = Math.max(kMin, Math.floor(safeDuration / minSec));

  const solveForK = (kParts: number, loSec: number, hiSec: number): { cost: number; path: number[] | null } => {
    const idealDur = safeDuration / kParts;
    const INF = Number.POSITIVE_INFINITY;
    const dp: number[][] = Array.from({ length: kParts + 1 }, () => Array(m).fill(INF));
    const parent: number[][] = Array.from({ length: kParts + 1 }, () => Array(m).fill(-1));
    dp[0][0] = 0;

    for (let p = 1; p <= kParts; p++) {
      for (let j = 1; j < m; j++) {
        if (p === kParts && j !== m - 1) continue;
        if (p < kParts && j === m - 1) continue;
        const tj = candidates[j].timeSec;
        const cutPenalty = j === m - 1 ? 0 : 100 - candidates[j].score;

        for (let i = j - 1; i >= 0; i--) {
          if (dp[p - 1][i] === INF) continue;
          const dur = tj - candidates[i].timeSec;
          if (dur < loSec) continue;
          if (dur > hiSec) break;
          const balCost = 40 * ((dur - idealDur) / 15) ** 2;
          const tgtCost = 15 * ((dur - targetSec) / 20) ** 2;
          const candCost = dp[p - 1][i] + cutPenalty + balCost + tgtCost;
          if (candCost < dp[p][j]) {
            dp[p][j] = candCost;
            parent[p][j] = i;
          }
        }
      }
    }

    if (dp[kParts][m - 1] === INF) {
      return { cost: INF, path: null };
    }
    const idxs: number[] = [m - 1];
    let cur = m - 1;
    for (let p = kParts; p >= 1; p--) {
      const prev = parent[p][cur];
      if (prev < 0) return { cost: INF, path: null };
      idxs.push(prev);
      cur = prev;
    }
    idxs.reverse();
    return { cost: dp[kParts][m - 1] + 2.5 * kParts, path: idxs };
  };

  let bestCost = Number.POSITIVE_INFINITY;
  let bestPath: number[] | null = null;

  for (let k = kMin; k <= kMax; k++) {
    const res = solveForK(k, minSec, maxSec);
    if (res.path && res.cost < bestCost) {
      bestCost = res.cost;
      bestPath = res.path;
    }
  }

  if (!bestPath) {
    const relaxMin = Math.max(20, minSec - 10);
    const relaxMax = maxSec + 10;
    warnings.push(`Janela relaxada para ${relaxMin}s–${relaxMax}s para preservar falas completas.`);
    for (let k = Math.max(1, kMin - 1); k <= kMax + 1; k++) {
      const res = solveForK(k, relaxMin, relaxMax);
      if (res.path && res.cost < bestCost) {
        bestCost = res.cost;
        bestPath = res.path;
      }
    }
  }

  if (!bestPath) {
    const kFb = Math.max(1, Math.round(safeDuration / targetSec));
    const step = safeDuration / kFb;
    bestPath = [0];
    for (let s = 1; s < kFb; s++) {
      const targetT = s * step;
      let bestI = bestPath[bestPath.length - 1] + 1;
      let bestDist = Number.POSITIVE_INFINITY;
      for (let idx = bestI; idx < m - 1; idx++) {
        const d = Math.abs(candidates[idx].timeSec - targetT);
        if (d < bestDist) {
          bestDist = d;
          bestI = idx;
        }
      }
      if (bestI < m - 1) bestPath.push(bestI);
    }
    bestPath.push(m - 1);
  }

  const chosen = bestPath.map((idx) => candidates[idx]);
  return buildPartsFromCutPoints(safeDuration, chosen, cues, warnings, false);
}

export function buildPlaylistManifestJson(
  sourceTitle: string,
  result: SegmentationResult
): string {
  const payload = {
    schema_version: '1.0',
    source_title: sourceTitle,
    generated_at: new Date().toISOString(),
    total_parts: result.parts.length,
    total_duration_sec: result.totalDurationSec,
    video_spec: {
      resolution: '1080x1920',
      aspect_ratio: '9:16',
      codec: 'h264',
      pix_fmt: 'yuv420p',
      audio_lufs_target: -14.0,
    },
    posting_sequence: result.parts.map((p) => ({
      order: p.partIndex,
      part_label: `Parte ${p.partIndex}/${p.totalParts}`,
      filename: p.outputFilename,
      start_sec: p.startSec,
      end_sec: p.endSec,
      duration_sec: p.durationSec,
      suggested_caption_prefix: `Parte ${p.partIndex}/${p.totalParts}`,
      opening_transcript_snippet: p.openingSnippet,
      closing_transcript_snippet: p.closingSnippet,
    })),
  };
  return JSON.stringify(payload, null, 2);
}
