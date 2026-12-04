import type { DialogueCue, SpeechWord } from '../types/studio';

export const DEMO_EPISODE_TITLE = 'A Herdeira do Engenho — Cap. 42 (Cena da Mansão).mp4';
export const DEMO_EPISODE_DURATION_SEC = 375; // 6m15s (teste clássico anti-parte-órfã -> 4 partes equilibradas)

interface RawBeat {
  speaker: 'A' | 'B';
  text: string;
  durationSec: number;
  pauseAfterSec: number;
  isSceneCutAfter?: boolean;
  isCliffhanger?: boolean;
}

const SCRIPT_BEATS: RawBeat[] = [
  { speaker: 'A', text: 'Você realmente achou que eu nunca ia descobrir a verdade?', durationSec: 3.4, pauseAfterSec: 0.7 },
  { speaker: 'B', text: 'Helena, abaixa a voz! Os convidados ainda estão no salão.', durationSec: 3.5, pauseAfterSec: 0.6 },
  { speaker: 'A', text: 'Eu não me importo com ninguém lá embaixo, Eduardo.', durationSec: 3.2, pauseAfterSec: 0.8 },
  { speaker: 'A', text: 'Essas cartas ficaram trancadas no cofre por vinte anos.', durationSec: 3.6, pauseAfterSec: 0.9, isSceneCutAfter: true },
  { speaker: 'B', text: 'O seu pai pediu para queimar tudo antes de viajar.', durationSec: 3.3, pauseAfterSec: 0.7 },
  { speaker: 'A', text: 'Mentira! Ele assinou a escritura na frente do tabelião.', durationSec: 3.6, pauseAfterSec: 0.8 },
  { speaker: 'B', text: 'Escuta bem o que você está dizendo, Helena.', durationSec: 2.9, pauseAfterSec: 0.6 },
  { speaker: 'A', text: 'Quem trocou o testamento naquela madrugada foi você!', durationSec: 3.5, pauseAfterSec: 1.3, isSceneCutAfter: true, isCliffhanger: true },
  { speaker: 'B', text: 'Se você mostrar esse papel para a imprensa, tudo acaba.', durationSec: 3.7, pauseAfterSec: 0.7 },
  { speaker: 'A', text: 'Acaba para você, porque a fazenda sempre pertenceu à minha mãe.', durationSec: 3.9, pauseAfterSec: 0.8 },
  { speaker: 'B', text: 'Você não faz ideia de quem está por trás desse acordo.', durationSec: 3.4, pauseAfterSec: 0.9 },
  { speaker: 'A', text: 'Então me diz agora: quem mandou sabotar a colheita?', durationSec: 3.6, pauseAfterSec: 1.4, isSceneCutAfter: true, isCliffhanger: true },
];

function buildWords(text: string, startSec: number, endSec: number): SpeechWord[] {
  const tokens = text.split(/\s+/).filter(Boolean);
  if (tokens.length === 0) return [];
  const totalDur = Math.max(0.2, endSec - startSec);
  const weights = tokens.map((t) => Math.max(2, t.length));
  const totalWeight = weights.reduce((a, b) => a + b, 0);
  let cursor = startSec;
  return tokens.map((tok, idx) => {
    const wDur = (weights[idx] / totalWeight) * totalDur;
    const wStart = cursor;
    const wEnd = idx === tokens.length - 1 ? endSec : cursor + wDur;
    cursor = wEnd;
    return {
      text: tok,
      startSec: Number(wStart.toFixed(3)),
      endSec: Number(wEnd.toFixed(3)),
    };
  });
}

function getEndPunctuation(text: string): string {
  const s = text.trim();
  if (s.endsWith('...')) return '...';
  const last = s.slice(-1);
  return ['.', '!', '?', ';', ','].includes(last) ? last : '';
}

export function buildDemoDialogueCues(): DialogueCue[] {
  const cues: DialogueCue[] = [];
  let cursor = 0.8;
  let idx = 0;

  while (cursor < DEMO_EPISODE_DURATION_SEC - 4) {
    const beat = SCRIPT_BEATS[idx % SCRIPT_BEATS.length];
    const startSec = Number(cursor.toFixed(3));
    const endSec = Number(Math.min(DEMO_EPISODE_DURATION_SEC - 0.5, startSec + beat.durationSec).toFixed(3));
    const speakerXRatio = beat.speaker === 'A' ? 0.30 : 0.72;

    cues.push({
      id: `cue-${idx}`,
      startSec,
      endSec,
      speaker: beat.speaker,
      speakerName: beat.speaker === 'A' ? 'Helena' : 'Eduardo',
      speakerXRatio,
      speakerYRatio: 0.34,
      // No palco virtual 16:9 (1138x640), rosto tem largura ~104px -> ~0.092 da largura 16:9
      faceWidthRatio: 0.092,
      text: beat.text,
      endPunctuation: getEndPunctuation(beat.text),
      isSceneCutAfter: beat.isSceneCutAfter,
      isCliffhanger: beat.isCliffhanger,
      words: buildWords(beat.text, startSec, endSec),
    });

    cursor = endSec + beat.pauseAfterSec;
    idx += 1;
  }
  return cues;
}

export const DEMO_DIALOGUE_CUES: DialogueCue[] = buildDemoDialogueCues();

export function getActiveCueAtTime(cues: DialogueCue[], timeSec: number): DialogueCue | null {
  for (const cue of cues) {
    if (timeSec >= cue.startSec && timeSec <= cue.endSec) {
      return cue;
    }
  }
  return null;
}

export function getAutoSpeakerAnchorAtTime(
  cues: DialogueCue[],
  timeSec: number
): { xRatio: number; yRatio: number; faceWidthRatio: number | null } {
  if (cues.length === 0) {
    return {
      xRatio: 0.5,
      yRatio: 0.42,
      faceWidthRatio: null,
    };
  }
  for (let i = 0; i < cues.length; i++) {
    const cue = cues[i];
    if (timeSec >= cue.startSec && timeSec <= cue.endSec) {
      return {
        xRatio: cue.speakerXRatio,
        yRatio: cue.speakerYRatio,
        faceWidthRatio: cue.faceWidthRatio,
      };
    }
    if (i + 1 < cues.length && timeSec > cue.endSec && timeSec < cues[i + 1].startSec) {
      const next = cues[i + 1];
      const mid = (cue.endSec + next.startSec) * 0.5;
      const chosen = timeSec >= mid ? next : cue;
      return {
        xRatio: chosen.speakerXRatio,
        yRatio: chosen.speakerYRatio,
        faceWidthRatio: chosen.faceWidthRatio,
      };
    }
  }
  return {
    xRatio: cues[0].speakerXRatio,
    yRatio: cues[0].speakerYRatio,
    faceWidthRatio: cues[0].faceWidthRatio,
  };
}
