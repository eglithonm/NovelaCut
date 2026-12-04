"""Estágio S3b: Segmentador Narrativo Sequencial via Programação Dinâmica Global (Anti-Parte-Órfã)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from core.config import SegmentationConfig
from core.exceptions import SegmentationError
from core.models import (
    BoundaryType,
    CutReason,
    MediaMetadata,
    ScenesData,
    SegmentRecord,
    SegmentsConstraints,
    SegmentsData,
    SpeakerTracksData,
    TranscriptData,
    WordTimestamp,
)

_STOPWORDS_PT = {
    "que", "de", "da", "do", "das", "dos", "e", "ou", "mas", "porque", "para", "pra",
    "com", "sem", "em", "no", "na", "nos", "nas", "se", "quando", "como", "por", "a",
    "o", "as", "os", "um", "uma", "uns", "umas", "ao", "aos", "pelo", "pela", "então",
}

_CLIFFHANGER_TERMS = {
    "mentira", "verdade", "segredo", "assassino", "morreu", "filho", "pai", "mãe",
    "traição", "nunca", "impossível", "espera", "para", "escuta", "você", "quem",
}


@dataclass(slots=True)
class _CutCandidatePoint:
    time_sec: float
    frame_idx: int
    score: float
    aligned_with_scene_cut: bool
    silence_gap_sec: float
    end_punctuation: str
    speaker_changed: bool
    cliffhanger_detected: bool


def _is_inside_any_word(t_sec: float, words: list[WordTimestamp], eps: float) -> bool:
    for w in words:
        if (w.start_sec + eps) < t_sec < (w.end_sec - eps):
            return True
    return False


def _speaker_at_time(
    t_sec: float,
    fps_float: float,
    speaker_tracks: SpeakerTracksData | None,
) -> str | None:
    if speaker_tracks is None:
        return None
    target_f = int(round(t_sec * fps_float))
    best_id: str | None = None
    best_dist = 10**9
    for st in speaker_tracks.scenes_tracking:
        for fas in st.frame_active_speaker:
            dist = abs(fas.frame_idx - target_f)
            if dist < best_dist:
                best_dist = dist
                best_id = fas.active_track_id
    return best_id


def _build_candidate_points(
    *,
    total_duration_sec: float,
    total_frames: int,
    fps_float: float,
    scenes: ScenesData,
    transcript: TranscriptData,
    speaker_tracks: SpeakerTracksData | None,
    cfg: SegmentationConfig,
) -> list[_CutCandidatePoint]:
    words = transcript.all_words()
    scene_cuts: list[tuple[float, BoundaryType]] = [
        (sc.end_sec, sc.boundary_out_type)
        for sc in scenes.scenes[:-1]
    ]

    raw_times: set[float] = {0.0, total_duration_sec}

    # 1. Gaps entre palavras
    for idx in range(len(words) - 1):
        w_cur = words[idx]
        w_nxt = words[idx + 1]
        gap = max(0.0, w_nxt.start_sec - w_cur.end_sec)
        t_mid = w_cur.end_sec + (gap * 0.5)
        if 0.5 < t_mid < total_duration_sec - 0.5:
            raw_times.add(round(t_mid, 3))
    if words:
        t_after_last = min(total_duration_sec - 0.1, words[-1].end_sec + 0.05)
        if t_after_last > 0.5:
            raw_times.add(round(t_after_last, 3))

    # 2. Cortes de cena fora de palavras
    for sc_t, _ in scene_cuts:
        if 0.5 < sc_t < total_duration_sec - 0.5 and not _is_inside_any_word(sc_t, words, cfg.word_guard_epsilon_sec):
            raw_times.add(round(sc_t, 3))

    # 3. Grade auxiliar em blocos silenciosos longos (> silent_block_threshold_sec)
    speech_spans = [(w.start_sec, w.end_sec) for w in words]
    silent_spans: list[tuple[float, float]] = []
    cursor = 0.0
    for s, e in speech_spans:
        if s - cursor >= cfg.silent_block_threshold_sec:
            silent_spans.append((cursor, s))
        cursor = max(cursor, e)
    if total_duration_sec - cursor >= cfg.silent_block_threshold_sec:
        silent_spans.append((cursor, total_duration_sec))

    for s_a, s_b in silent_spans:
        t = s_a + cfg.silent_block_grid_sec
        while t < s_b - cfg.silent_block_grid_sec:
            raw_times.add(round(t, 3))
            t += cfg.silent_block_grid_sec

    sorted_times = sorted(raw_times)
    # Deduplica pontos muito próximos (< 0.15s) preservando 0.0 e total_duration_sec
    dedup_times: list[float] = []
    for t in sorted_times:
        if not dedup_times or t == total_duration_sec or (t - dedup_times[-1]) >= 0.15:
            dedup_times.append(t)
    if dedup_times[-1] != total_duration_sec:
        dedup_times[-1] = total_duration_sec

    utt_by_end: list[tuple[float, str, bool, float]] = [
        (u.end_sec, u.end_punctuation, u.pitch_rise_end, u.rms_energy_db)
        for u in transcript.utterances
    ]

    candidates: list[_CutCandidatePoint] = []
    for t in dedup_times:
        frame_idx = 0 if t <= 0.0 else (total_frames - 1 if t >= total_duration_sec else max(1, min(total_frames - 2, int(round(t * fps_float)))))
        if t <= 0.0 or t >= total_duration_sec:
            candidates.append(
                _CutCandidatePoint(
                    time_sec=t,
                    frame_idx=frame_idx,
                    score=100.0,
                    aligned_with_scene_cut=True,
                    silence_gap_sec=0.0,
                    end_punctuation="",
                    speaker_changed=False,
                    cliffhanger_detected=False,
                )
            )
            continue

        # Afinidade com corte de cena
        scene_score = 0.0
        aligned_scene = False
        for sc_t, btype in scene_cuts:
            tol = cfg.fade_tolerance_sec if btype in {BoundaryType.FADE_TO_BLACK, BoundaryType.FADE_FROM_BLACK} else cfg.scene_tolerance_sec
            dist = abs(sc_t - t)
            if dist <= tol:
                aligned_scene = True
                mult = 1.0 if btype != BoundaryType.CROSS_DISSOLVE else 0.75
                scene_score = max(scene_score, cfg.w_scene * mult * (1.0 - (dist / max(tol, 1e-3)) * 0.3))

        # Palavras imediatamente antes e depois
        prev_w: WordTimestamp | None = None
        next_w: WordTimestamp | None = None
        for w in words:
            if w.end_sec <= t + cfg.word_guard_epsilon_sec:
                prev_w = w
            elif next_w is None and w.start_sec >= t - cfg.word_guard_epsilon_sec:
                next_w = w
                break

        silence_gap = 0.0
        if prev_w and next_w:
            silence_gap = max(0.0, next_w.start_sec - prev_w.end_sec)
        elif prev_w and not next_w:
            silence_gap = max(0.0, total_duration_sec - prev_w.end_sec)
        elif not prev_w and next_w:
            silence_gap = max(0.0, next_w.start_sec)
        else:
            silence_gap = 1.5

        silence_score = cfg.w_silence * min(1.0, silence_gap / 1.2)

        # Pontuação e fim de cláusula
        end_punct = ""
        cliffhanger = False
        punct_score = 0.0
        clause_pen = 0.0

        for u_end, u_punct, u_pitch, u_rms in utt_by_end:
            if abs(u_end - t) <= 0.35:
                end_punct = u_punct
                if u_punct in {"?", "!", "..."} or u_pitch or u_rms > -18.0:
                    cliffhanger = True
                break

        if not end_punct and prev_w is not None:
            w_txt = prev_w.text.strip()
            if w_txt.endswith("..."):
                end_punct = "..."
            elif w_txt and w_txt[-1] in {".", "!", "?", ";", ","}:
                end_punct = w_txt[-1]

        if end_punct in {".", "!", "?", "..."}:
            punct_score = cfg.w_punct
        elif end_punct in {",", ";"}:
            punct_score = cfg.w_punct * 0.45
        elif prev_w is not None and next_w is not None and silence_gap < 0.35:
            clean_prev = prev_w.text.strip(".,!?;:\"'()").lower()
            if clean_prev in _STOPWORDS_PT:
                clause_pen = cfg.stopword_clause_penalty
            else:
                clause_pen = cfg.clause_penalty

        if prev_w is not None:
            clean_prev = prev_w.text.strip(".,!?;:\"'()").lower()
            if clean_prev in _CLIFFHANGER_TERMS and end_punct in {"?", "!", "..."}:
                cliffhanger = True

        # Troca de falante ativo
        spk_before = _speaker_at_time(max(0.0, t - 0.5), fps_float, speaker_tracks)
        spk_after = _speaker_at_time(min(total_duration_sec, t + 0.5), fps_float, speaker_tracks)
        speaker_changed = bool(spk_before and spk_after and spk_before != spk_after)
        speaker_score = cfg.w_speaker if speaker_changed else 0.0
        cliff_score = cfg.w_cliffhanger if cliffhanger else 0.0

        total_score = max(0.0, min(100.0, scene_score + silence_score + punct_score + speaker_score + cliff_score - clause_pen))
        candidates.append(
            _CutCandidatePoint(
                time_sec=t,
                frame_idx=frame_idx,
                score=round(total_score, 3),
                aligned_with_scene_cut=aligned_scene,
                silence_gap_sec=round(silence_gap, 3),
                end_punctuation=end_punct,
                speaker_changed=speaker_changed,
                cliffhanger_detected=cliffhanger,
            )
        )

    return candidates


def _snippet_for_interval(words: list[WordTimestamp], start_sec: float, end_sec: float) -> tuple[str, str]:
    in_seg = [w.text for w in words if w.start_sec >= start_sec - 0.02 and w.end_sec <= end_sec + 0.02]
    if not in_seg:
        return "", ""
    first = " ".join(in_seg[:8])
    last = " ".join(in_seg[-8:])
    return first, last


def _count_word_splits(cut_times: list[float], words: list[WordTimestamp], eps: float) -> int:
    violations = 0
    for ct in cut_times:
        if _is_inside_any_word(ct, words, eps):
            violations += 1
    return violations


def _build_segments_from_cuts(
    *,
    cut_points: list[_CutCandidatePoint],
    total_duration_sec: float,
    total_frames: int,
    fps_float: float,
    words: list[WordTimestamp],
    cfg: SegmentationConfig,
    dp_cost: float,
    warnings: list[str],
    manual_override: bool = False,
) -> SegmentsData:
    n_parts = len(cut_points) - 1
    pad = max(2, len(str(n_parts)))
    records: list[SegmentRecord] = []

    internal_times = [cp.time_sec for cp in cut_points[1:-1]]
    word_violations = _count_word_splits(internal_times, words, cfg.word_guard_epsilon_sec)

    prev_end_frame = -1
    for i in range(n_parts):
        c_start = cut_points[i]
        c_end = cut_points[i + 1]
        start_f = 0 if i == 0 else prev_end_frame + 1
        end_f = (total_frames - 1) if i == n_parts - 1 else max(start_f, min(total_frames - 2, c_end.frame_idx))
        prev_end_frame = end_f

        start_s = round(start_f / fps_float, 6)
        end_s = round((end_f + 1) / fps_float, 6)
        dur_s = round(max(1.0 / fps_float, end_s - start_s), 6)
        first_preview, last_preview = _snippet_for_interval(words, start_s, end_s)

        part_num = i + 1
        filename = f"{part_num:0{pad}d}_Parte_{part_num}_de_{n_parts}.mp4"
        records.append(
            SegmentRecord(
                part_index=part_num,
                total_parts=n_parts,
                start_frame=start_f,
                end_frame=end_f,
                start_sec=start_s,
                end_sec=end_s,
                duration_sec=dur_s,
                cut_reason=CutReason(
                    cut_score=c_end.score,
                    aligned_with_scene_cut=c_end.aligned_with_scene_cut,
                    silence_gap_sec=c_end.silence_gap_sec,
                    end_punctuation=c_end.end_punctuation,
                    speaker_changed=c_end.speaker_changed,
                    cliffhanger_detected=c_end.cliffhanger_detected,
                    manual_override=manual_override,
                    first_words_preview=first_preview,
                    last_words_preview=last_preview,
                ),
                output_filename=filename,
            )
        )

    return SegmentsData(
        total_duration_sec=round(total_duration_sec, 6),
        total_frames=total_frames,
        constraints=SegmentsConstraints(
            min_sec=cfg.min_part_sec,
            target_sec=cfg.target_part_sec,
            max_sec=cfg.max_part_sec,
        ),
        dp_total_cost=round(dp_cost, 4),
        coverage_verified=True,
        word_split_violations=word_violations,
        warnings=warnings,
        segments=records,
    )


def run_segmentation(
    *,
    metadata: MediaMetadata,
    scenes: ScenesData,
    transcript: TranscriptData,
    speaker_tracks: SpeakerTracksData | None,
    cfg: SegmentationConfig,
    manual_cut_points_sec: list[float] | None = None,
    logger: logging.Logger | None = None,
) -> SegmentsData:
    """Executa particionamento global 100% contínuo (60s-120s) via Programação Dinâmica anti-órfã."""
    work = metadata.sanitization.work_video
    total_dur = work.duration_sec
    total_frames = work.total_frames
    fps = work.fps_float
    words = transcript.all_words()
    warnings: list[str] = []

    # Caso especial 1: pontos manuais fornecidos pelo usuário
    if manual_cut_points_sec:
        valid_cuts = sorted(t for t in manual_cut_points_sec if 1.0 < t < total_dur - 1.0)
        snapped: list[_CutCandidatePoint] = [
            _CutCandidatePoint(0.0, 0, 100.0, True, 0.0, "", False, False)
        ]
        for t in valid_cuts:
            f_idx = max(1, min(total_frames - 2, int(round(t * fps))))
            snapped.append(_CutCandidatePoint(t, f_idx, 100.0, False, 0.0, "", False, False))
        snapped.append(_CutCandidatePoint(total_dur, total_frames - 1, 100.0, True, 0.0, "", False, False))
        return _build_segments_from_cuts(
            cut_points=snapped,
            total_duration_sec=total_dur,
            total_frames=total_frames,
            fps_float=fps,
            words=words,
            cfg=cfg,
            dp_cost=0.0,
            warnings=warnings,
            manual_override=True,
        )

    # Caso especial 2: vídeo inteiro já cabe em 1 parte (<= max_part_sec)
    if total_dur <= cfg.max_part_sec:
        if total_dur < cfg.min_part_sec:
            warnings.append(
                f"Vídeo curto ({total_dur:.1f}s < {cfg.min_part_sec:.0f}s): mantido como parte única 1/1."
            )
        endpoints = [
            _CutCandidatePoint(0.0, 0, 100.0, True, 0.0, "", False, False),
            _CutCandidatePoint(total_dur, total_frames - 1, 100.0, True, 0.0, "", False, False),
        ]
        return _build_segments_from_cuts(
            cut_points=endpoints,
            total_duration_sec=total_dur,
            total_frames=total_frames,
            fps_float=fps,
            words=words,
            cfg=cfg,
            dp_cost=0.0,
            warnings=warnings,
        )

    candidates = _build_candidate_points(
        total_duration_sec=total_dur,
        total_frames=total_frames,
        fps_float=fps,
        scenes=scenes,
        transcript=transcript,
        speaker_tracks=speaker_tracks,
        cfg=cfg,
    )
    m = len(candidates)
    if m < 2:
        raise SegmentationError("Candidatos insuficientes para segmentação.", stage="s3b_segmenter")

    k_min = max(1, math.ceil(total_dur / cfg.max_part_sec))
    k_max = max(k_min, math.floor(total_dur / cfg.min_part_sec))
    if k_max < k_min:
        k_max = k_min

    best_overall_cost = float("inf")
    best_path_indices: list[int] | None = None

    def _solve_for_k(k_parts: int, min_sec: float, max_sec: float) -> tuple[float, list[int] | None]:
        d_ideal = total_dur / k_parts
        inf = float("inf")
        dp = [[inf] * m for _ in range(k_parts + 1)]
        parent = [[-1] * m for _ in range(k_parts + 1)]
        dp[0][0] = 0.0

        for p in range(1, k_parts + 1):
            for j in range(1, m):
                if p == k_parts and j != m - 1:
                    continue
                if p < k_parts and j == m - 1:
                    continue
                t_j = candidates[j].time_sec
                cut_penalty = 0.0 if j == m - 1 else (100.0 - candidates[j].score)

                for i in range(j - 1, -1, -1):
                    if dp[p - 1][i] == inf:
                        continue
                    dur = t_j - candidates[i].time_sec
                    if dur < min_sec:
                        continue
                    if dur > max_sec:
                        break
                    bal_cost = cfg.alpha_balance * ((dur - d_ideal) / cfg.sigma_balance) ** 2
                    tgt_cost = cfg.beta_target * ((dur - cfg.target_part_sec) / cfg.sigma_target) ** 2
                    cand_cost = dp[p - 1][i] + cut_penalty + bal_cost + tgt_cost
                    if cand_cost < dp[p][j]:
                        dp[p][j] = cand_cost
                        parent[p][j] = i

        total_cost = dp[k_parts][m - 1]
        if total_cost == inf:
            return inf, None

        reg_cost = total_cost + cfg.lambda_part_count_reg * k_parts * 10.0
        idxs: list[int] = [m - 1]
        cur = m - 1
        for p in range(k_parts, 0, -1):
            prev = parent[p][cur]
            if prev < 0:
                return inf, None
            idxs.append(prev)
            cur = prev
        idxs.reverse()
        return reg_cost, idxs

    for k in range(k_min, k_max + 1):
        cost, path = _solve_for_k(k, cfg.min_part_sec, cfg.max_part_sec)
        if path is not None and cost < best_overall_cost:
            best_overall_cost = cost
            best_path_indices = path

    # Fallback progressivo caso fala contínua extrema impeça corte exato na janela estrita
    if best_path_indices is None:
        relax_min = max(30.0, cfg.min_part_sec - 10.0)
        relax_max = cfg.max_part_sec + 10.0
        warnings.append(
            f"Janela relaxada para [{relax_min:.0f}s, {relax_max:.0f}s] para evitar corte no meio de fala."
        )
        for k in range(max(1, k_min - 1), k_max + 2):
            cost, path = _solve_for_k(k, relax_min, relax_max)
            if path is not None and cost < best_overall_cost:
                best_overall_cost = cost
                best_path_indices = path

    # Último fallback determinístico: partição balanceada respeitando gaps entre palavras
    if best_path_indices is None:
        k_fallback = max(1, round(total_dur / cfg.target_part_sec))
        d_step = total_dur / k_fallback
        chosen = [0]
        for step in range(1, k_fallback):
            target_t = step * d_step
            best_idx = min(
                range(chosen[-1] + 1, m - 1),
                key=lambda idx: abs(candidates[idx].time_sec - target_t),
                default=m - 1,
            )
            if best_idx < m - 1 and best_idx > chosen[-1]:
                chosen.append(best_idx)
        chosen.append(m - 1)
        best_path_indices = chosen
        best_overall_cost = 999.0
        warnings.append("Fallback balanceado aplicado por ausência de candidatos dentro da janela rígida.")

    chosen_points = [candidates[i] for i in best_path_indices]
    result = _build_segments_from_cuts(
        cut_points=chosen_points,
        total_duration_sec=total_dur,
        total_frames=total_frames,
        fps_float=fps,
        words=words,
        cfg=cfg,
        dp_cost=best_overall_cost,
        warnings=warnings,
    )
    if logger:
        durs = [round(s.duration_sec, 1) for s in result.segments]
        logger.info(
            "Segmentação DP concluída: %d partes %s (word_split_violations=%d, cost=%.2f).",
            len(result.segments),
            durs,
            result.word_split_violations,
            result.dp_total_cost,
        )
    return result
