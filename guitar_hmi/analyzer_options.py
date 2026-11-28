"""Shared analyzer selection for the monitor, review tool and launcher."""
from pathlib import Path
from dataclasses import dataclass
from importlib import import_module
from typing import Any
import hashlib
from .records import Analyzer

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "string_model.pt"
CONTEXT_MODEL = ROOT / "models" / "experiments" / "context_notes.pt"
PLUCK_MODEL = ROOT / "models" / "experiments" / "pluck_cnn_v1.pt"
DEFAULT_ANALYZER = "cnn_plucks_v6"


@dataclass(frozen=True)
class AnalyzerPreset:
    label: str
    entrypoint: str
    checkpoints: tuple[Path, ...] = ()
    picking_only: bool = False
    continuous: bool = False
    experimental: bool = False
    metadata_profile: str | None = None
    runtime_name: str | None = None
    options: tuple[tuple[str, Any], ...] = ()
    recipe: str | None = None
    onset_threshold: float | None = None


CONTINUOUS_CHECKPOINTS = (PLUCK_MODEL, MODEL, CONTEXT_MODEL)
PRESETS = {
    "dsp": AnalyzerPreset("DSP baseline", "guitar_hmi.analysis:DspAnalyzer"),
    "cnn_plucks_v6": AnalyzerPreset(
        "Main: attack-aware pitch + peak selection (v6)",
        "experiments.attack_refinement.analyzer:AttackRefinementAnalyzer",
        CONTINUOUS_CHECKPOINTS, picking_only=True, continuous=True,
        metadata_profile="cnn_plucks_v4", runtime_name="Attack-aware pitch + peak selection (v6)",
        recipe="SELECTED_POLICY"),
    "cnn_plucks_v4": AnalyzerPreset(
        "Benchmark: pluck CNN + ringing cancellation (v4)",
        "experiments.context_decisions.phase:RingingCancellationAnalyzer",
        CONTINUOUS_CHECKPOINTS, picking_only=True, continuous=True,
        runtime_name="Pluck CNN + ringing cancellation (v4)"),
    "cnn_plucks_v5": AnalyzerPreset(
        "Experimental: sensitive pluck detection (v5)",
        "experiments.context_decisions.phase:RingingCancellationAnalyzer",
        CONTINUOUS_CHECKPOINTS, picking_only=True, continuous=True, experimental=True,
        metadata_profile="cnn_plucks_v4", runtime_name="EXPERIMENT: sensitive pluck detection (v5)",
        onset_threshold=.6),
    "trained": AnalyzerPreset(
        "Benchmark: original DSP pitch + trained string/chord models",
        "guitar_hmi.model_analyzer:ModelAnalyzer", (MODEL,)),
    "cnn_context": AnalyzerPreset(
        "Experimental: before/after-context rescue",
        "experiments.context_notes.analyzer:ContextFallbackAnalyzer", (CONTEXT_MODEL, MODEL),
        picking_only=True, experimental=True),
    "cnn_plucks": AnalyzerPreset(
        "Experimental: always-listening pluck CNN", "experiments.pluck_cnn.detector:make_analyzer",
        CONTINUOUS_CHECKPOINTS, picking_only=True, continuous=True, experimental=True,
        options=(("threshold", .7),)),
    "cnn_plucks_v2": AnalyzerPreset(
        "Experimental: pluck CNN + context decisions",
        "experiments.context_decisions.analyzer:SelectiveContextAnalyzer",
        CONTINUOUS_CHECKPOINTS, picking_only=True, continuous=True, experimental=True,
        options=(("refine_strings", True),)),
    "cnn_plucks_v3": AnalyzerPreset(
        "Experimental: pluck CNN + pitch agreement",
        "experiments.context_decisions.agreement:PitchAgreementAnalyzer",
        CONTINUOUS_CHECKPOINTS, picking_only=True, continuous=True, experimental=True),
}
# Compatibility views for existing launchers, CLI choices and benchmark reports.
ANALYZERS = {key: preset.label for key, preset in PRESETS.items()}
CONTINUOUS_ANALYZERS = frozenset(key for key, preset in PRESETS.items() if preset.continuous)
ADVANCED_ANALYZERS = frozenset(key for key, preset in PRESETS.items() if preset.experimental)
PICKING_ANALYZERS = frozenset(key for key, preset in PRESETS.items() if preset.picking_only)
# Migrate launcher preferences; retired names are not CLI aliases.
RETIRED_ANALYZERS = {"cnn": "cnn_context", "cnn_soft": "cnn_context",
                    "cnn_repluck": "cnn_context", "specialists": "trained"}


def describe_analyzer(analyzer: Analyzer, kind: str, model_path: str | Path | None = None,
                      chords: str = "auto") -> dict[str, Any]:
    """Record the actual preset and checkpoint identities for review/evaluation."""
    selected_kind = kind
    preset = PRESETS[kind]
    kind = preset.metadata_profile or kind
    paths = list(preset.checkpoints)
    if paths and model_path:
        paths[0] = Path(model_path)
    if kind == "trained" and analyzer.chords:
        from .model_analyzer import DEFAULT_CHORD_MODEL, DEFAULT_TEMPLATES
        paths.append(DEFAULT_CHORD_MODEL if analyzer.chords.label == "model" else DEFAULT_TEMPLATES)
    config = {key: getattr(analyzer, key) for key in
        ("min_attack_db", "min_rise_db", "local_repeat", "repeat_attacks") if hasattr(analyzer, key)}
    config["onset_delta_db"] = getattr(analyzer.onsets, "delta", None)
    if kind in CONTINUOUS_ANALYZERS:
        config["onset_confidence"] = analyzer.onsets.threshold
        config["detector_lookahead_s"] = analyzer.onsets.lookahead / analyzer.sr
        config["threshold_source"] = "conservative development experiment"
    if kind in ("cnn_plucks_v2", "cnn_plucks_v3", "cnn_plucks_v4"):
        config.update(decision_policy="selective-context-v1", context_min_score=analyzer.context_min_score,
                      context_min_rise_db=analyzer.context_min_rise_db, string_review=analyzer.refine_strings,
                      string_review_min_score=.8, string_background_subtraction=.8)
    if kind in ("cnn_plucks_v3", "cnn_plucks_v4"):
        from experiments.context_decisions.agreement import (SPECTRAL_WINDOW_S, SPECTRAL_OFFSET_S,
            SPECTRAL_SUBTRACTION, SPECTRAL_FFT, EARLY_FRAMES)
        config.update(decision_policy="spectral-context-agreement-v1", spectral_review=analyzer.use_agreement,
            agreement_context_min_score=analyzer.agreement_context_min_score,
            spectral_min_ratio=analyzer.spectral_min_ratio, spectral_window_s=SPECTRAL_WINDOW_S,
            spectral_offset_s=SPECTRAL_OFFSET_S, spectral_subtraction=SPECTRAL_SUBTRACTION,
            spectral_fft=SPECTRAL_FFT, early_string_review=analyzer.use_early_strings,
            early_string_frames=EARLY_FRAMES, early_string_raw_limit=analyzer.early_string_raw_limit,
            early_string_min_score=analyzer.early_string_min_score)
    if kind == "cnn_plucks_v4":
        from experiments.context_decisions import cancellation as phase
        config.update(decision_policy="ringing-cancellation-strings-v1",
            pitch_decision_policy="spectral-context-agreement-v1",
            phase_cancellation=dict(raw_limit=analyzer.phase_raw_limit,minimum_score=analyzer.phase_min_score,
                minimum_explained_pre_energy=analyzer.phase_min_explained,preserve_prior_string_corrections=True,
                history_s=.2,strength=1.,fit_window_s=phase.PRE_S,fft=phase.FFT,
                max_partials=phase.MAX_PARTIALS,max_frequency=phase.MAX_FREQUENCY,
                peak_floor=phase.PEAK_FLOOR,min_frequency_gap=phase.MIN_FREQUENCY_GAP,
                fit_stride=phase.FIT_STRIDE,fit_rcond=phase.FIT_RCOND,
                max_frequency_correction=phase.MAX_FREQUENCY_CORRECTION,max_decay_rate=phase.MAX_DECAY_RATE))
    if selected_kind == "cnn_plucks_v6":
        config.update(attack_policy="confidence-peaks-early-pitch-v1",
            peak_competition_s=analyzer.onsets.competition_samples/analyzer.sr,
            minimum_detector_separation_s=None if analyzer.onsets.centroid else analyzer.onsets.competition_samples/analyzer.sr,
            analysis_peak_min_separation_s=analyzer.onsets.competition_samples/analyzer.sr,
            onset_timestamp_policy='confidence-centroid' if analyzer.onsets.centroid else 'selected-peak',
            pitch_input_frames=analyzer.frames,pitch_feature_window_s=.16,
            pitch_normalization_window_s=.25,string_feature_window_s=.25,
            pitch_startup_full_window=analyzer.warm_pitch,
            weak_detector_max_score=.6,weak_candidate_min_rise_db=analyzer.weak_min_rise,
            preserve_validated_repeats=True,
            recipe=dict(threshold=analyzer.onsets.threshold,frames=analyzer.frames,
                pitch_only=analyzer.pitch_only,warm_pitch=analyzer.warm_pitch,
                peak_gap=analyzer.onsets.competition_samples/analyzer.sr,
                weak_min_rise=analyzer.weak_min_rise,context_gate=analyzer.context_gate,
                pitch_review=analyzer.pitch_review,spectral_s=analyzer.spectral_s,
                pitch_min_score=analyzer.pitch_min_score,low_phase=analyzer.low_phase,
                ambiguous_score=analyzer.ambiguous_score,time_centroid=analyzer.onsets.centroid,
                residual_pitch=analyzer.residual_pitch))
    return dict(kind=selected_kind, name=analyzer.name, mode=analyzer.mode, sample_rate=analyzer.sr,
                chords_requested=chords, configuration=config,
                model_files=[dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths])


def make_analyzer(kind: str, sr: int, model_path: str | Path | None = None,
                  chords: str = "auto") -> Analyzer:
    if kind in RETIRED_ANALYZERS:
        raise ValueError(f"Analyzer {kind} was retired; select {RETIRED_ANALYZERS[kind]} instead.")
    if kind not in PRESETS:
        raise ValueError(f"Unknown analyzer: {kind}")
    preset = PRESETS[kind]
    path = None
    if preset.checkpoints:
        path = Path(model_path) if model_path else preset.checkpoints[0]
    if path is not None and not path.exists():
        raise ValueError(f"No model at {path}. Select another model or train this one first.")
    if preset.picking_only:
        import torch
        torch.set_num_threads(4)
    module_name, attribute = preset.entrypoint.split(":")
    module = import_module(module_name)
    build = getattr(module, attribute)
    options = dict(getattr(module, preset.recipe)) if preset.recipe else dict(preset.options)
    if kind == "trained":
        from .model_analyzer import DEFAULT_CHORD_MODEL, DEFAULT_TEMPLATES
        if chords == "model" and not DEFAULT_CHORD_MODEL.exists():
            raise ValueError("No chord model; run Training/train_chords.py --save")
        if chords == "fit" and not DEFAULT_TEMPLATES.exists():
            raise ValueError("No chord templates; run Training/templates.py")
        options.update(templates_path=DEFAULT_TEMPLATES if chords in ("auto", "fit") else None,
                       chord_model_path=DEFAULT_CHORD_MODEL if chords in ("auto", "model") else None)
    analyzer = build(sr, path, **options) if preset.checkpoints else build(sr, **options)
    if preset.onset_threshold is not None:
        analyzer.onsets.threshold = preset.onset_threshold
    if preset.runtime_name:
        analyzer.name = preset.runtime_name
    return analyzer
