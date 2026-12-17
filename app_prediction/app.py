"""
Gradio web app for AI personality detection (AIVIEW).

Upload an interview video and get the Big Five (OCEAN) personality scores
predicted by the BiLSTM models in ../models (audio + visual, late-fused).

Run:
    python app.py
"""

import os

import gradio as gr

from personality_detector import (
    OCEAN,
    SIMILARITY_MODE,
    TOP_N,
    PersonalityPredictor,
    get_vggish,
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(APP_DIR)
DATASETS_DIR = os.path.join(PROJECT_ROOT, "datasets")
FIRST_IMPRESSIONS_DIR = os.path.join(DATASETS_DIR, "first-impressions")
PROFILE_PATH = os.path.join(DATASETS_DIR, "Profile_Weighed_n=50.xlsx")
ANNOTATION_PATH = os.path.join(
    FIRST_IMPRESSIONS_DIR,
    "annotations",
    "train-annotation",
    "annotation_training.pkl",
)

MODEL_DIR = os.environ.get(
    "APP_MODEL_DIR",
    os.path.join(PROJECT_ROOT, "models", "2026-12-10_15-06"),
)
AUDIO_MODEL_PATH = os.environ.get(
    "APP_AUDIO_MODEL_PATH", os.path.join(MODEL_DIR, "bilstm_audio_tf.keras")
)
VISUAL_MODEL_PATH = os.environ.get(
    "APP_VISUAL_MODEL_PATH", os.path.join(MODEL_DIR, "bilstm_visual_tf.keras")
)
FUSION_WEIGHTS_PATH = os.environ.get(
    "APP_FUSION_WEIGHTS_PATH", os.path.join(MODEL_DIR, "fusion_weights.json")
)
USE_FUSION_WEIGHTS = os.environ.get("APP_USE_FUSION_WEIGHTS", "0").lower() in {
    "1",
    "true",
    "yes",
}

FALLBACK_STATS = {
    "neuroticism": {"mean": 0.5202864583333333, "std": 0.15353347248058757},
    "extraversion": {"mean": 0.4761464174454829, "std": 0.15228452985134602},
    "openness": {"mean": 0.5662814814814815, "std": 0.14697755975897248},
    "agreeableness": {"mean": 0.5481813186813186, "std": 0.13637365282783034},
    "conscientiousness": {"mean": 0.5227313915857604, "std": 0.15520650375390665},
}

_PROFILES = None
_STATS = None
_PREDICTOR = None

TRAIT_DESC = {
    "extraversion": "Outgoing, energetic, assertive",
    "agreeableness": "Cooperative, compassionate, trusting",
    "conscientiousness": "Organized, disciplined, dependable",
    "neuroticism": "Emotional sensitivity to stress",
    "openness": "Curious, imaginative, open-minded",
}


def _level(score):
    if score >= 0.6:
        return "High", "green"
    if score <= 0.4:
        return "Low", "red"
    return "Moderate", "orange"


def _bars_perc(scores):
    html = '<div style="display:flex;flex-direction:column;gap:6px;width:100%">'
    for t in OCEAN:
        v = scores[t] * 100
        level, color = _level(scores[t])
        html += (
            f'<div><div style="display:flex;justify-content:space-between;font-size:13px">'
            f'<span><b>{t}</b> &mdash; {TRAIT_DESC[t]}</span>'
            f'<span>{v:.1f}% &middot; <span style="color:{color}">{level}</span></span></div>'
            f'<div style="background:#e5e7eb;border-radius:4px;height:12px">'
            f'<div style="width:{v:.1f}%;background:{color};height:12px;border-radius:4px"></div>'
            f'</div></div>'
        )
    return html + "</div>"


def get_app_predictor():
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = PersonalityPredictor(
            audio_model_path=AUDIO_MODEL_PATH,
            visual_model_path=VISUAL_MODEL_PATH,
            fusion_weights_path=FUSION_WEIGHTS_PATH,
            use_fusion_weights=USE_FUSION_WEIGHTS,
        )
    return _PREDICTOR


def _load_reference():
    global _PROFILES, _STATS
    if _PROFILES is None:
        _PROFILES = PersonalityPredictor.load_occupation_profiles(PROFILE_PATH)
        try:
            _STATS, _ = PersonalityPredictor.load_training_stats(ANNOTATION_PATH)
        except Exception:
            _STATS = {trait: dict(values) for trait, values in FALLBACK_STATS.items()}
    return _PROFILES, _STATS


def render_jobs(top):
    rows = ""
    for _, row in top.iterrows():
        sim = row["similarity_centered"]
        pct = max(0.0, min(sim * 100, 100.0))
        rows += (
            f"<tr>"
            f"<td style='padding:6px 8px'>{int(row['rank'])}</td>"
            f"<td style='padding:6px 8px'>{row['ISCO_4d_name']}</td>"
            f"<td style='padding:6px 8px;min-width:180px'>"
            f"<div style='display:flex;align-items:center;gap:8px'>"
            f"<div style='background:#e5e7eb;border-radius:4px;height:10px;flex:1'>"
            f"<div style='width:{pct:.1f}%;background:#2563eb;height:10px;border-radius:4px'></div>"
            f"</div>"
            f"<span style='font-size:12px;white-space:nowrap'>{sim * 100:.1f}%</span>"
            f"</div></td>"
            f"<td style='padding:6px 8px'>{int(row['N'])}</td>"
            f"</tr>"
        )
    return (
        '<div style="max-width:900px;margin:12px auto 0 auto;font-family:sans-serif">'
        "<h3 style='margin:8px 0'>Top Job Recommendations</h3>"
        "<p style='font-size:12px;color:#6b7280;margin:4px 0 8px 0'>"
        "Based on centered cosine similarity between your OCEAN T-scores and 263 occupation profiles (ISCO-08). "
        "Informational only, not a recruitment decision.</p>"
        "<table style='border-collapse:collapse;width:100%;text-align:left'>"
        "<tr style='border-bottom:1px solid #d1d5db'>"
        "<th style='padding:6px 8px'>Rank</th>"
        "<th style='padding:6px 8px'>Occupation (ISCO-08)</th>"
        "<th style='padding:6px 8px'>Match</th>"
        "<th style='padding:6px 8px'>N</th>"
        "</tr>"
        + rows
        + "</table></div>"
    )


def render_table(result):
    def row(mod, title):
        cells = "".join(f"<td>{result[mod][t] * 100:.1f}%</td>" for t in OCEAN)
        return f"<tr><td><b>{title}</b></td>{cells}</tr>"

    head = "".join(f"<th>{t}</th>" for t in OCEAN)
    return (
        '<div style="max-width:900px;margin:0 auto;font-family:sans-serif">'
        '<table style="border-collapse:collapse;width:100%;text-align:center">'
        f"<tr><th>Source</th>{head}</tr>"
        + row("audio", "Audio model")
        + row("visual", "Visual model")
        + row("fused", "Fused (avg)")
        + "</table>"
        '<div style="margin-top:16px">'
        + _bars_perc(result["fused"])
        + "</div></div>"
    )


def detect(video_path):
    if video_path is None:
        raise gr.Error("Please upload a video file first.")
    try:
        result = get_app_predictor().predict(video_path)
    except ValueError as exc:
        raise gr.Error(str(exc))
    profiles, stats = _load_reference()
    top, _, _ = PersonalityPredictor.recommend_jobs(
        result["fused"], profiles, stats, top_n=TOP_N, mode=SIMILARITY_MODE
    )
    return render_table(result), result["fused"], render_jobs(top)


with gr.Blocks(title="AIVIEW - Personality Detection") as demo:
    gr.Markdown(
        "# AIView - Personality Detection (Big Five / OCEAN)\n"
        "Upload a video of an interview and the BiLSTM models (audio + visual, "
        "late-fused) will estimate the five OCEAN personality traits and show top job recommendations."
    )
    with gr.Row():
        video = gr.Video(label="Interview video", sources=["upload"], format="mp4")
        with gr.Column():
            button = gr.Button("Detect Personality", variant="primary")
            gr.HTML(
                "<small><b>Note:</b> the first run downloads the VGGish and "
                "VGG-Face weights (~620 MB total). Visual analysis samples 30 "
                "frames, so detection may take a few seconds.</small>"
            )
    result_html = gr.HTML(label="Result")
    result_label = gr.Label(label="Fused OCEAN scores (0-1)")
    jobs_html = gr.HTML(label="Job recommendations")
    button.click(detect, inputs=video, outputs=[result_html, result_label, jobs_html])

def warmup():
    """Pre-load models, VGGish, and recommendation reference data."""
    predictor = get_app_predictor()
    get_vggish()
    _load_reference()
    return predictor


if __name__ == "__main__":
    warmup()
    demo.launch(server_name="predictor", server_port=7860)