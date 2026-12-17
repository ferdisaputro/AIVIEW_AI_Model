import os

import gradio as gr

from core import i18n
from core import occupations as occupation_repo
from core.personality_detector import PersonalityPredictor
from core import config
from pages.auth.handlers import apply_role, do_login, do_logout
from pages.auth.ui import create as create_auth
from pages.auth.ui import wire as wire_auth
from pages.candidate.handlers import refresh_candidate_data
from pages.candidate.ui import create as create_candidate
from pages.candidate.ui import wire as wire_candidate
from pages.hr.batches.handlers import refresh_batch_detail, refresh_batches
from pages.hr.dashboard.handlers import refresh_dashboard
from pages.hr.positions.handlers import refresh_positions
from pages.hr.ui import create as create_hr
from pages.hr.ui import wire as wire_hr


def initialize():
    try:
        count = len(occupation_repo.list_occupations(limit=1000))
        if count == 0:
            rows = PersonalityPredictor.load_occupation_profiles(str(config.PROFILE_PATH))
            occupation_repo.seed_occupations(rows.to_dict("records"))
        occupations = occupation_repo.list_occupations(limit=1000)
    except Exception as exc:
        occupations = []
        print(f"occupation seed failed: {exc}")
    choices = [row["name"] for row in occupations]
    return (
        gr.update(choices=choices, value=choices[0] if choices else None),
        f"{len(choices)} occupations",
    )


def set_language(lang):
    return lang or "id"


def apply_language(lang, user):
    lang = lang or "id"
    role = (user or {}).get("role")
    intro = i18n.t(lang, "auth_hint")
    if role == "candidate":
        intro = i18n.t(lang, "login_ok", role=i18n.t(lang, "candidate"))
    elif role == "hr":
        intro = i18n.t(lang, "login_ok", role=i18n.t(lang, "hr"))
    return (
        gr.update(value=i18n.t(lang, "app_title")),
        gr.update(value=intro),
        gr.update(value=i18n.t(lang, "login")),
        gr.update(value=i18n.t(lang, "register")),
        gr.update(value=i18n.t(lang, "consent_title")),
        gr.update(value=i18n.t(lang, "consent_text")),
        gr.update(value=i18n.t(lang, "upload_title")),
        gr.update(value=i18n.t(lang, "videos_title")),
        gr.update(value=i18n.t(lang, "result_title")),
        gr.update(value=i18n.t(lang, "history_title")),
        gr.update(value=i18n.disclaimer(lang)),
        gr.update(value=i18n.t(lang, "dashboard")),
        gr.update(value=i18n.t(lang, "positions")),
        gr.update(value=i18n.t(lang, "batches")),
        gr.update(value=i18n.t(lang, "candidates")),
        gr.update(value=i18n.t(lang, "comparison")),
        gr.update(value=i18n.disclaimer(lang, True)),
    )


with gr.Blocks(title="AIView") as demo:
    user_state = gr.State(None)
    lang_state = gr.State("id")

    with gr.Row():
        app_title = gr.Markdown("### AIView")
        lang_select = gr.Dropdown(
            choices=i18n.LANGUAGE_CHOICES,
            value="id",
            label="Bahasa / Language",
            scale=1,
        )
        auth_status = gr.Markdown(i18n.t("id", "auth_hint"))
        logout_btn = gr.Button(i18n.t("id", "logout"), visible=False, scale=0)

    auth_ui = create_auth()
    candidate_ui = create_candidate()
    hr_ui = create_hr()

    wire_auth(auth_ui, lang_state, auth_status)
    wire_candidate(candidate_ui, user_state, lang_state)
    wire_hr(hr_ui, user_state, lang_state)

    lang_select.change(set_language, [lang_select], [lang_state]).then(
        apply_language,
        [lang_state, user_state],
        [
            app_title,
            auth_status,
            auth_ui["login_title"],
            auth_ui["register_title"],
            candidate_ui["consent_title"],
            candidate_ui["consent_text"],
            candidate_ui["upload_title"],
            candidate_ui["videos_title"],
            candidate_ui["result_title"],
            candidate_ui["history_title"],
            candidate_ui["disclaimer"],
            hr_ui["dashboard"]["title"],
            hr_ui["positions"]["title"],
            hr_ui["batches"]["title"],
            hr_ui["candidates"]["title"],
            hr_ui["compare"]["title"],
            hr_ui["candidates"]["disclaimer"],
        ],
    )

    auth_ui["login_btn"].click(
        do_login,
        [auth_ui["login_username"], auth_ui["login_password"], lang_state],
        [user_state, auth_status],
    ).then(
        apply_role,
        [user_state, lang_state],
        [auth_ui["column"], candidate_ui["column"], hr_ui["column"], logout_btn, candidate_ui["intro"], hr_ui["intro"]],
    ).then(
        refresh_candidate_data,
        [user_state, lang_state],
        [candidate_ui["video_select"], candidate_ui["videos"]],
    ).then(
        refresh_positions,
        [user_state, lang_state],
        [hr_ui["positions"]["table"], hr_ui["positions"]["selector"]],
    ).then(
        refresh_batches,
        [user_state, lang_state],
        [hr_ui["batches"]["batches"], hr_ui["batches"]["batch_select"]],
    ).then(
        refresh_batch_detail,
        [user_state, lang_state, hr_ui["batches"]["batch_select"]],
        [hr_ui["batches"]["progress"], hr_ui["batches"]["progress_plot"], hr_ui["batches"]["candidates"], hr_ui["batches"]["candidate_select"]],
    ).then(
        refresh_dashboard,
        [user_state, lang_state],
        [hr_ui["dashboard"]["dashboard"]],
    )

    logout_btn.click(do_logout, [], [user_state, auth_status]).then(
        apply_role,
        [user_state, lang_state],
        [auth_ui["column"], candidate_ui["column"], hr_ui["column"], logout_btn, candidate_ui["intro"], hr_ui["intro"]],
    )

    demo.load(initialize, [], [hr_ui["positions"]["occupation"], hr_ui["positions"]["msg"]]).then(
        apply_language,
        [lang_state, user_state],
        [
            app_title,
            auth_status,
            auth_ui["login_title"],
            auth_ui["register_title"],
            candidate_ui["consent_title"],
            candidate_ui["consent_text"],
            candidate_ui["upload_title"],
            candidate_ui["videos_title"],
            candidate_ui["result_title"],
            candidate_ui["history_title"],
            candidate_ui["disclaimer"],
            hr_ui["dashboard"]["title"],
            hr_ui["positions"]["title"],
            hr_ui["batches"]["title"],
            hr_ui["candidates"]["title"],
            hr_ui["compare"]["title"],
            hr_ui["candidates"]["disclaimer"],
        ],
    )

demo.queue()

if __name__ == "__main__":
    demo.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        # theme=gr.themes.Soft(),
        share=False,
        allowed_paths=[str(config.STORAGE_DIR)],
    )
