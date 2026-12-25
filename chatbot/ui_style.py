"""Shared Gradio theme and CSS. Colours live in the theme so dark mode always works."""

import gradio as gr

_IVY = gr.themes.Color(
    c50="#eaf5f1", c100="#d0e9e1", c200="#a5d5c7", c300="#74bda9", c400="#4aa38c",
    c500="#2a8770", c600="#1c6f5b", c700="#175a4b", c800="#14483d", c900="#113a32",
    c950="#0a241f",
)
_SLATE = gr.themes.Color(
    c50="#f4f6f8", c100="#e9edf1", c200="#d8dfe6", c300="#bac5d0", c400="#93a1b0",
    c500="#6c7b8b", c600="#526070", c700="#3a4654", c800="#262f3a", c900="#1c232c",
    c950="#141a21",
)

THEME = gr.themes.Base(
    primary_hue=_IVY,
    secondary_hue=_IVY,
    neutral_hue=_SLATE,
    radius_size=gr.themes.sizes.radius_md,
    font=["Source Sans Pro", "Noto Sans", "Segoe UI", "system-ui", "sans-serif"],
).set(
    body_background_fill="*neutral_50",
    body_background_fill_dark="*neutral_950",
    body_text_color="*neutral_900",
    body_text_color_dark="*neutral_100",
    body_text_color_subdued="*neutral_600",
    body_text_color_subdued_dark="*neutral_300",
    background_fill_primary="white",
    background_fill_primary_dark="*neutral_900",
    background_fill_secondary="*neutral_50",
    background_fill_secondary_dark="*neutral_800",
    border_color_primary="*neutral_200",
    border_color_primary_dark="*neutral_700",
    color_accent_soft="*primary_50",
    color_accent_soft_dark="*primary_900",
    block_background_fill="*background_fill_primary",
    block_background_fill_dark="*background_fill_primary",
    panel_background_fill="*background_fill_primary",
    panel_background_fill_dark="*background_fill_primary",
    block_border_width="0px",
    block_border_width_dark="0px",
    block_shadow="none",
    block_shadow_dark="none",
    block_padding="0px",
    block_title_text_color="*neutral_700",
    block_title_text_color_dark="*neutral_200",
    block_title_text_weight="600",
    block_label_text_color="*neutral_700",
    block_label_text_color_dark="*neutral_200",
    input_background_fill="white",
    input_background_fill_dark="*neutral_800",
    input_border_color="*neutral_300",
    input_border_color_dark="*neutral_600",
    input_border_color_focus="*primary_500",
    input_border_color_focus_dark="*primary_400",
    input_border_width="1px",
    input_border_width_dark="1px",
    input_placeholder_color="*neutral_500",
    input_placeholder_color_dark="*neutral_400",
    input_shadow="none",
    input_shadow_dark="none",
    button_primary_background_fill="*primary_600",
    button_primary_background_fill_dark="*primary_600",
    button_primary_background_fill_hover="*primary_700",
    button_primary_background_fill_hover_dark="*primary_500",
    button_primary_text_color="white",
    button_primary_text_color_dark="white",
    button_secondary_background_fill="white",
    button_secondary_background_fill_dark="*neutral_800",
    button_secondary_background_fill_hover="*neutral_100",
    button_secondary_background_fill_hover_dark="*neutral_700",
    button_secondary_border_color="*neutral_300",
    button_secondary_border_color_dark="*neutral_600",
    button_secondary_text_color="*neutral_900",
    button_secondary_text_color_dark="*neutral_100",
)

CSS = """
:root { --highlight: #f2c230; --highlight-soft: #fff7d9; }
.dark { --highlight: #dcb13a; --highlight-soft: #2e2b1f; }
html { color-scheme: light; }
html:has(body.dark) { color-scheme: dark; }
html, body, gradio-app { background: var(--body-background-fill) !important; }
.gradio-container {
  width: 100% !important;
  max-width: 1080px !important;
  margin: 0 auto !important;
  padding: 0 24px !important;
}
.gradio-container main { width: 100%; max-width: none !important; padding: 12px 0 16px !important; }
footer { display: none !important; }
.gradio-container .form { background: transparent; border: 0; gap: 16px; overflow: visible; }

#topbar { align-items: center; flex-wrap: nowrap; gap: 16px; }
#brand { display: flex; align-items: center; gap: 10px; }
#brand b {
  display: grid; place-items: center;
  width: 32px; height: 32px; border-radius: 8px;
  background: var(--primary-600); color: #fff; font-size: 14px;
}
#brand h1 { margin: 0; font-size: 19px; font-weight: 700; color: var(--body-text-color); }
#account-bar { flex: 0 0 auto !important; width: auto !important; align-items: center; flex-wrap: nowrap; gap: 12px; }
#account-bar > * { flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; }
#profile-badge { display: flex; align-items: center; gap: 8px; white-space: nowrap; color: var(--body-text-color); }
#profile-badge .avatar {
  display: grid; place-items: center;
  width: 28px; height: 28px; border-radius: 50%;
  background: var(--color-accent-soft); color: var(--body-text-color);
  font-size: 13px; font-weight: 700;
}
#profile-badge .who { display: flex; flex-direction: column; line-height: 1.2; }
#profile-badge small { font-size: 12px; color: var(--body-text-color-subdued); }
#profile-badge b { font-size: 14px; font-weight: 600; }

.gradio-container button[role="tab"] { font-size: 15px; color: var(--body-text-color-subdued); }
.gradio-container button[role="tab"][aria-selected="true"] { color: var(--body-text-color); font-weight: 600; }

.card {
  padding: 24px !important; gap: 16px !important;
  background: var(--background-fill-primary);
  border: 1px solid var(--border-color-primary);
  border-radius: 12px;
}
.card textarea { border: 1px solid var(--input-border-color) !important; }
.gradio-container .block:has(> .label-wrap) {
  padding: 12px 16px !important; overflow: hidden !important;
  border: 1px solid var(--border-color-primary) !important; border-radius: 10px;
}
.card h2 { margin: 0; font-size: 20px; font-weight: 700; }

/* Gradio measures one-line boxes while their tab is hidden, which leaves them clipped. */
.gradio-container textarea[rows="1"] { field-sizing: content; height: auto !important; overflow: hidden !important; }
#notice textarea { min-height: 3.2em; padding: 0; background: transparent; border: 0 !important; color: var(--body-text-color-subdued); }
#library .wrap { gap: 8px; }
#library label { width: 100%; padding: 12px !important; }
#library { max-height: 380px; overflow: auto; }

#chat-view { max-width: 800px; width: 100%; margin: 0 auto; gap: 8px !important; }
#chat-view .block { background: transparent; }
#policy-chat .bubble-wrap { background: transparent; }
/* This built-in icon clears the screen but not the chat memory; use Clear chat. */
#policy-chat .top-panel { display: none; }
#policy-chat .placeholder-content { justify-content: center; gap: 28px; }
#policy-chat .placeholder { flex: 0 0 auto; height: auto; text-align: center; }
#policy-chat .placeholder h2 { font-size: 26px; font-weight: 700; }
#policy-chat .examples {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 10px; width: 100%; max-width: 620px; margin: 0 auto; padding: 0;
}
#policy-chat .example {
  width: 100%; min-width: 0; max-width: none; padding: 12px 14px; text-align: left;
  background: var(--background-fill-primary);
  border: 1px solid var(--border-color-primary); border-radius: 10px;
}
#policy-chat .example:hover, #policy-chat .example:focus-visible { border-color: var(--color-accent); }
#policy-chat .message { font-size: 16px; line-height: 1.55; }
#policy-chat .user.message { background: var(--color-accent-soft); border: 0; }
#policy-chat .bot.message { background: transparent; border: 0; box-shadow: none; }
#policy-chat blockquote {
  margin: 12px 0 4px; padding: 8px 12px;
  border-left: 4px solid var(--highlight); border-radius: 0 6px 6px 0;
  background: var(--highlight-soft); color: var(--body-text-color);
  font-size: 14px; font-style: normal; overflow-wrap: anywhere;
}
#policy-chat em { font-size: 13px; font-style: normal; color: var(--body-text-color-subdued); }
#chat-status { min-height: 20px; font-size: 14px; color: var(--body-text-color-subdued); }
#question { background: transparent !important; border-radius: 14px; overflow: visible !important; }
#question .input-container {
  align-items: flex-end; padding: 6px;
  background: var(--input-background-fill);
  border: 1px solid var(--input-border-color); border-radius: 14px;
}
#question .input-container:focus-within { border-color: var(--color-accent); }
#question textarea {
  padding: 8px 10px !important; font-size: 16px; max-height: 160px; overflow-y: auto !important;
  background: transparent; border: 0 !important; box-shadow: none !important;
}
#question .submit-button {
  position: static; flex: 0 0 40px; width: 40px; height: 40px; margin: 0; border-radius: 10px;
  background: var(--button-primary-background-fill); color: #fff;
}
#question .submit-button:hover { background: var(--button-primary-background-fill-hover); }
#chat-tools { align-items: center; justify-content: flex-start; gap: 16px; }
#chat-tools > :last-child { margin-left: auto; }
#chat-note em { font-size: 13px; font-style: normal; color: var(--body-text-color-subdued); }
#chat-tools > * { flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; }
#chat-model { width: 230px !important; }

@media (max-width: 640px) {
  .gradio-container { padding: 0 12px !important; }
  .card { padding: 16px !important; }
  #profile-badge .who { display: none; }
  #chat-tools { flex-wrap: wrap; }
  #policy-chat { height: calc(100dvh - 356px) !important; }
}
"""
