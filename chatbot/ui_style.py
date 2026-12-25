CSS = """
:root {
  --pd-background: #edf2ef;
  --pd-surface: #ffffff;
  --pd-surface-soft: #f7faf8;
  --pd-ink: #17231f;
  --pd-muted: #5c6d66;
  --pd-line: #d6e0db;
  --pd-accent: #0e5c4f;
  --pd-accent-strong: #0a443b;
  --pd-accent-soft: #e3f0eb;
  --pd-radius: 16px;
  --pd-serif: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, serif;
  --pd-sans: "Avenir Next", "Segoe UI", system-ui, -apple-system, sans-serif;
}
body {
  background: radial-gradient(circle at 12% 0%, #f5f8f6 0, var(--pd-background) 45%, #e8efeb 100%) !important;
  color: var(--pd-ink) !important;
}
.gradio-container {
  max-width: 1120px !important;
  width: 100% !important;
  margin: 0 auto !important;
  padding: 28px 28px 48px !important;
  font-family: var(--pd-sans) !important;
  color: var(--pd-ink) !important;
}
.gradio-container .main,
.gradio-container .fillable {
  width: 100% !important;
  max-width: none !important;
}
.gradio-container .wrap {
  width: 100% !important;
  max-width: none !important;
}
#topbar {
  width: 100% !important;
  display: flex !important;
  flex-wrap: nowrap !important;
  align-items: center !important;
  justify-content: space-between !important;
  gap: 24px !important;
  padding: 4px 0 18px !important;
  margin-bottom: 18px !important;
  border-bottom: 1px solid var(--pd-line) !important;
}
#topbar > div:first-child {
  flex: 1 1 auto !important;
  min-width: 0 !important;
}
#brand {
  display: flex;
  align-items: center;
  gap: 16px;
  margin: 0;
}
#brand b {
  width: 52px;
  height: 52px;
  border-radius: 16px;
  background: linear-gradient(145deg, #12695a, #0a4239);
  box-shadow: 0 8px 20px rgba(14, 92, 79, 0.18);
  color: #fff;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex: 0 0 52px;
  font-family: var(--pd-serif);
  font-size: 22px;
  letter-spacing: -0.5px;
}
#brand h1 {
  font-family: var(--pd-serif);
  font-size: 30px;
  font-weight: 600;
  letter-spacing: -0.4px;
  line-height: 1.05;
  margin: 0;
  color: var(--pd-ink);
}
#brand small {
  display: block;
  margin-bottom: 2px;
  font-size: 12px;
  letter-spacing: 0.02em;
  text-transform: none;
  color: var(--pd-muted);
}
#account-bar {
  flex: 0 0 auto !important;
  width: auto !important;
  max-width: fit-content !important;
  display: flex !important;
  flex-wrap: nowrap !important;
  align-items: center !important;
  justify-content: flex-end !important;
  gap: 10px !important;
}
#account-bar > div {
  flex: 0 0 auto !important;
  width: auto !important;
  max-width: none !important;
}
#profile-slot {
  flex: 0 0 auto !important;
  width: auto !important;
  max-width: none !important;
  min-width: 0 !important;
  padding: 0 !important;
  margin: 0 !important;
  background: transparent !important;
  border: 0 !important;
}
#profile-slot .prose,
#profile-slot > div {
  width: auto !important;
  max-width: none !important;
  margin: 0 !important;
  padding: 0 !important;
}
#profile-badge {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  width: auto !important;
  min-height: 42px;
  padding: 6px 14px 6px 6px;
  white-space: nowrap;
  border: 1px solid var(--pd-line);
  border-radius: 999px;
  background: var(--pd-surface);
  box-shadow: 0 1px 2px rgba(23, 35, 31, 0.04);
}
#profile-badge .avatar {
  width: 32px;
  height: 32px;
  flex: 0 0 32px;
  border-radius: 50%;
  background: linear-gradient(145deg, #12695a, #0a4239);
  color: #fff;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 13px;
  font-weight: 700;
}
#profile-badge .who {
  display: flex;
  flex-direction: column;
  gap: 1px;
  line-height: 1.1;
}
#profile-badge small {
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--pd-muted);
}
#profile-badge b {
  font-size: 13px;
  font-weight: 600;
  color: var(--pd-ink);
}
#logout-btn {
  width: auto !important;
  min-width: 88px !important;
  max-width: none !important;
  flex: 0 0 auto !important;
  border-radius: 999px !important;
  border: 1px solid var(--pd-line) !important;
  background: var(--pd-surface) !important;
  color: var(--pd-ink) !important;
  font-weight: 600 !important;
  box-shadow: none !important;
}
#logout-btn:hover {
  border-color: var(--pd-accent) !important;
  color: var(--pd-accent) !important;
}
.gradio-container .tab-nav,
.gradio-container [role="tablist"] {
  gap: 4px !important;
  border-bottom: 1px solid var(--pd-line) !important;
  margin-bottom: 20px !important;
}
.gradio-container .tab-nav button,
.gradio-container button[role="tab"] {
  font-family: var(--pd-sans) !important;
  font-size: 14px !important;
  font-weight: 600 !important;
  letter-spacing: 0 !important;
  color: var(--pd-muted) !important;
  padding: 12px 14px !important;
  margin: 0 !important;
  border-radius: 10px 10px 0 0 !important;
  border-bottom: 2px solid transparent !important;
}
.gradio-container .tab-nav button.selected,
.gradio-container button[role="tab"][aria-selected="true"] {
  color: var(--pd-accent) !important;
  background: var(--pd-accent-soft) !important;
  border-bottom-color: var(--pd-accent) !important;
}
.card {
  background: var(--pd-surface) !important;
  border: 1px solid var(--pd-line) !important;
  border-radius: var(--pd-radius) !important;
  padding: 26px !important;
  gap: 16px !important;
  box-shadow: 0 10px 30px rgba(23, 35, 31, 0.05) !important;
}
.gradio-container [data-testid="block-info"] {
  background: transparent !important;
  color: var(--pd-muted) !important;
  padding: 0 !important;
  font-size: 12px !important;
  font-weight: 650 !important;
  letter-spacing: 0.01em !important;
}
#chat-view h2,
.card > div > div > h2,
.card h2 {
  font-family: var(--pd-serif) !important;
  font-weight: 600 !important;
  letter-spacing: -0.2px !important;
  color: var(--pd-ink) !important;
}
#chat-view {
  gap: 12px !important;
  padding: 22px 26px !important;
}
#policy-chat {
  background: var(--pd-surface-soft) !important;
  border: 1px solid var(--pd-line) !important;
  border-radius: 14px !important;
}
#policy-chat .placeholder {
  color: var(--pd-muted) !important;
}
.gradio-container button.primary {
  background: var(--pd-accent) !important;
  border-color: var(--pd-accent) !important;
  color: #fff !important;
  font-weight: 600 !important;
}
.gradio-container button.primary:hover {
  background: var(--pd-accent-strong) !important;
}
.gradio-container input:focus,
.gradio-container textarea:focus {
  border-color: var(--pd-accent) !important;
  box-shadow: 0 0 0 3px rgba(14, 92, 79, 0.12) !important;
}
#library button { text-align: left; }
#library label { width: 100%; padding: 12px !important; }
#library .wrap { gap: 8px; }
#library { max-height: 380px; overflow: auto; }
#notice { color: var(--pd-muted); font-size: 14px; }
footer { display: none !important; }
@media (max-width: 760px) {
  .gradio-container { padding: 16px 14px 32px !important; }
  #topbar { flex-wrap: wrap !important; gap: 12px !important; }
  #topbar > div:first-child { flex: 1 1 100% !important; }
  #account-bar { flex: 1 1 100% !important; justify-content: flex-start !important; }
  #brand h1 { font-size: 25px; }
  #brand b { width: 44px; height: 44px; flex-basis: 44px; font-size: 19px; }
  .card { padding: 16px !important; }
}
"""
