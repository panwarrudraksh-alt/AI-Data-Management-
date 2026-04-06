"""
AI Dataset Manager — app.py
Main Streamlit application entry point.
Run with: streamlit run app.py
"""

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import json
import os
from helpers import (
    init_db,
    save_dataset,
    list_datasets,
    load_dataset,
    delete_dataset,
    get_summary_stats,
    ai_answer_question,
)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Dataset Manager",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# GLOBAL STYLES  (injected once)
# ─────────────────────────────────────────────
def inject_styles():
    st.markdown(
        """
        <style>
        /* ── fonts ── */
        @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'DM Sans', sans-serif;
        }

        /* ── dark base ── */
        :root {
            --bg:        #0d0f14;
            --surface:   #161923;
            --border:    #272d3d;
            --accent:    #4fffb0;
            --accent2:   #7b61ff;
            --text:      #e2e8f0;
            --muted:     #64748b;
        }

        .stApp { background: var(--bg); color: var(--text); }

        /* sidebar */
        section[data-testid="stSidebar"] {
            background: var(--surface) !important;
            border-right: 1px solid var(--border);
        }
        section[data-testid="stSidebar"] * { color: var(--text) !important; }

        /* headings */
        h1, h2, h3 { font-family: 'Space Mono', monospace !important; color: var(--accent) !important; }

        /* buttons */
        .stButton > button {
            background: transparent;
            border: 1px solid var(--accent);
            color: var(--accent);
            border-radius: 6px;
            font-family: 'Space Mono', monospace;
            transition: all .2s;
        }
        .stButton > button:hover {
            background: var(--accent);
            color: #0d0f14;
        }

        /* file uploader */
        [data-testid="stFileUploader"] {
            border: 1px dashed var(--accent2) !important;
            border-radius: 10px;
            background: rgba(123,97,255,.05) !important;
        }

        /* dataframe */
        [data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }

        /* text input */
        .stTextInput > div > div > input,
        .stTextArea textarea {
            background: var(--surface) !important;
            border: 1px solid var(--border) !important;
            color: var(--text) !important;
            border-radius: 6px;
        }

        /* metric cards */
        [data-testid="stMetric"] {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 1rem;
        }

        /* select box */
        .stSelectbox > div > div {
            background: var(--surface) !important;
            border: 1px solid var(--border) !important;
            color: var(--text) !important;
        }

        /* divider */
        hr { border-color: var(--border) !important; }

        /* chat bubble */
        .chat-user {
            background: rgba(123,97,255,.15);
            border-left: 3px solid var(--accent2);
            padding: .75rem 1rem;
            border-radius: 0 8px 8px 0;
            margin: .5rem 0;
            font-size: .9rem;
        }
        .chat-bot {
            background: rgba(79,255,176,.08);
            border-left: 3px solid var(--accent);
            padding: .75rem 1rem;
            border-radius: 0 8px 8px 0;
            margin: .5rem 0;
            font-size: .9rem;
        }
        .chat-label {
            font-family: 'Space Mono', monospace;
            font-size: .7rem;
            opacity: .6;
            margin-bottom: .25rem;
        }

        /* tag badge */
        .badge {
            display: inline-block;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: .72rem;
            font-family: 'Space Mono', monospace;
        }
        .badge-csv  { background: rgba(79,255,176,.15); color: #4fffb0; border: 1px solid #4fffb0; }
        .badge-json { background: rgba(123,97,255,.15); color: #7b61ff; border: 1px solid #7b61ff; }
        .badge-txt  { background: rgba(255,200,60,.15);  color: #ffc83c; border: 1px solid #ffc83c; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
# ROBOT FACE  (cursor-tracking, injected once)
# ─────────────────────────────────────────────
def inject_robot():
    components.html(
        """
        <style>
          #robot-wrap {
            position: fixed;
            bottom: 28px;
            right: 28px;
            z-index: 9999;
            user-select: none;
            pointer-events: none;
          }
          #robot-face {
            width: 80px; height: 80px;
            background: #161923;
            border: 2px solid #4fffb0;
            border-radius: 14px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 6px;
            box-shadow: 0 0 24px rgba(79,255,176,.3);
            transition: box-shadow .3s;
          }
          .robot-eyes {
            display: flex; gap: 14px;
          }
          .eye-socket {
            width: 22px; height: 22px;
            background: #0d0f14;
            border: 1.5px solid #4fffb0;
            border-radius: 50%;
            display: flex; align-items: center; justify-content: center;
            overflow: hidden;
          }
          .pupil {
            width: 10px; height: 10px;
            background: #4fffb0;
            border-radius: 50%;
            transition: transform .08s linear;
            box-shadow: 0 0 6px #4fffb0;
          }
          .robot-mouth {
            width: 34px; height: 6px;
            background: #0d0f14;
            border: 1.5px solid #4fffb0;
            border-radius: 3px;
            overflow: hidden;
            position: relative;
          }
          .mouth-bar {
            position: absolute;
            left: -100%;
            top: 0; bottom: 0;
            width: 60%;
            background: linear-gradient(90deg, transparent, #4fffb0, transparent);
            animation: scan 1.8s linear infinite;
          }
          @keyframes scan { to { left: 140%; } }
          .robot-antenna {
            width: 4px; height: 12px;
            background: #4fffb0;
            border-radius: 2px;
            position: absolute;
            top: -14px;
            left: 50%;
            transform: translateX(-50%);
          }
          .robot-antenna::after {
            content: '';
            width: 7px; height: 7px;
            background: #4fffb0;
            border-radius: 50%;
            position: absolute;
            top: -7px; left: 50%;
            transform: translateX(-50%);
            box-shadow: 0 0 8px #4fffb0;
            animation: blink 2s ease-in-out infinite;
          }
          @keyframes blink {
            0%,90%,100% { opacity: 1; }
            95% { opacity: 0; }
          }
        </style>

        <div id="robot-wrap">
          <div id="robot-face">
            <div class="robot-antenna"></div>
            <div class="robot-eyes">
              <div class="eye-socket"><div class="pupil" id="p1"></div></div>
              <div class="eye-socket"><div class="pupil" id="p2"></div></div>
            </div>
            <div class="robot-mouth"><div class="mouth-bar"></div></div>
          </div>
        </div>

        <script>
          const pupils = [document.getElementById('p1'), document.getElementById('p2')];
          const sockets = document.querySelectorAll('.eye-socket');
          const face    = document.getElementById('robot-face');

          document.addEventListener('mousemove', (e) => {
            sockets.forEach((sock, i) => {
              const rect   = sock.getBoundingClientRect();
              const cx     = rect.left + rect.width  / 2;
              const cy     = rect.top  + rect.height / 2;
              const dx     = e.clientX - cx;
              const dy     = e.clientY - cy;
              const angle  = Math.atan2(dy, dx);
              const dist   = Math.min(Math.hypot(dx, dy), 5);
              const px     = Math.cos(angle) * dist;
              const py     = Math.sin(angle) * dist;
              pupils[i].style.transform = `translate(${px}px, ${py}px)`;
            });

            // subtle head tilt based on horizontal position
            const cx   = window.innerWidth / 2;
            const tilt = ((e.clientX - cx) / cx) * 8;
            face.style.transform = `rotate(${tilt}deg)`;
          });
        </script>
        """,
        height=0,
        scrolling=False,
    )


# ─────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────
def sidebar_nav():
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center; padding: 1.5rem 0 1rem;">
              <span style="font-family:'Space Mono',monospace; font-size:1.4rem; color:#4fffb0;">🤖 DataMind</span><br>
              <span style="font-size:.75rem; color:#64748b;">AI Dataset Manager</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        page = st.radio(
            "Navigate",
            ["📤  Upload", "📊  Dashboard", "💬  AI Chat"],
            label_visibility="collapsed",
        )
        st.divider()
        datasets = list_datasets()
        st.markdown(
            f"<span style='font-size:.8rem;color:#64748b;'>{len(datasets)} dataset(s) stored</span>",
            unsafe_allow_html=True,
        )
    # strip the emoji+spaces prefix for clean comparison
    return page.split("  ")[1]


# ─────────────────────────────────────────────
# PAGE: UPLOAD
# ─────────────────────────────────────────────
def page_upload():
    st.markdown("## 📤 Upload Dataset")
    st.markdown(
        "<p style='color:#64748b;'>Upload CSV, JSON, or TXT files to add them to your dataset library.</p>",
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Drop your file here",
        type=["csv", "json", "txt"],
        help="Supported: CSV, JSON, TXT",
    )

    if uploaded is not None:
        ext = uploaded.name.rsplit(".", 1)[-1].lower()
        raw = uploaded.read()

        # ── Parse ──
        df = None
        error = None
        try:
            if ext == "csv":
                import io
                df = pd.read_csv(io.BytesIO(raw))
            elif ext == "json":
                data = json.loads(raw.decode("utf-8"))
                if isinstance(data, list):
                    df = pd.DataFrame(data)
                elif isinstance(data, dict):
                    df = pd.DataFrame([data])
                else:
                    error = "JSON must be an array or object."
            elif ext == "txt":
                lines = raw.decode("utf-8", errors="replace").splitlines()
                df = pd.DataFrame({"line": lines})
        except Exception as exc:
            error = str(exc)

        if error:
            st.error(f"Parse error: {error}")
            return

        # ── Preview ──
        st.markdown("### Preview")
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])
        col3.metric("Size", f"{len(raw)/1024:.1f} KB")

        st.dataframe(df.head(50), use_container_width=True, height=280)

        # ── Save ──
        if st.button("💾  Save to Library", use_container_width=True):
            save_dataset(uploaded.name, ext, raw, df.shape[0], df.shape[1])
            st.success(f"✅ **{uploaded.name}** saved successfully!")
            st.balloons()


# ─────────────────────────────────────────────
# PAGE: DASHBOARD
# ─────────────────────────────────────────────
def page_dashboard():
    st.markdown("## 📊 Dataset Dashboard")

    datasets = list_datasets()
    if not datasets:
        st.info("No datasets yet — head over to **Upload** to add one.")
        return

    # ── Summary row ──
    total_rows = sum(d["rows"] for d in datasets)
    total_kb   = sum(d["size_bytes"] for d in datasets) / 1024
    c1, c2, c3 = st.columns(3)
    c1.metric("Datasets", len(datasets))
    c2.metric("Total Rows", f"{total_rows:,}")
    c3.metric("Total Size", f"{total_kb:.1f} KB")

    st.divider()

    # ── Per-dataset cards ──
    for ds in datasets:
        ext = ds["file_type"].lower()
        badge = f'<span class="badge badge-{ext}">{ext.upper()}</span>'
        with st.expander(
            f"**{ds['filename']}**   {ds['rows']} rows × {ds['cols']} cols",
            expanded=False,
        ):
            meta_col, action_col = st.columns([3, 1])
            with meta_col:
                st.markdown(
                    f"""
                    {badge}
                    &nbsp; **ID:** `{ds['id']}`  
                    **Uploaded:** {ds['uploaded_at']}  
                    **Size:** {ds['size_bytes']/1024:.1f} KB
                    """,
                    unsafe_allow_html=True,
                )
            with action_col:
                if st.button("🗑 Delete", key=f"del_{ds['id']}"):
                    delete_dataset(ds["id"])
                    st.warning(f"Deleted **{ds['filename']}**")
                    st.rerun()

            # ── Load & explore ──
            df = load_dataset(ds["id"], ds["file_type"])
            if df is not None:
                tab_data, tab_filter, tab_stats = st.tabs(
                    ["📄 Data", "🔍 Filter", "📈 Statistics"]
                )

                with tab_data:
                    st.dataframe(df.head(100), use_container_width=True, height=250)

                with tab_filter:
                    search = st.text_input(
                        "Search (any column contains …)",
                        key=f"search_{ds['id']}",
                        placeholder="Type to filter rows …",
                    )
                    filtered = df.copy()
                    if search:
                        mask = filtered.apply(
                            lambda col: col.astype(str).str.contains(
                                search, case=False, na=False
                            )
                        ).any(axis=1)
                        filtered = filtered[mask]
                    st.markdown(
                        f"<span style='color:#64748b;font-size:.8rem;'>{len(filtered)} / {len(df)} rows</span>",
                        unsafe_allow_html=True,
                    )
                    st.dataframe(filtered, use_container_width=True, height=250)

                with tab_stats:
                    stats = get_summary_stats(df)
                    if stats is not None:
                        st.dataframe(stats, use_container_width=True)
                    else:
                        st.info("No numeric columns found for statistics.")


# ─────────────────────────────────────────────
# PAGE: AI CHAT
# ─────────────────────────────────────────────
def page_chat():
    st.markdown("## 💬 AI Data Assistant")
    st.markdown(
        "<p style='color:#64748b;'>Ask questions about your datasets. The assistant uses rule-based analysis — no paid API required.</p>",
        unsafe_allow_html=True,
    )

    datasets = list_datasets()
    if not datasets:
        st.info("Upload a dataset first, then come back to chat about it.")
        return

    # Dataset selector
    ds_names = {f"{d['filename']} (id={d['id']})": d for d in datasets}
    chosen_label = st.selectbox("Choose a dataset to query", list(ds_names.keys()))
    chosen_ds = ds_names[chosen_label]
    df = load_dataset(chosen_ds["id"], chosen_ds["file_type"])

    if df is None:
        st.error("Could not load dataset.")
        return

    # Session state for chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Quick action chips
    st.markdown(
        "<p style='font-size:.8rem;color:#64748b;margin-bottom:4px;'>Quick questions:</p>",
        unsafe_allow_html=True,
    )
    chip_cols = st.columns(4)
    chips = ["How many rows?", "List columns", "Show averages", "Any missing data?"]
    for i, chip in enumerate(chips):
        if chip_cols[i].button(chip, key=f"chip_{i}", use_container_width=True):
            answer = ai_answer_question(chip, df)
            st.session_state.chat_history.append(("user", chip))
            st.session_state.chat_history.append(("bot", answer))

    st.divider()

    # Custom input
    with st.container():
        user_input = st.text_input(
            "Ask anything about this dataset …",
            key="chat_input",
            placeholder="e.g.  What is the max value of column 'price'?",
        )
        send = st.button("Send ➤", use_container_width=False)

    if send and user_input.strip():
        answer = ai_answer_question(user_input.strip(), df)
        st.session_state.chat_history.append(("user", user_input.strip()))
        st.session_state.chat_history.append(("bot", answer))

    # Render chat history (newest first)
    if st.session_state.chat_history:
        st.markdown("---")
        for role, msg in reversed(st.session_state.chat_history):
            if role == "user":
                st.markdown(
                    f'<div class="chat-user"><div class="chat-label">YOU</div>{msg}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="chat-bot"><div class="chat-label">🤖 DATAMIND</div>{msg}</div>',
                    unsafe_allow_html=True,
                )

        if st.button("🗑 Clear chat"):
            st.session_state.chat_history = []
            st.rerun()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    init_db()
    inject_styles()
    inject_robot()
    page = sidebar_nav()

    if page == "Upload":
        page_upload()
    elif page == "Dashboard":
        page_dashboard()
    elif page == "AI Chat":
        page_chat()


if __name__ == "__main__":
    main()
