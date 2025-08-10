import streamlit as st
import json
from app import agent_reasoning
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
import base64


# Custom page config and sidebar

# Custom dark theme and font
st.set_page_config(page_title="Legal Document Chatbot & Summarizer", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
        html, body, [class*='css'] {
                font-family: 'Inter', 'Poppins', 'Nunito Sans', sans-serif !important;
                background: #0d1117 !important;
                color: #e0e0e0 !important;
        }
        .stApp {background-color: #0d1117;}
        .stSidebar {background: rgba(18,18,18,0.95) !important; backdrop-filter: blur(8px); border-right: 1px solid #222;}
        .stTitle, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {color: #fff !important; font-weight:700;}
        .stSubheader {color: #1abc9c !important;}
        .stButton>button {background: linear-gradient(90deg,#7f5af0,#2cb67d); color:#fff; border-radius:8px; font-weight:600;}
        .stFileUploader {background: rgba(18,18,18,0.7); border-radius:16px; box-shadow: 0 4px 16px rgba(0,0,0,0.2);}
        .stTextInput>div>input {border-radius:24px;}
        .stChatMessage {background: #222; border-radius: 12px;}
        .stExpander {background: #181818; border-radius: 12px;}
        .stToast {background: #1abc9c; color:#fff; border-radius:8px;}
        .stInfo {color: #e0e0e0;}
        </style>
        """, unsafe_allow_html=True)


# Sidebar with icons and steps
sidebar_icon = "https://cdn-icons-png.flaticon.com/512/3062/3062634.png"
st.sidebar.image(sidebar_icon, width=64)
st.sidebar.title("Legal Document AI")
st.sidebar.markdown("""
<ul style='list-style:none;padding-left:0;'>
    <li style='margin-bottom:18px;'><img src='https://cdn-icons-png.flaticon.com/512/1828/1828919.png' width='20' style='vertical-align:middle;margin-right:8px;'> <span style='color:#1abc9c;font-weight:600;'>Upload Contract</span></li>
    <li style='margin-bottom:18px;'><img src='https://cdn-icons-png.flaticon.com/512/1828/1828919.png' width='20' style='vertical-align:middle;margin-right:8px;'> <span style='color:#1abc9c;font-weight:600;'>Upload Checklist</span></li>
    <li style='margin-bottom:18px;'><img src='https://cdn-icons-png.flaticon.com/512/1828/1828919.png' width='20' style='vertical-align:middle;margin-right:8px;'> <span style='color:#1abc9c;font-weight:600;'>View Results</span></li>
    <li style='margin-bottom:18px;'><img src='https://cdn-icons-png.flaticon.com/512/1828/1828919.png' width='20' style='vertical-align:middle;margin-right:8px;'> <span style='color:#1abc9c;font-weight:600;'>Chat with Agent</span></li>
</ul>
""", unsafe_allow_html=True)

st.title("📜 Legal Document Chatbot & Summarizer")
st.markdown("<span style='font-size:1.2em;color:#e0e0e0'>Upload a legal document and checklist, then chat with the AI agent about your contract.</span>", unsafe_allow_html=True)

# --- Enhanced File Upload Section ---
st.markdown("""
<div style='background:rgba(18,18,18,0.7);border-radius:20px;padding:32px 24px;margin:32px 0;box-shadow:0 4px 24px rgba(0,0,0,0.25);backdrop-filter:blur(6px);display:flex;flex-direction:column;align-items:center;'>
    <div style='display:flex;align-items:center;justify-content:center;'>
        <img src='https://cdn-icons-png.flaticon.com/512/337/337946.png' width='56' style='margin-right:16px;filter:drop-shadow(0 0 8px #1abc9c);'>
        <img src='https://cdn-icons-png.flaticon.com/512/1828/1828919.png' width='40' style='filter:drop-shadow(0 0 8px #7f5af0);'>
    </div>
    <h3 style='color:#fff;margin-top:16px;'>Drag & Drop or Click to Upload</h3>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns([2,2])
with col1:
    uploaded_file = st.file_uploader("📄 Upload Contract (PDF or TXT)", type=["txt", "pdf"], accept_multiple_files=False, key="contract_upload")
    if uploaded_file:
        file_icon = "https://cdn-icons-png.flaticon.com/512/337/337946.png" if uploaded_file.name.lower().endswith('.pdf') else "https://cdn-icons-png.flaticon.com/512/337/337948.png"
        st.markdown(f"<div style='display:flex;align-items:center;margin-top:12px;'><img src='{file_icon}' width='32' style='margin-right:8px;'><span style='color:#1abc9c;font-weight:600;'>{uploaded_file.name}</span></div>", unsafe_allow_html=True)
        st.progress(100, text="File uploaded!")
with col2:
    checklist_file = st.file_uploader("📝 Upload Compliance Checklist (JSON)", type=["json"], accept_multiple_files=False, key="checklist_upload")
    if checklist_file:
        st.markdown(f"<div style='display:flex;align-items:center;margin-top:12px;'><img src='https://cdn-icons-png.flaticon.com/512/337/337949.png' width='32' style='margin-right:8px;'><span style='color:#1abc9c;font-weight:600;'>{checklist_file.name}</span></div>", unsafe_allow_html=True)
        st.progress(100, text="Checklist uploaded!")

GROQ_API_KEY = None
MODEL_NAME = "llama-3.3-70b-versatile"
try:
    import os
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
except Exception:
    pass
llm = ChatOpenAI(
    openai_api_key=GROQ_API_KEY,
    openai_api_base="https://api.groq.com/openai/v1",
    model_name=MODEL_NAME,
    temperature=0.2,
    max_tokens=2048,
)
    # ...existing code...
        # Removed the second file uploader block

if "doc_path" not in st.session_state:
    st.session_state.doc_path = None
if "checklist_path" not in st.session_state:
    st.session_state.checklist_path = None
if "report" not in st.session_state:
    st.session_state.report = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if uploaded_file and checklist_file:
    contract_path = "temp_contract.pdf" if uploaded_file.name.lower().endswith('.pdf') else "temp_contract.txt"
    with open(contract_path, "wb") as f:
        f.write(uploaded_file.read())
    with open("temp_checklist.json", "wb") as f:
        f.write(checklist_file.read())
    st.session_state.doc_path = contract_path
    st.session_state.checklist_path = "temp_checklist.json"
    with st.spinner("Processing document and checklist..."):
        result = agent_reasoning(contract_path, "temp_checklist.json", out_path=None)
        if isinstance(result, dict) and "error" in result:
            st.error(result["error"])
            if "details" in result:
                st.caption(result["details"])
            st.stop()
        else:
            st.session_state.report = result
            st.success("✅ Document processed! You can now chat with the agent below.")

if st.session_state.report:
    # Floating toast-style notification
    st.markdown("""
    <div style='position:fixed;bottom:32px;right:32px;z-index:9999;background:rgba(30,188,156,0.95);color:#fff;padding:16px 32px;border-radius:16px;box-shadow:0 4px 24px rgba(0,0,0,0.25);display:flex;align-items:center;animation:slide-in 0.6s cubic-bezier(.25,.8,.25,1);'>
      <img src='https://cdn-icons-png.flaticon.com/512/190/190411.png' width='32' style='margin-right:12px;'>
      <span style='font-size:1.1em;font-weight:600;'>Document Processed!</span>
    </div>
    <style>@keyframes slide-in {from{transform:translateY(40px);opacity:0;}to{transform:translateY(0);opacity:1;}}</style>
    """, unsafe_allow_html=True)

    with st.container():
        st.subheader("📄 Structured Summary")
        summary = st.session_state.report.get("summary", "No summary generated.")
        if isinstance(summary, list):
            for i, bullet in enumerate(summary, 1):
                st.markdown(f"<div style='background-color:#222;padding:10px;border-radius:8px;margin-bottom:6px;color:#fff'><b>{i}.</b> {bullet}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div style='background-color:#222;padding:10px;border-radius:8px;margin-bottom:6px;color:#fff'>{summary}</div>", unsafe_allow_html=True)

        st.subheader("✅ Validation Results")
        validation = st.session_state.report.get("validation", {})
        if validation:
            for key, val in validation.items():
                display_key = key if not str(key).isdigit() else f"Clause {key}"
                if isinstance(val, dict):
                    status = val.get("status", "")
                    reason = val.get("reason", "")
                    suggested_fix = val.get("suggested_fix", "")
                    severity = val.get("severity", "")
                    sev_icon = {
                        'low': "https://cdn-icons-png.flaticon.com/512/845/845646.png", # green check
                        'medium': "https://cdn-icons-png.flaticon.com/512/3502/3502188.png", # orange warning
                        'high': "https://cdn-icons-png.flaticon.com/512/1828/1828665.png" # red cross
                    }.get(severity, "https://cdn-icons-png.flaticon.com/512/845/845646.png")
                    sev_color = {'high': '#ff4c4c', 'medium': '#ffa500', 'low': '#4caf50'}.get(severity, '#888')
                    with st.expander(f"{display_key} ", expanded=False):
                        st.markdown(f"<div style='display:flex;align-items:center;'><img src='{sev_icon}' width='24' style='margin-right:8px;'><span style='background:{sev_color};color:#fff;padding:2px 12px;border-radius:16px;font-weight:600;margin-right:12px;'>{status}</span><span style='font-size:1.05em;font-weight:600;'>{display_key}</span></div>", unsafe_allow_html=True)
                        st.markdown(f"<div style='margin-top:8px;'><b>Reason:</b> {reason}<br><b>Suggested fix:</b> {suggested_fix}<br><b>Severity:</b> <span style='color:{sev_color}'>{severity}</span></div>", unsafe_allow_html=True)
                elif isinstance(val, list):
                    with st.expander(f"{display_key}", expanded=False):
                        for item in val:
                            st.markdown(f"<div style='background-color:#222;padding:12px;border-radius:8px;margin-bottom:10px;color:#fff'>{item}</div>", unsafe_allow_html=True)
                else:
                    with st.expander(f"{display_key}", expanded=False):
                        st.markdown(f"<div style='background-color:#222;padding:12px;border-radius:8px;margin-bottom:10px;color:#fff'>{val}</div>", unsafe_allow_html=True)
        else:
            st.info("No validation results found.")

    # Floating chat button
    st.markdown("""
    <style>
    .chatbot-btn {
        position: fixed;
        bottom: 32px;
        right: 32px;
        z-index: 9999;
        background: linear-gradient(90deg,#7f5af0,#2cb67d);
        color: #fff;
        border: none;
        border-radius: 50%;
        width: 64px;
        height: 64px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.25);
        display: flex;
        align-items: center;
        justify-content: center;
        cursor: pointer;
        font-size: 2em;
        transition: box-shadow 0.2s;
    }
    .chatbot-btn:hover {
        box-shadow: 0 8px 32px rgba(127,90,240,0.25);
    }
    .chatbot-modal {
        position: fixed;
        bottom: 110px;
        right: 32px;
        z-index: 10000;
        background: #181818;
        border-radius: 16px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.25);
        width: 400px;
        max-width: 90vw;
        padding: 24px;
        display: none;
    }
    .chatbot-modal.active {
        display: block;
        animation: fadeIn 0.3s;
    }
    @keyframes fadeIn {from{opacity:0;}to{opacity:1;}}
    </style>
    <button class="chatbot-btn" id="chatbotBtn" title="Chat with Legal Agent">💬</button>
    <div class="chatbot-modal" id="chatbotModal">
        <h3 style='color:#fff;margin-bottom:12px;'>💬 Chat with the Legal Agent</h3>
        <div id="chatHistory" style="max-height:200px;overflow-y:auto;margin-bottom:12px;"></div>
        <input type="text" id="chatInput" placeholder="Ask a legal question..." style="width:100%;padding:10px;border-radius:8px;border:none;background:#222;color:#fff;">
        <button id="sendBtn" style="margin-top:8px;background:#1abc9c;color:#fff;border:none;padding:8px 16px;border-radius:8px;font-weight:600;float:right;">Send</button>
    </div>
    <script>
    const btn = document.getElementById('chatbotBtn');
    const modal = document.getElementById('chatbotModal');
    btn.onclick = () => {
        modal.classList.toggle('active');
    };
    </script>
    """, unsafe_allow_html=True)

    # Fallback for Streamlit chat if not using custom modal
    if st.session_state.get('show_chat', False):
        st.subheader("💬 Chat with the Legal Agent")
        chat_container = st.container()
        with chat_container:
            for msg in st.session_state.chat_history:
                st.chat_message(msg["role"]).write(msg["content"])
            user_input = st.chat_input("Ask a legal question about your contract or checklist...")
            if user_input:
                st.session_state.chat_history.append({"role": "user", "content": user_input})
                context = f"Contract: {open(st.session_state.doc_path, 'r', encoding='utf-8', errors='ignore').read()}\n\nChecklist: {open(st.session_state.checklist_path, 'r', encoding='utf-8', errors='ignore').read()}"
                prompt = f"You are a legal AI assistant. Here is the contract and checklist context.\n{context}\n\nUser question: {user_input}"
                messages = [
                    SystemMessage(content="You are a legal AI assistant."),
                    HumanMessage(content=prompt)
                ]
                with st.spinner("Thinking..."):
                    response = llm.invoke(messages).content
                st.session_state.chat_history.append({"role": "assistant", "content": response})
                st.chat_message("assistant").write(response)
    # ...existing code...
