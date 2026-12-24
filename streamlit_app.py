import json
import streamlit as st
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Kyomu V5 (304M INT8)")
st.title("Kyomu V5 (304M INT8)")

@st.cache_resource
def load_model():
    repo_id = "KyomuAI/KYOMU"
    hf_token = st.secrets["HF_TOKEN"]
    model_path = hf_hub_download(repo_id=repo_id, filename="kyomu_v5_304m_int8.onnx", token=hf_token)
    tok_path = hf_hub_download(repo_id=repo_id, filename="tokenizer_v4_32k.json", token=hf_token)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])

    with open(tok_path, "r", encoding="utf-8") as f:
        tok_data = json.load(f)

    return session, tok_path, tok_data

session, tok_path, tok_data = load_model()

# Debug helper: shows exact JSON top-level keys if not standard HF format
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask Kyomu something..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            # Show the structure of tokenizer_v4_32k.json so we can wire the exact encoder
            st.info(f"Tokenizer JSON keys: {list(tok_data.keys()) if isinstance(tok_data, dict) else type(tok_data).__name__}")
            st.info(f"ONNX inputs: {[ (i.name, i.shape, i.type) for i in session.get_inputs() ]}")
        except Exception as e:
            st.error(f"Error: {type(e).__name__}: {e}")
