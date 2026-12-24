import streamlit as st
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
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
    tokenizer = Tokenizer.from_file(tok_path)
    return session, tokenizer

session, tokenizer = load_model()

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
            formatted = f"<|user|>{prompt}<|endoftext|><|assistant|>"
            encoded = tokenizer.encode(formatted)
            input_ids = list(encoded.ids)
            eos_id = tokenizer.token_to_id("<|endoftext|>")
            user_id = tokenizer.token_to_id("<|user|>")

            input_names = [inp.name for inp in session.get_inputs()]

            for _ in range(128):
                inp = np.array([input_ids[-1024:]], dtype=np.int64)
                feed = {input_names[0]: inp}
                logits = session.run(None, feed)[0]
                next_token = int(np.argmax(logits[0, -1, :]))
                if next_token in (eos_id, user_id):
                    break
                input_ids.append(next_token)

            reply = tokenizer.decode(input_ids).split("<|assistant|>")[-1].strip()
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        except Exception as e:
            st.error(f"Generation error: {type(e).__name__}: {e}")
