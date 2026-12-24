import streamlit as st
import numpy as np
import onnxruntime as ort
from transformers import PreTrainedTokenizerFast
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
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=tok_path)
    return session, tokenizer

def sample_next_token(logits, seen_tokens, temperature=0.7, top_p=0.9, repetition_penalty=1.18):
    logits = logits.astype(np.float64).copy()

    # 1. Apply repetition penalty to tokens already generated
    for tok_id in set(seen_tokens):
        if logits[tok_id] > 0:
            logits[tok_id] /= repetition_penalty
        else:
            logits[tok_id] *= repetition_penalty

    # 2. Apply temperature
    logits = logits / max(temperature, 1e-5)
    logits -= np.max(logits)
    probs = np.exp(logits)
    probs /= np.sum(probs)

    # 3. Top-P (nucleus) filtering
    sorted_idx = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_idx]
    cum_probs = np.cumsum(sorted_probs)
    cutoff = int(np.searchsorted(cum_probs, top_p)) + 1
    top_idx = sorted_idx[:cutoff]
    top_probs = probs[top_idx]
    top_probs /= np.sum(top_probs)

    return int(np.random.choice(top_idx, p=top_probs))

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
            input_ids = tokenizer.encode(formatted, add_special_tokens=False)
            eos_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
            user_id = tokenizer.convert_tokens_to_id("<|user|>")

            past_keys = np.zeros((24, 1, 4, 0, 64), dtype=np.float32)
            past_values = np.zeros((24, 1, 4, 0, 64), dtype=np.float32)

            cur_ids = np.array([input_ids], dtype=np.int64)
            generated_ids = []

            for _ in range(160):
                outputs = session.run(
                    None,
                    {
                        "input_ids": cur_ids,
                        "past_keys": past_keys,
                        "past_values": past_values,
                    },
                )
                logits, past_keys, past_values = outputs[0], outputs[1], outputs[2]
                next_token = sample_next_token(logits[0, -1, :], generated_ids)

                if next_token in (eos_id, user_id):
                    break

                generated_ids.append(next_token)
                cur_ids = np.array([[next_token]], dtype=np.int64)

            reply = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            st.markdown(reply if reply else "...")
            st.session_state.messages.append({"role": "assistant", "content": reply})
        except Exception as e:
            st.error(f"Generation error: {type(e).__name__}: {e}")
