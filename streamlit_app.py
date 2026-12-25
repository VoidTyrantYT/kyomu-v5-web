
import streamlit as st
import numpy as np
import onnxruntime as ort
from transformers import PreTrainedTokenizerFast
from huggingface_hub import hf_hub_download

# ============================================================
# KYOMU V5 — STREAMLIT APP
# ============================================================

REPO_ID = "KyomuAI/KYOMU"
MODEL_FILE = "kyomu_v5_304m_int8.onnx"
TOKENIZER_FILE = "tokenizer_v4_32k.json"

MAX_NEW_TOKENS = 100
MAX_CONTEXT_TOKENS = 2048

NUM_LAYERS = 24
NUM_HEADS = 4
HEAD_DIM = 64

st.set_page_config(
    page_title="KYOMU V5",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 KYOMU V5")
st.caption("304M Parameters | INT8 | ONNX Runtime")

# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    hf_token = st.secrets.get("HF_TOKEN", None)

    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILE,
        token=hf_token
    )

    tokenizer_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=TOKENIZER_FILE,
        token=hf_token
    )

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    session = ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=tokenizer_path
    )

    vocab = tokenizer.get_vocab()

    eos_id = vocab.get("<|endoftext|>")
    user_id = vocab.get("<|user|>")
    assistant_id = vocab.get("<|assistant|>")

    if eos_id is None:
        eos_id = tokenizer.eos_token_id

    if eos_id is None or user_id is None or assistant_id is None:
        raise ValueError(
            "Required special tokens are missing from tokenizer."
        )

    return session, tokenizer, eos_id, user_id, assistant_id


# ============================================================
# ONNX DIAGNOSTICS
# ============================================================

def inspect_model(session):

    inputs = session.get_inputs()
    outputs = session.get_outputs()

    st.sidebar.header("Model Diagnostics")

    st.sidebar.write("ONNX Inputs")

    for item in inputs:
        st.sidebar.code(
            f"{item.name}\n"
            f"Shape: {item.shape}\n"
            f"Type: {item.type}"
        )

    st.sidebar.write("ONNX Outputs")

    for item in outputs:
        st.sidebar.code(
            f"{item.name}\n"
            f"Shape: {item.shape}\n"
            f"Type: {item.type}"
        )

    expected_inputs = {
        "input_ids",
        "past_keys",
        "past_values"
    }

    actual_inputs = {item.name for item in inputs}

    if actual_inputs != expected_inputs:
        raise RuntimeError(
            "ONNX input interface differs from the app's "
            "assumptions. Check Model Diagnostics."
        )

    if len(outputs) != 3:
        raise RuntimeError(
            f"Expected 3 outputs, found {len(outputs)}. "
            "Output mapping must be verified."
        )

    st.sidebar.success("Basic ONNX interface matches.")


# ============================================================
# SAMPLING
# ============================================================

def sample_next_token(
    logits,
    seen_tokens,
    temperature=0.7,
    top_p=0.9,
    repetition_penalty=1.12
):

    logits = np.asarray(
        logits,
        dtype=np.float64
    ).copy()

    if not np.all(np.isfinite(logits)):
        raise RuntimeError("Model returned invalid logits.")

    if repetition_penalty > 1:

        for token_id in set(seen_tokens):

            if 0 <= token_id < len(logits):

                if logits[token_id] > 0:
                    logits[token_id] /= repetition_penalty
                else:
                    logits[token_id] *= repetition_penalty

    logits /= max(temperature, 1e-5)
    logits -= np.max(logits)

    probabilities = np.exp(logits)

    total = probabilities.sum()

    if not np.isfinite(total) or total <= 0:
        raise RuntimeError("Invalid sampling probabilities.")

    probabilities /= total

    sorted_indices = np.argsort(probabilities)[::-1]

    sorted_probs = probabilities[sorted_indices]

    cumulative_probs = np.cumsum(sorted_probs)

    cutoff = np.searchsorted(
        cumulative_probs,
        top_p
    ) + 1

    selected_indices = sorted_indices[:cutoff]

    selected_probs = probabilities[selected_indices]

    selected_probs /= selected_probs.sum()

    return int(
        np.random.choice(
            selected_indices,
            p=selected_probs
        )
    )


# ============================================================
# PROMPT FORMATTING
# ============================================================

def build_prompt(tokenizer, messages):

    prompt = ""

    for message in messages:

        if message["role"] == "user":

            prompt += (
                "<|user|>"
                + message["content"]
                + "<|endoftext|>"
            )

        elif message["role"] == "assistant":

            prompt += (
                "<|assistant|>"
                + message["content"]
                + "<|endoftext|>"
            )

    prompt += "<|assistant|>"

    input_ids = tokenizer.encode(
        prompt,
        add_special_tokens=False
    )

    if len(input_ids) > MAX_CONTEXT_TOKENS:

        input_ids = input_ids[-MAX_CONTEXT_TOKENS:]

    return input_ids


# ============================================================
# GENERATION
# ============================================================

def generate(
    session,
    tokenizer,
    eos_id,
    user_id,
    assistant_id,
    messages,
    temperature,
    top_p,
    repetition_penalty
):

    input_ids = build_prompt(
        tokenizer,
        messages
    )

    if not input_ids:
        raise ValueError("Prompt produced no tokens.")

    # These cache dimensions are inherited from the
    # original app and MUST be verified against the graph.
    past_keys = np.zeros(
        (NUM_LAYERS, 1, NUM_HEADS, 0, HEAD_DIM),
        dtype=np.float32
    )

    past_values = np.zeros(
        (NUM_LAYERS, 1, NUM_HEADS, 0, HEAD_DIM),
        dtype=np.float32
    )

    current_ids = np.array(
        [input_ids],
        dtype=np.int64
    )

    generated_ids = []

    seen_tokens = list(input_ids)

    for _ in range(MAX_NEW_TOKENS):

        outputs = session.run(
            None,
            {
                "input_ids": current_ids,
                "past_keys": past_keys,
                "past_values": past_values
            }
        )

        # Output ordering is still assumed from the
        # original app. It must be confirmed from the graph.
        logits = outputs[0]
        past_keys = outputs[1]
        past_values = outputs[2]

        if logits.ndim != 3:
            raise RuntimeError(
                f"Unexpected logits shape: {logits.shape}"
            )

        next_token = sample_next_token(
            logits[0, -1, :],
            seen_tokens,
            temperature,
            top_p,
            repetition_penalty
        )

        if next_token in (
            eos_id,
            user_id,
            assistant_id
        ):
            break

        generated_ids.append(next_token)
        seen_tokens.append(next_token)

        current_ids = np.array(
            [[next_token]],
            dtype=np.int64
        )

    return tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    ).strip()


# ============================================================
# LOAD APPLICATION
# ============================================================

try:

    (
        session,
        tokenizer,
        eos_id,
        user_id,
        assistant_id
    ) = load_model()

    inspect_model(session)

    st.success("KYOMU V5 loaded successfully.")

except Exception as error:

    st.error(
        f"Model loading failed: "
        f"{type(error).__name__}: {error}"
    )

    st.stop()


# ============================================================
# SETTINGS
# ============================================================

with st.sidebar:

    st.header("Generation Settings")

    temperature = st.slider(
        "Temperature",
        0.1,
        1.5,
        0.7,
        0.05
    )

    top_p = st.slider(
        "Top-P",
        0.1,
        1.0,
        0.9,
        0.05
    )

    repetition_penalty = st.slider(
        "Repetition Penalty",
        1.0,
        2.0,
        1.12,
        0.02
    )

    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()


# ============================================================
# CHAT HISTORY
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ============================================================
# CHAT INPUT
# ============================================================

if prompt := st.chat_input("Ask KYOMU anything..."):

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("KYOMU is thinking..."):

            try:

                reply = generate(
                    session,
                    tokenizer,
                    eos_id,
                    user_id,
                    assistant_id,
                    st.session_state.messages,
                    temperature,
                    top_p,
                    repetition_penalty
                )

                if not reply:

                    reply = (
                        "I couldn't generate a response. "
                        "Please try again."
                    )

                st.markdown(reply)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": reply
                    }
                )

            except Exception as error:

                st.error(
                    f"Generation error: "
                    f"{type(error).__name__}: {error}"
                )
