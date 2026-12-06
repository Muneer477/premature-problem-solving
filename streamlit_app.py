import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import threading
import streamlit as st
from predictor import load_pipeline, make_predictor, EXAMPLES

st.set_page_config(page_title="Premature Problem-Solving Detector", page_icon="📝", layout="centered")
st.title("Premature Problem-Solving Detector")
st.caption("ARI 510 · Group 1 · BERT + Linear SVM · Provisional prototype")
st.warning("Research and educational use only. Not a clinical or safety assessment. Use fictional examples only; do not enter confidential or real patient information.")
st.write("Identify whether a counseling response moves into solutions before adequately acknowledging emotional concerns.")

@st.cache_resource(show_spinner=False)
def get_predictor():
    import torch
    torch.set_num_threads(2)
    return make_predictor(*load_pipeline()), threading.Lock()

def load_example():
    index = st.session_state.example_index
    if index >= 0:
        st.session_state.context, st.session_state.response = EXAMPLES[index]

def clear_inputs():
    st.session_state.context = ""
    st.session_state.response = ""
    st.session_state.example_index = -1

st.selectbox("Try a fictional example", options=[-1, 0, 1, 2], key="example_index",
             format_func=lambda i: { -1: "Choose an example", 0: "Emotional acknowledgment", 1: "Direct advice", 2: "Exploratory response" }[i], on_change=load_example)
st.text_area("Counseling context", key="context", height=130, placeholder="Enter a fictional concern")
st.text_area("Counselor response", key="response", height=130, placeholder="Enter a fictional response")
st.caption("English only · Maximum 4,000 combined characters and 512 BERT tokens")
a, b = st.columns(2)
run = a.button("Analyze response", type="primary", use_container_width=True)
b.button("Clear", on_click=clear_inputs, use_container_width=True)
if run:
    context, response = st.session_state.context, st.session_state.response
    if not isinstance(context, str) or not isinstance(response, str):
        st.error("Please enter valid text.")
    elif not context.strip() or not response.strip():
        st.error("Please complete both input fields.")
    elif len(context) + len(response) > 4000:
        st.error("Input is too long. Maximum 4000 characters in total.")
    else:
        try:
            with st.spinner("Loading model or analyzing response..."):
                predict, lock = get_predictor()
                with lock:
                    label, margin, timing = predict(context, response)
            st.subheader("Prediction")
            st.info(label)
            c1, c2 = st.columns(2)
            c1.metric("SVM decision strength", margin)
            c2.metric("Prediction time", timing)
            st.caption("Decision strength is the absolute SVM decision score, not a calibrated probability. Timing excludes initial model loading and waiting for other requests.")
        except ValueError as e:
            st.error(str(e))
        except Exception:
            st.error("The model could not complete the request. Please try again later or contact the project team.")
st.divider()
st.caption("Adapted from Joyce Mitchual’s Competition3.ipynb, Run 3. Predictions can be wrong, including on obvious direct advice. No input flagging or application-level input logging is implemented.")
