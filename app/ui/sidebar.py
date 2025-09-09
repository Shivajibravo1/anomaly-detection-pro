import streamlit as st
from dataclasses import dataclass

@dataclass
class Inputs:
    upload: any
    preview_n: int
    ux_mode: str
    # sampling/security
    do_sampling: bool
    sample_rows: int
    mask_identifiers: bool
    no_persist: bool
    # analyst
    mode: str
    rf_trees: int
    rf_max_depth: int
    test_size: float
    random_state: int
    if_trees: int
    contamination: float

def get_sidebar_inputs() -> Inputs:
    with st.sidebar:
        st.header("1) Upload")
        upload = st.file_uploader("Upload CSV/TSV/LOG", type=["csv","tsv","log"])
        preview_n = st.slider("Preview rows", 5, 100, 20, 5)

        st.header("2) Interface")
        ux_mode = st.radio("Mode", ["Business","Analyst"], index=0, help="Business: one-click. Analyst: full controls.")

        st.header("3) Options")
        do_sampling = st.checkbox("Sample large files", value=True)
        sample_rows = st.number_input("Rows to sample (if sampling on)", 10_000, 1_000_000, 300_000, 10_000)
        mask_identifiers = st.checkbox("Mask identifiers (IPs/users/URIs)", value=False)
        no_persist = st.checkbox("No-persist mode (disable downloads)", value=False)

        mode = "Supervised"
        rf_trees=200; rf_max_depth=0; test_size=0.2; random_state=42
        if_trees=400; contamination=0.05

        if ux_mode == "Analyst":
            mode = st.radio("Detection", ["Supervised","Unsupervised"], index=0)
            if mode == "Supervised":
                rf_trees = st.slider("RF Trees", 50, 800, 300, 50)
                rf_max_depth = st.slider("Max depth (0=None)", 0, 80, 0, 1)
                test_size = st.slider("Test size %", 10, 50, 20, 5)/100.0
                random_state = st.number_input("Random state", 0, 10000, 42, 1)
            else:
                if_trees = st.slider("IF Trees", 50, 1000, 400, 50)
                contamination = st.slider("contamination", 0.001, 0.25, 0.05, 0.001)
                random_state = st.number_input("Random state", 0, 10000, 42, 1)

    return Inputs(upload, preview_n, ux_mode, do_sampling, int(sample_rows), mask_identifiers, no_persist,
                  mode, int(rf_trees), int(rf_max_depth), float(test_size), int(random_state), int(if_trees), float(contamination))
