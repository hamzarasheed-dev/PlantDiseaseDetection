"""
Streamlit web UI for Plant Disease Detection System.

Run: streamlit run app/streamlit_app.py
  or: python main.py app
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import PlantDiseasePredictor
from src.utils import SAVED_MODELS_DIR, get_latest_model_path

# ---------------------------------------------------------------------------
# Page config & styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_expanded=True,
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1b5e20;
        margin-bottom: 0.25rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #558b2f;
        margin-bottom: 1.5rem;
    }
    .result-box {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 5px solid #2e7d32;
        margin-top: 1rem;
    }
    .confidence-high { color: #1b5e20; font-size: 1.8rem; font-weight: bold; }
    .confidence-mid { color: #f57f17; font-size: 1.8rem; font-weight: bold; }
    .confidence-low { color: #c62828; font-size: 1.8rem; font-weight: bold; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_predictor(model_path: str | None):
    """Cache model loading for faster repeated predictions."""
    path = model_path or get_latest_model_path()
    return PlantDiseasePredictor(model_path=path)


def main() -> None:
    st.markdown('<p class="main-header">🌿 Plant Disease Detection System</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">AI-powered leaf disease classification using Deep Learning (CNN)</p>',
        unsafe_allow_html=True,
    )

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        model_files = list(SAVED_MODELS_DIR.glob("*.keras")) + list(SAVED_MODELS_DIR.glob("*.h5"))
        if model_files:
            selected = st.selectbox(
                "Model",
                options=[None] + [str(m) for m in sorted(model_files, key=lambda p: p.name)],
                format_func=lambda x: "Latest (auto)" if x is None else Path(x).name,
            )
        else:
            st.warning("No trained model found. Train with: `python main.py train`")
            selected = None

        st.divider()
        st.markdown("### About")
        st.info(
            "Upload a plant leaf image to detect diseases. "
            "Trained on the **PlantVillage** dataset with 38+ disease classes."
        )
        st.markdown("### Supported plants")
        st.caption("Apple, Tomato, Potato, Corn, Grape, Pepper, and more.")

    col_upload, col_result = st.columns([1, 1])

    with col_upload:
        st.subheader("📤 Upload Leaf Image")
        uploaded = st.file_uploader(
            "Choose an image (JPG, PNG)",
            type=["jpg", "jpeg", "png", "bmp"],
            help="Clear photo of a single leaf works best.",
        )

        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Uploaded Image", use_container_width=True)

    with col_result:
        st.subheader("🔬 Diagnosis")

        if uploaded and selected is not False:
            if not model_files:
                st.error("Please train a model first. See README for instructions.")
                return

            try:
                with st.spinner("Analyzing leaf..."):
                    predictor = load_predictor(selected)
                    import numpy as np

                    img_array = np.array(image.resize((128, 128))).astype("float32") / 255.0
                    img_array = np.expand_dims(img_array, axis=0)
                    result = predictor.predict_from_array(img_array)

                conf_pct = result.confidence * 100
                css_class = (
                    "confidence-high" if conf_pct >= 80
                    else "confidence-mid" if conf_pct >= 50
                    else "confidence-low"
                )

                st.markdown(
                    f"""
                    <div class="result-box">
                        <h3>🦠 Detected Condition</h3>
                        <h2>{result.disease}</h2>
                        <p>Confidence: <span class="{css_class}">{conf_pct:.1f}%</span></p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.subheader("Top predictions")
                for label, prob in result.all_probabilities.items():
                    st.progress(min(prob, 1.0), text=f"{label}: {prob * 100:.1f}%")

            except FileNotFoundError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
        else:
            st.markdown(
                """
                <div style="padding: 2rem; text-align: center; color: #888;">
                    Upload a leaf image to see disease prediction and confidence score.
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    st.caption("Plant Disease Detection System | TensorFlow + Keras | Open Source")


if __name__ == "__main__":
    main()
