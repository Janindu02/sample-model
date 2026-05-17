"""
FairFace Age Group Classifier — Streamlit Demo
ArkTide Innovations / CAME Individual Assignment 1

Run with:
    pip install streamlit torch torchvision pillow
    streamlit run app.py
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
AGE_NAMES = [
    "0-2", "3-9", "10-19", "20-29", "30-39",
    "40-49", "50-59", "60-69", "more than 70"
]
NUM_CLASSES = len(AGE_NAMES)
INPUT_SIZE  = 64
MEAN        = (0.485, 0.456, 0.406)
STD         = (0.229, 0.224, 0.225)

# Absolute path to model weights (update this before deployment)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "fairface_cnn_recommended.pt")


# ─────────────────────────────────────────────────────────────────────────────
# Model definition (must match the training notebook exactly)
# ─────────────────────────────────────────────────────────────────────────────
class FairFaceCNN(nn.Module):
    """4-block CNN for age group classification. Trained from scratch."""

    def __init__(self, num_classes=9, dropout_p=0.5):
        super().__init__()

        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2)
            )

        self.block1     = conv_block(3,   32)
        self.block2     = conv_block(32,  64)
        self.block3     = conv_block(64,  128)
        self.block4     = conv_block(128, 256)
        self.gap        = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_p),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p * 0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = FairFaceCNN(num_classes=NUM_CLASSES).to(device)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    else:
        st.error(
            f"Model weights not found at `{MODEL_PATH}`. "
            "Please run the Jupyter Notebook to train and export the model first."
        )
        st.stop()
    model.eval()
    return model, device


def predict_top3(pil_image, model, device):
    transform = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    tensor = transform(pil_image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1)[0]
    top3_vals, top3_idxs = torch.topk(probs, 3)
    return [
        (AGE_NAMES[idx.item()], round(val.item() * 100, 2))
        for val, idx in zip(top3_vals, top3_idxs)
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Streamlit UI
# ─────────────────────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="FairFace Age Classifier",
        page_icon="🧑‍🤝‍🧑",
        layout="centered"
    )

    # ── Header ──────────────────────────────────────────────────────────────
    st.title("🧑‍🤝‍🧑 FairFace Age Group Classifier")
    st.markdown(
        """
        **CAME Individual Assignment 1 — Demo**  
        A CNN trained from scratch on the [FairFace dataset](https://huggingface.co/datasets/HuggingFaceM4/FairFace)
        to predict age groups from face images.  
        This model uses **Balanced Mini-Batch Sampling** to reduce demographic bias.
        """
    )

    st.divider()

    # ── System description ───────────────────────────────────────────────────
    with st.expander("ℹ️ About this system", expanded=False):
        st.markdown(
            """
            **What this does:**  
            Given a face image, the model predicts which of 9 age groups the person 
            belongs to: `0-2`, `3-9`, `10-19`, `20-29`, `30-39`, `40-49`, `50-59`, 
            `60-69`, or `more than 70`.

            **Architecture:**  
            4-block CNN (Conv → BatchNorm → ReLU → MaxPool) with Global Average Pooling 
            and a 2-layer fully connected head. Trained from scratch in PyTorch — no 
            pretrained models used.

            **Fairness:**  
            The model was audited across race (7 groups) and gender (2 groups) and 
            trained with balanced mini-batch sampling to reduce performance gaps between 
            demographic groups.

            **⚠️ Limitations & Responsible Use:**  
            - This is a **research prototype**, not a production system.  
            - Performance is lower on age extremes (infants, elderly).  
            - Face analytics systems carry real ethical risks — including misidentification 
              and demographic bias — and must not be used for surveillance, identity 
              verification, or any consequential decision-making without proper ethical 
              and legal review.  
            - Complies with the scope defined in CAME Assignment 1 only.
            """
        )

    st.divider()

    # ── Image upload ─────────────────────────────────────────────────────────
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Upload a face image")
        uploaded = st.file_uploader(
            "Choose a JPG or PNG file",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed"
        )

    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")

        with col1:
            st.image(pil_img, caption="Uploaded image", use_column_width=True)

        with col2:
            st.subheader("Predictions")
            with st.spinner("Running inference..."):
                model, device = load_model()
                results = predict_top3(pil_img, model, device)

            # ── Top-3 results ─────────────────────────────────────────────
            top_label, top_conf = results[0]
            st.metric(
                label="Top prediction",
                value=f"Age group: {top_label}",
                delta=f"{top_conf:.1f}% confidence"
            )

            st.markdown("**Top 3 predictions:**")
            for rank, (label, conf) in enumerate(results, 1):
                bar_color = "#1f77b4" if rank == 1 else "#aec7e8"
                st.markdown(f"**{rank}. {label}**")
                st.progress(int(conf), text=f"{conf:.1f}%")

            # ── Raw probabilities table ────────────────────────────────────
            with st.expander("Show all class probabilities"):
                model_eval, dev = load_model()
                transform = transforms.Compose([
                    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
                    transforms.ToTensor(),
                    transforms.Normalize(MEAN, STD),
                ])
                tensor = transform(pil_img).unsqueeze(0).to(dev)
                with torch.no_grad():
                    logits = model_eval(tensor)
                    probs  = F.softmax(logits, dim=1)[0].cpu().tolist()

                for name, p in zip(AGE_NAMES, probs):
                    st.text(f"{name:<15}: {p*100:.2f}%")

    else:
        with col2:
            st.info("Upload a face image on the left to see predictions.")

    st.divider()

    # ── Footer ───────────────────────────────────────────────────────────────
    st.caption(
        "Built for CAME Individual Assignment 1 · "
        "FairFace dataset (HuggingFaceM4/FairFace, config 0.25) · "
        "PyTorch CNN trained from scratch · "
        "Bias mitigation: Balanced Mini-Batch Sampling"
    )


if __name__ == "__main__":
    main()
