
import json
import os
import traceback
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
import torch
import torch.nn as nn
import torch.nn.functional as F

from huggingface_hub import hf_hub_download
from PIL import Image


# ============================================================
# 1. APP CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Paddy Disease Detection",
    page_icon="🌾",
    layout="wide"
)

HF_REPO_ID = "jaggu11jj/paddy-disease-models"

CLASSIFIER_FILE = "classifier_best.keras"
SEGMENTATION_FILE = "segmentation_best.pth"
CLASS_NAMES_FILE = "class_names.json"

CLASSIFIER_SIZE = 300
SEGMENTATION_SIZE = 512
SEGMENTATION_THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

st.title("🌾 Paddy Leaf Disease Detection")
st.write(
    "Upload a paddy leaf image to identify its disease, "
    "view Grad-CAM explainability, inspect the segmentation "
    "mask, and estimate the affected area."
)


# ============================================================
# 2. DOWNLOAD MODEL FILES FROM HUGGING FACE
# ============================================================

@st.cache_resource(show_spinner="Downloading model files...")
def download_models():

    token = st.secrets.get("HF_TOKEN", None)

    classifier_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=CLASSIFIER_FILE,
        token=token
    )

    segmentation_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=SEGMENTATION_FILE,
        token=token
    )

    class_names_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=CLASS_NAMES_FILE,
        token=token
    )

    return (
        classifier_path,
        segmentation_path,
        class_names_path
    )


# ============================================================
# 3. LOAD CLASS NAMES
# ============================================================

@st.cache_data
def load_class_names(class_names_path):

    with open(class_names_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        if "class_names" in data:
            names = data["class_names"]
        elif "classes" in data:
            names = data["classes"]
        else:
            names = list(data.keys())
    elif isinstance(data, list):
        names = data
    else:
        raise ValueError(
            "Unsupported class_names.json format."
        )

    return [str(name) for name in names]


# ============================================================
# 4. PYTORCH DEEP RESIDUAL U-NET
#
# IMPORTANT:
# This architecture must match the architecture used when
# segmentation_best.pth was trained.
# ============================================================

class ResidualBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):

        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=True)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        out = F.relu(out, inplace=True)

        return out


class UpBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2
        )

        self.residual = ResidualBlock(
            in_channels=out_channels * 2,
            out_channels=out_channels
        )

    def forward(self, x, skip):

        x = self.up(x)

        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

        x = torch.cat([x, skip], dim=1)

        return self.residual(x)


class DeepResidualUNet(nn.Module):

    def __init__(self, in_channels=3, out_channels=1):

        super().__init__()

        self.enc1 = ResidualBlock(in_channels, 32)
        self.enc2 = ResidualBlock(32, 64)
        self.enc3 = ResidualBlock(64, 128)
        self.enc4 = ResidualBlock(128, 256)

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ResidualBlock(256, 512)

        self.dec4 = UpBlock(512, 256)
        self.dec3 = UpBlock(256, 128)
        self.dec2 = UpBlock(128, 64)
        self.dec1 = UpBlock(64, 32)

        self.final_conv = nn.Conv2d(
            32,
            out_channels,
            kernel_size=1
        )

    def forward(self, x):

        e1 = self.enc1(x)

        e2 = self.enc2(
            self.pool(e1)
        )

        e3 = self.enc3(
            self.pool(e2)
        )

        e4 = self.enc4(
            self.pool(e3)
        )

        b = self.bottleneck(
            self.pool(e4)
        )

        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)

        return self.final_conv(d1)


# ============================================================
# 5. LOAD CLASSIFIER
# ============================================================

@st.cache_resource(show_spinner="Loading EfficientNet-B0 classifier...")
def load_classifier(classifier_path):

    model = tf.keras.models.load_model(
        classifier_path,
        compile=False
    )

    if len(model.inputs) != 1:
        raise ValueError(
            "The classifier must have exactly one input."
        )

    return model


# ============================================================
# 6. LOAD SEGMENTATION MODEL
# ============================================================

def extract_state_dict(checkpoint):

    if isinstance(checkpoint, dict):

        for key in (
            "model_state_dict",
            "state_dict",
            "model"
        ):
            if key in checkpoint and isinstance(
                checkpoint[key], dict
            ):
                checkpoint = checkpoint[key]
                break

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "Segmentation checkpoint does not contain a state dictionary."
        )

    cleaned = {}

    for key, value in checkpoint.items():

        new_key = key

        for prefix in ("module.", "_orig_mod."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]

        cleaned[new_key] = value

    return cleaned


@st.cache_resource(show_spinner="Loading Deep Residual U-Net...")
def load_segmentation_model(segmentation_path):

    model = DeepResidualUNet(
        in_channels=3,
        out_channels=1
    )

    checkpoint = torch.load(
        segmentation_path,
        map_location="cpu"
    )

    state_dict = extract_state_dict(checkpoint)

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# 7. CLASSIFIER PREPROCESSING
#
# This must match the preprocessing used during training.
# Current configuration: RGB, 300x300, values in [0, 1].
# ============================================================

def preprocess_classifier(image, classifier):

    image_size = classifier.input_shape[1:3]

    if (
        image_size[0] is None
        or image_size[1] is None
    ):
        height = CLASSIFIER_SIZE
        width = CLASSIFIER_SIZE
    else:
        height = int(image_size[0])
        width = int(image_size[1])

    resized = cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_AREA
    )

    array = resized.astype(np.float32) / 255.0

    return np.expand_dims(array, axis=0)


# ============================================================
# 8. DISEASE CLASSIFICATION
# ============================================================

def predict_disease(image, classifier, class_names):

    input_tensor = preprocess_classifier(
        image,
        classifier
    )

    predictions = classifier(
        input_tensor,
        training=False
    ).numpy()

    probabilities = np.asarray(
        predictions[0],
        dtype=np.float32
    )

    if probabilities.size != len(class_names):
        raise ValueError(
            "Number of classifier outputs does not match class_names.json."
        )

    # Apply softmax only when model outputs are not already
    # probability-like values.
    if (
        np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not np.isclose(np.sum(probabilities), 1.0, atol=0.02)
    ):
        shifted = probabilities - np.max(probabilities)
        exp_values = np.exp(shifted)
        probabilities = exp_values / np.sum(exp_values)

    class_index = int(np.argmax(probabilities))

    disease = class_names[class_index]
    confidence = float(probabilities[class_index])

    return disease, confidence, class_index, probabilities


# ============================================================
# 9. FIND NESTED EFFICIENTNET BACKBONE FOR GRAD-CAM
#
# Do NOT create a model using:
# tf.keras.Model(
#     inputs=classifier.inputs,
#     outputs=[backbone.output, classifier.output]
# )
#
# That direct graph construction caused the disconnected-output
# error in the deployed app.
# ============================================================

def tensor_rank(tensor):

    try:
        return len(tensor.shape)
    except Exception:
        return None


def find_efficientnet_backbone(classifier):

    candidates = []

    for index, layer in enumerate(classifier.layers):

        if not isinstance(layer, tf.keras.Model):
            continue

        try:
            output_rank = tensor_rank(layer.output)

            if output_rank == 2:
                candidates.append((index, layer))

        except Exception:
            continue

    if not candidates:
        raise RuntimeError(
            "Could not find a nested EfficientNet backbone. "
            "This Grad-CAM implementation expects EfficientNet "
            "to be saved as a nested Keras model."
        )

    # Prefer a nested model that contains convolutional layers.
    for index, backbone in candidates:

        has_conv = any(
            isinstance(
                layer,
                (
                    tf.keras.layers.Conv2D,
                    tf.keras.layers.DepthwiseConv2D
                )
            )
            for layer in backbone.layers
        )

        if has_conv:
            return index, backbone

    raise RuntimeError(
        "A nested model was found, but it contains no convolutional layers."
    )


def find_gradcam_layer(backbone):

    for layer in reversed(backbone.layers):

        try:
            if tensor_rank(layer.output) == 4:
                return layer
        except Exception:
            continue

    raise RuntimeError(
        "Could not find a 4D convolutional feature layer "
        "inside the EfficientNet backbone."
    )


# ============================================================
# 10. BUILD GRAD-CAM FEATURE MODEL
#
# The feature model is built using the nested backbone's own
# input and outputs. The outer classifier head is replayed
# separately during gradient calculation.
# ============================================================

@st.cache_resource(show_spinner="Preparing Grad-CAM...")
def load_gradcam_model(_classifier):

    backbone_position, backbone = find_efficientnet_backbone(
        _classifier
    )

    target_layer = find_gradcam_layer(backbone)

    feature_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=[
            target_layer.output,
            backbone.output
        ],
        name="gradcam_feature_model"
    )

    return {
        "backbone_position": backbone_position,
        "backbone": backbone,
        "target_layer": target_layer,
        "feature_model": feature_model
    }


# ============================================================
# 11. GENERATE GRAD-CAM
#
# This follows the actual forward path:
# input -> outer layers before backbone -> backbone features
# -> remaining classifier head -> selected class score.
# ============================================================

def generate_gradcam(
    image,
    class_index,
    classifier,
    gradcam_data
):

    input_tensor = preprocess_classifier(
        image,
        classifier
    )

    backbone_position = gradcam_data[
        "backbone_position"
    ]

    feature_model = gradcam_data[
        "feature_model"
    ]

    # Run all classifier layers before the nested backbone.
    x = tf.convert_to_tensor(
        input_tensor,
        dtype=tf.float32
    )

    for layer in classifier.layers[:backbone_position]:

        if isinstance(layer, tf.keras.layers.InputLayer):
            continue

        x = layer(
            x,
            training=False
        )

    # Compute the feature maps and classification score
    # inside the same GradientTape.
    with tf.GradientTape() as tape:

        feature_maps, backbone_output = feature_model(
            x,
            training=False
        )

        tape.watch(feature_maps)

        predictions = backbone_output

        # Replay the classifier head after the backbone.
        for layer in classifier.layers[backbone_position + 1:]:

            if isinstance(layer, tf.keras.layers.InputLayer):
                continue

            predictions = layer(
                predictions,
                training=False
            )

        class_score = predictions[:, class_index]

    gradients = tape.gradient(
        class_score,
        feature_maps
    )

    if gradients is None:
        raise RuntimeError(
            "Grad-CAM gradients are None. The selected feature "
            "layer is not connected to the classifier output."
        )

    gradients_np = gradients.numpy()
    feature_maps_np = feature_maps.numpy()

    if not np.all(np.isfinite(gradients_np)):
        raise RuntimeError(
            "Grad-CAM gradients contain NaN or infinite values."
        )

    # Global average pooling of gradients.
    weights = np.mean(
        gradients_np,
        axis=(1, 2),
        keepdims=True
    )

    # Weighted sum of feature maps.
    cam = np.sum(
        weights * feature_maps_np,
        axis=-1
    )[0]

    cam = np.maximum(cam, 0)

    maximum = float(np.max(cam))

    if not np.isfinite(maximum) or maximum <= 1e-10:
        raise RuntimeError(
            "Grad-CAM values are almost zero. Check the selected "
            "convolutional layer and classifier training graph."
        )

    cam = cam / maximum

    cam = cv2.resize(
        cam.astype(np.float32),
        (image.shape[1], image.shape[0]),
        interpolation=cv2.INTER_LINEAR
    )

    cam = np.clip(cam, 0.0, 1.0)

    if not np.any(cam > 1e-6):
        raise RuntimeError(
            "Grad-CAM produced an empty heatmap."
        )

    return cam


# ============================================================
# 12. CREATE GRAD-CAM OVERLAY
# ============================================================

def create_gradcam_overlay(image, cam):

    heatmap = np.uint8(
        255 * np.clip(cam, 0, 1)
    )

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        image,
        0.55,
        heatmap,
        0.45,
        0
    )

    return overlay


# ============================================================
# 13. SEGMENTATION PREPROCESSING
# ============================================================

def preprocess_segmentation(image):

    resized = cv2.resize(
        image,
        (SEGMENTATION_SIZE, SEGMENTATION_SIZE),
        interpolation=cv2.INTER_AREA
    )

    array = resized.astype(np.float32) / 255.0

    tensor = torch.from_numpy(
        array.transpose(2, 0, 1)
    ).unsqueeze(0)

    return tensor.to(DEVICE)


# ============================================================
# 14. PREDICT SEGMENTATION MASK
# ============================================================

@torch.inference_mode()
def predict_disease_mask(image, segmentation_model):

    tensor = preprocess_segmentation(image)

    output = segmentation_model(tensor)

    # The model returns logits, so convert them to probabilities.
    probabilities = torch.sigmoid(output)

    probabilities = probabilities.squeeze().cpu().numpy()

    probabilities = cv2.resize(
        probabilities.astype(np.float32),
        (image.shape[1], image.shape[0]),
        interpolation=cv2.INTER_LINEAR
    )

    mask = (
        probabilities >= SEGMENTATION_THRESHOLD
    ).astype(np.uint8)

    return mask, probabilities


# ============================================================
# 15. APPROXIMATE LEAF MASK
#
# This HSV mask is an approximation. It can be inaccurate
# for yellow, brown, dry, or complex backgrounds.
# ============================================================

def create_leaf_mask(image):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    )

    lower_green = np.array(
        [15, 20, 20],
        dtype=np.uint8
    )

    upper_green = np.array(
        [100, 255, 255],
        dtype=np.uint8
    )

    green_mask = cv2.inRange(
        hsv,
        lower_green,
        upper_green
    )

    # Include yellow-green leaf pixels.
    lower_yellow_green = np.array(
        [10, 25, 35],
        dtype=np.uint8
    )

    upper_yellow_green = np.array(
        [45, 255, 255],
        dtype=np.uint8
    )

    yellow_mask = cv2.inRange(
        hsv,
        lower_yellow_green,
        upper_yellow_green
    )

    leaf_mask = cv2.bitwise_or(
        green_mask,
        yellow_mask
    )

    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    leaf_mask = cv2.morphologyEx(
        leaf_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    leaf_mask = cv2.morphologyEx(
        leaf_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    return (leaf_mask > 0).astype(np.uint8)


# ============================================================
# 16. DISEASE SEVERITY ESTIMATION
#
# Severity = diseased pixels inside estimated leaf region /
#            estimated leaf pixels * 100
#
# This is meaningful only when the U-Net was trained to
# segment diseased regions, not the whole leaf.
# ============================================================

def calculate_severity(disease_mask, leaf_mask):

    diseased_pixels = np.logical_and(
        disease_mask > 0,
        leaf_mask > 0
    )

    leaf_pixels = leaf_mask > 0

    total_leaf_pixels = int(
        np.sum(leaf_pixels)
    )

    if total_leaf_pixels == 0:
        return 0.0

    affected_pixels = int(
        np.sum(diseased_pixels)
    )

    severity = (
        affected_pixels / total_leaf_pixels
    ) * 100.0

    return float(
        np.clip(severity, 0, 100)
    )


def severity_category(severity):

    if severity < 5:
        return "Very Low"

    if severity < 15:
        return "Low"

    if severity < 30:
        return "Moderate"

    if severity < 50:
        return "High"

    return "Very High"


# ============================================================
# 17. SEGMENTATION VISUALIZATION
# ============================================================

def create_segmentation_overlay(image, mask):

    overlay = image.copy()

    # Red marks predicted diseased pixels.
    overlay[mask > 0] = (
        0.55 * overlay[mask > 0]
        + 0.45 * np.array([255, 0, 0])
    ).astype(np.uint8)

    return overlay


# ============================================================
# 18. DISEASE-SPECIFIC RECOMMENDED ACTIONS
#
# These are general crop-monitoring and management actions.
# They are not pesticide recommendations.
# ============================================================

DISEASE_ACTIONS = {

    "bacterial_leaf_blight": [
        "Inspect nearby plants for water-soaked lesions and leaf blight symptoms.",
        "Avoid excessive nitrogen application.",
        "Maintain proper field drainage and monitor water movement between plots.",
        "Use resistant or tolerant rice varieties in future planting where suitable."
    ],

    "bacterial_leaf_streak": [
        "Inspect nearby leaves for narrow, translucent streaks.",
        "Avoid unnecessary movement of contaminated plant material between fields.",
        "Maintain balanced nutrient management.",
        "Monitor the crop regularly for symptom spread."
    ],

    "bacterial_panicle_blight": [
        "Inspect panicles across the field for discoloration and poor grain filling.",
        "Monitor crop condition during flowering and grain development.",
        "Use healthy seed and suitable resistant varieties in future seasons.",
        "Seek local agricultural guidance to confirm the diagnosis."
    ],

    "black_stem_borer": [
        "Inspect stems for borer entry holes and internal damage.",
        "Check for dead hearts and whiteheads in affected patches.",
        "Remove and properly manage heavily damaged crop residues after harvest.",
        "Monitor field margins and nearby plants for further symptoms."
    ],

    "blast": [
        "Inspect leaves and neck regions for typical blast lesions.",
        "Avoid excessive nitrogen fertilization.",
        "Maintain balanced crop nutrition and suitable water management.",
        "Use locally recommended resistant varieties in future planting."
    ],

    "brown_spot": [
        "Inspect leaves for oval brown lesions with yellow halos.",
        "Maintain balanced soil fertility, particularly where nutrient deficiency is suspected.",
        "Use healthy seed and suitable varieties.",
        "Monitor disease development during humid conditions."
    ],

    "downy_mildew": [
        "Inspect young leaves and growing points for abnormal growth and discoloration.",
        "Remove severely affected plants where practical.",
        "Improve field aeration and avoid prolonged excessive moisture.",
        "Confirm symptoms with a local agricultural expert."
    ],

    "hispa": [
        "Inspect leaves for scraping, windowing, and feeding damage.",
        "Check both sides of leaves for adult beetles and grubs.",
        "Monitor field edges and nearby plants for increasing damage.",
        "Maintain regular field scouting, especially during early crop growth."
    ],

    "leaf_roller": [
        "Inspect folded or rolled leaves for larvae and feeding damage.",
        "Check leaves for scraping and transparent feeding patches.",
        "Monitor the crop regularly for new rolled leaves.",
        "Avoid unnecessary disturbance of beneficial insects."
    ],

    "normal": [
        "No disease was identified by the classifier.",
        "Continue regular field monitoring.",
        "Maintain balanced irrigation and nutrient management.",
        "Recheck the crop if new symptoms appear."
    ],

    "tungro": [
        "Inspect plants for yellow-orange discoloration and stunted growth.",
        "Check for leafhoppers and symptoms in nearby plants.",
        "Remove severely affected plants where locally recommended.",
        "Use resistant varieties and healthy seedlings in future planting."
    ],

    "white_stem_borer": [
        "Inspect stems for borer damage and dead-heart or whitehead symptoms.",
        "Check affected plants and nearby patches for signs of larvae.",
        "Manage crop residues appropriately after harvest.",
        "Monitor the field regularly for new damage."
    ],

    "yellow_stem_borer": [
        "Inspect stems for borer entry holes and internal feeding damage.",
        "Look for dead hearts during vegetative growth and whiteheads later.",
        "Monitor affected patches and field margins.",
        "Use locally recommended integrated crop-management practices."
    ]
}


def get_disease_actions(disease):

    return DISEASE_ACTIONS.get(
        disease,
        [
            "Inspect the plant and nearby crop for visible symptoms.",
            "Monitor the affected area regularly.",
            "Confirm the result with a local agricultural expert."
        ]
    )


# ============================================================
# 19. DISPLAY MODEL RESULTS
# ============================================================

def display_results(
    image,
    classifier,
    class_names,
    segmentation_model
):

    # ---------------- Classification ----------------

    disease, confidence, class_index, probabilities = (
        predict_disease(
            image,
            classifier,
            class_names
        )
    )

    st.subheader("1. Disease Classification")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Uploaded Paddy Leaf",
            use_container_width=True
        )

    with col2:
        st.metric(
            "Predicted Disease",
            disease.replace("_", " ").title()
        )

        st.metric(
            "Model Score",
            f"{confidence * 100:.2f}%"
        )

        st.caption(
            "The score is the classifier output. "
            "It should not be interpreted as calibrated probability "
            "unless calibration has been validated."
        )

    # ---------------- Grad-CAM ----------------

    st.subheader("2. Grad-CAM Explainability")

    try:

        gradcam_data = load_gradcam_model(
            classifier
        )

        cam = generate_gradcam(
            image,
            class_index,
            classifier,
            gradcam_data
        )

        gradcam_overlay = create_gradcam_overlay(
            image,
            cam
        )

        cam_col1, cam_col2 = st.columns(2)

        with cam_col1:
            st.image(
                cam,
                caption="Grad-CAM Heatmap",
                clamp=True,
                use_container_width=True
            )

        with cam_col2:
            st.image(
                gradcam_overlay,
                caption="Grad-CAM Overlay",
                use_container_width=True
            )

        st.caption(
            "Highlighted regions indicate image areas that contributed "
            "to the selected class score. Grad-CAM is an explanation "
            "visualization, not a disease segmentation mask."
        )

    except Exception as error:

        st.warning(
            "The disease prediction is available, but Grad-CAM "
            "could not be generated."
        )

        st.code(
            f"{type(error).__name__}: {error}"
        )

        with st.expander("Grad-CAM technical details"):
            st.text(traceback.format_exc())

    # ---------------- Segmentation ----------------

    st.subheader("3. Disease Region Segmentation")

    disease_mask, mask_probabilities = predict_disease_mask(
        image,
        segmentation_model
    )

    leaf_mask = create_leaf_mask(image)

    severity = calculate_severity(
        disease_mask,
        leaf_mask
    )

    category = severity_category(
        severity
    )

    segmentation_overlay = create_segmentation_overlay(
        image,
        disease_mask
    )

    seg_col1, seg_col2, seg_col3 = st.columns(3)

    with seg_col1:
        st.image(
            disease_mask * 255,
            caption="Predicted Segmentation Mask",
            clamp=True,
            use_container_width=True
        )

    with seg_col2:
        st.image(
            segmentation_overlay,
            caption="Segmentation Overlay",
            use_container_width=True
        )

    with seg_col3:
        st.image(
            leaf_mask * 255,
            caption="Approximate Leaf Mask",
            clamp=True,
            use_container_width=True
        )

    # ---------------- Severity ----------------

    st.subheader("4. Disease Severity Estimation")

    severity_col1, severity_col2 = st.columns(2)

    with severity_col1:
        st.metric(
            "Estimated Affected Area",
            f"{severity:.2f}%"
        )

    with severity_col2:
        st.metric(
            "Severity Category",
            category
        )

    st.progress(
        int(round(severity))
    )

    st.caption(
        "Severity is estimated from the predicted disease mask "
        "intersected with an approximate HSV leaf mask. Treat this "
        "as an estimate, not a validated field measurement. It is "
        "meaningful only if the segmentation model was trained on "
        "diseased-region masks."
    )

    # ---------------- Actions ----------------

    st.subheader("5. Recommended Crop-Monitoring Actions")

    actions = get_disease_actions(disease)

    for action in actions:
        st.markdown(f"- {action}")

    # ---------------- Class scores ----------------

    with st.expander("View all class scores"):

        sorted_indices = np.argsort(
            probabilities
        )[::-1]

        for index in sorted_indices:

            st.write(
                f"**{class_names[index].replace('_', ' ').title()}**"
            )

            st.progress(
                float(probabilities[index])
            )

            st.caption(
                f"{probabilities[index] * 100:.2f}%"
            )


# ============================================================
# 20. MAIN STREAMLIT APPLICATION
# ============================================================

def main():

    st.sidebar.header("Project Information")

    st.sidebar.write(
        "**Classifier:** EfficientNet-B0"
    )

    st.sidebar.write(
        "**Explainability:** Grad-CAM"
    )

    st.sidebar.write(
        "**Segmentation:** Deep Residual U-Net"
    )

    st.sidebar.write(
        "**Classes:** 13"
    )

    st.sidebar.write(
        f"**Device:** {DEVICE}"
    )

    st.sidebar.divider()

    uploaded_file = st.file_uploader(
        "Upload a paddy leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is None:

        st.info(
            "Upload a clear paddy leaf image to begin."
        )

        return

    try:

        pil_image = Image.open(
            uploaded_file
        ).convert("RGB")

        image = np.array(
            pil_image,
            dtype=np.uint8
        )

    except Exception as error:

        st.error(
            f"Could not read the uploaded image: {error}"
        )

        return

    st.success("Image uploaded successfully.")

    if st.button(
        "Analyze Paddy Leaf",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Downloading and loading models..."
            ):

                (
                    classifier_path,
                    segmentation_path,
                    class_names_path
                ) = download_models()

                class_names = load_class_names(
                    class_names_path
                )

                classifier = load_classifier(
                    classifier_path
                )

                segmentation_model = load_segmentation_model(
                    segmentation_path
                )

            with st.spinner(
                "Analyzing the uploaded leaf..."
            ):

                display_results(
                    image,
                    classifier,
                    class_names,
                    segmentation_model
                )

        except Exception as error:

            st.error(
                "The application could not complete the analysis."
            )

            st.code(
                f"{type(error).__name__}: {error}"
            )

            with st.expander("Technical traceback"):
                st.text(traceback.format_exc())


if __name__ == "__main__":
    main()
