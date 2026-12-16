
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

from PIL import Image
from huggingface_hub import hf_hub_download


# =========================================================
# 1. APPLICATION CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Paddy Disease Detection",
    page_icon="🌾",
    layout="wide"
)

# Hugging Face repository
HF_REPO_ID = "jaggu11jj/paddy-disease-models"

CLASSIFIER_FILE = "classifier_best.keras"
SEGMENTATION_FILE = "segmentation_best.pth"
CLASS_NAMES_FILE = "class_names.json"

# Local fallback directory (optional)
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

CLASSIFIER_PATH = MODEL_DIR / CLASSIFIER_FILE
SEGMENTATION_PATH = MODEL_DIR / SEGMENTATION_FILE
CLASS_NAMES_PATH = MODEL_DIR / CLASS_NAMES_FILE

# MUST match classifier training preprocessing
CLASSIFIER_PREPROCESSING = "rescale_0_1"

CLASSIFIER_DEFAULT_SIZE = 224

SEGMENTATION_IMAGE_SIZE = 512
SEGMENTATION_THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =========================================================
# 2. HUGGING FACE MODEL DOWNLOAD
# =========================================================

def get_huggingface_token():

    token = os.environ.get("HF_TOKEN")

    try:
        if not token:
            token = st.secrets.get("HF_TOKEN", None)
    except Exception:
        pass

    return token or None


@st.cache_resource(show_spinner="Downloading trained models from Hugging Face...")
def download_models():

    token = get_huggingface_token()

    downloaded_paths = {}

    model_files = {
        "classifier": CLASSIFIER_FILE,
        "segmentation": SEGMENTATION_FILE,
        "classes": CLASS_NAMES_FILE
    }

    for key, filename in model_files.items():

        local_path = MODEL_DIR / filename

        # First use an existing local model if available.
        if local_path.exists():

            downloaded_paths[key] = str(local_path)
            continue

        # Otherwise download from Hugging Face.
        downloaded_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=filename,
            token=token
        )

        downloaded_paths[key] = downloaded_path

    return downloaded_paths


# =========================================================
# 3. LOAD CLASS NAMES
# =========================================================

@st.cache_data
def load_class_names(class_names_path):

    with open(
        class_names_path,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    if isinstance(data, list):

        names = data

    elif isinstance(data, dict):

        if "class_names" in data:

            names = data["class_names"]

        elif "classes" in data:

            names = data["classes"]

        else:

            names = list(data.keys())

    else:

        raise ValueError(
            "Unsupported class_names.json format."
        )

    names = [str(name) for name in names]

    if not names:

        raise ValueError(
            "No class names were found."
        )

    if len(names) != len(set(names)):

        raise ValueError(
            "Duplicate class names detected."
        )

    return names


# =========================================================
# 4. DEEP RESIDUAL U-NET ARCHITECTURE
#
# IMPORTANT:
# This is your ORIGINAL local architecture.
# It must match the architecture used during training.
# =========================================================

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

        self.relu = nn.ReLU(inplace=True)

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

        out = self.relu(
            self.bn1(
                self.conv1(x)
            )
        )

        out = self.bn2(
            self.conv2(out)
        )

        out = out + identity

        return self.relu(out)


class UpBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels
    ):

        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2
        )

        self.residual = ResidualBlock(
            out_channels + skip_channels,
            out_channels
        )

    def forward(self, x, skip):

        x = self.up(x)

        if x.shape[2:] != skip.shape[2:]:

            x = F.interpolate(
                x,
                size=skip.shape[2:],
                mode="bilinear",
                align_corners=False
            )

        x = torch.cat(
            [x, skip],
            dim=1
        )

        return self.residual(x)


class DeepResidualUNet(nn.Module):

    def __init__(
        self,
        in_channels=3,
        out_channels=1
    ):

        super().__init__()

        self.enc1 = ResidualBlock(
            in_channels, 32
        )

        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ResidualBlock(
            32, 64
        )

        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ResidualBlock(
            64, 128
        )

        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = ResidualBlock(
            128, 256
        )

        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = ResidualBlock(
            256, 512
        )

        self.dec4 = UpBlock(
            512, 256, 256
        )

        self.dec3 = UpBlock(
            256, 128, 128
        )

        self.dec2 = UpBlock(
            128, 64, 64
        )

        self.dec1 = UpBlock(
            64, 32, 32
        )

        self.final_conv = nn.Conv2d(
            32,
            out_channels,
            kernel_size=1
        )

    def forward(self, x):

        e1 = self.enc1(x)

        e2 = self.enc2(
            self.pool1(e1)
        )

        e3 = self.enc3(
            self.pool2(e2)
        )

        e4 = self.enc4(
            self.pool3(e3)
        )

        b = self.bottleneck(
            self.pool4(e4)
        )

        d4 = self.dec4(b, e4)

        d3 = self.dec3(d4, e3)

        d2 = self.dec2(d3, e2)

        d1 = self.dec1(d2, e1)

        return self.final_conv(d1)


# =========================================================
# 5. PYTORCH CHECKPOINT UTILITIES
# =========================================================

def extract_state_dict(checkpoint):

    if isinstance(checkpoint, dict):

        for key in (
            "model_state_dict",
            "state_dict",
            "model"
        ):

            if (
                key in checkpoint
                and isinstance(checkpoint[key], dict)
            ):

                return checkpoint[key]

    if not isinstance(checkpoint, dict):

        raise ValueError(
            "Invalid segmentation checkpoint."
        )

    return checkpoint


def clean_state_dict(state_dict):

    cleaned = {}

    for key, value in state_dict.items():

        while key.startswith("module."):

            key = key[len("module."):]

        while key.startswith("_orig_mod."):

            key = key[len("_orig_mod."):]

        cleaned[key] = value

    return cleaned


def load_checkpoint(path):

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Segmentation checkpoint not found: {path}"
        )

    try:

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

    except TypeError:

        checkpoint = torch.load(
            path,
            map_location="cpu"
        )

    state_dict = extract_state_dict(checkpoint)

    return clean_state_dict(state_dict)


# =========================================================
# 6. LOAD TENSORFLOW CLASSIFIER
# =========================================================

@st.cache_resource(show_spinner="Loading EfficientNet-B0 classifier...")
def load_classifier(classifier_path):

    model = tf.keras.models.load_model(
        classifier_path,
        compile=False
    )

    if len(model.inputs) != 1:

        raise ValueError(
            "Expected a classifier with one input."
        )

    if len(model.output_shape) != 2:

        raise ValueError(
            "Expected classifier output shape (batch, classes)."
        )

    return model


# =========================================================
# 7. LOAD PYTORCH SEGMENTATION MODEL
# =========================================================

@st.cache_resource(show_spinner="Loading Deep Residual U-Net...")
def load_segmentation_model(segmentation_path):

    model = DeepResidualUNet(
        in_channels=3,
        out_channels=1
    )

    state_dict = load_checkpoint(
        segmentation_path
    )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.to(DEVICE)

    model.eval()

    return model


# =========================================================
# 8. CLASSIFIER INPUT SIZE
# =========================================================

def get_classifier_image_size(model):

    input_shape = model.input_shape

    if isinstance(input_shape, list):

        if len(input_shape) != 1:

            raise ValueError(
                "Multiple classifier inputs are unsupported."
            )

        input_shape = input_shape[0]

    height = input_shape[1]
    width = input_shape[2]

    if height is None or width is None:

        return (
            CLASSIFIER_DEFAULT_SIZE,
            CLASSIFIER_DEFAULT_SIZE
        )

    return int(height), int(width)


# =========================================================
# 9. CLASSIFIER PREPROCESSING
#
# Must match your EfficientNet-B0 training notebook.
# =========================================================

def preprocess_classifier(image, model):

    image = image.convert("RGB")

    height, width = get_classifier_image_size(
        model
    )

    image = image.resize(
        (width, height),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(
        image,
        dtype=np.float32
    )

    if CLASSIFIER_PREPROCESSING == "rescale_0_1":

        array = array / 255.0

    elif CLASSIFIER_PREPROCESSING == "raw_0_255":

        pass

    elif CLASSIFIER_PREPROCESSING == "imagenet":

        array = array / 255.0

        mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32
        )

        std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32
        )

        array = (array - mean) / std

    else:

        raise ValueError(
            "Unknown classifier preprocessing."
        )

    array = np.expand_dims(
        array,
        axis=0
    )

    return tf.convert_to_tensor(
        array,
        dtype=tf.float32
    )


# =========================================================
# 10. DISEASE CLASSIFICATION
# =========================================================

def predict_disease(model, image, class_names):

    input_tensor = preprocess_classifier(
        image,
        model
    )

    predictions = model(
        input_tensor,
        training=False
    )

    predictions = np.asarray(
        predictions.numpy()[0],
        dtype=np.float32
    )

    if predictions.size != len(class_names):

        raise ValueError(
            "Classifier output count does not match class names."
        )

    if not np.all(np.isfinite(predictions)):

        raise ValueError(
            "Classifier produced invalid predictions."
        )

    # Convert logits into probabilities if required.
    if (
        np.any(predictions < 0)
        or np.any(predictions > 1)
        or not np.isclose(
            np.sum(predictions),
            1.0,
            atol=1e-3
        )
    ):

        predictions = tf.nn.softmax(
            predictions
        ).numpy()

    predicted_index = int(
        np.argmax(predictions)
    )

    disease = class_names[predicted_index]

    confidence = float(
        predictions[predicted_index]
    )

    return (
        disease,
        confidence,
        predicted_index,
        predictions
    )


# =========================================================
# 11. FIND GRAD-CAM CONVOLUTIONAL LAYER
# =========================================================

def find_gradcam_layer(model):

    for layer in reversed(model.layers):

        try:

            output_shape = layer.output.shape

            if len(output_shape) == 4:

                return layer

        except (AttributeError, ValueError):

            continue

    raise ValueError(
        f"No convolutional feature layer found in {model.name}."
    )


# =========================================================
# 12. BUILD GRAD-CAM MODEL
#
# Supports nested EfficientNet and direct models.
# =========================================================

@st.cache_resource(show_spinner="Preparing Grad-CAM...")
def load_gradcam_model(_classifier):

    backbone = None
    backbone_position = None

    # Find nested Keras backbone.
    for index, layer in enumerate(_classifier.layers):

        if isinstance(layer, tf.keras.Model):

            try:

                find_gradcam_layer(layer)

                backbone = layer
                backbone_position = index

                break

            except ValueError:

                continue

    # Nested backbone
    if backbone is not None:

        target_layer = find_gradcam_layer(
            backbone
        )

        feature_model = tf.keras.Model(
            inputs=backbone.input,
            outputs=[
                target_layer.output,
                backbone.output
            ],
            name="gradcam_feature_model"
        )

        return {
            "mode": "nested",
            "classifier": _classifier,
            "feature_model": feature_model,
            "backbone_position": backbone_position,
            "target_layer": target_layer.name
        }

    # Direct classifier
    target_layer = find_gradcam_layer(
        _classifier
    )

    grad_model = tf.keras.Model(
        inputs=_classifier.inputs,
        outputs=[
            target_layer.output,
            _classifier.output
        ],
        name="direct_gradcam_model"
    )

    return {
        "mode": "direct",
        "classifier": _classifier,
        "grad_model": grad_model,
        "target_layer": target_layer.name
    }


# =========================================================
# 13. GENERATE GRAD-CAM
# =========================================================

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

    with tf.GradientTape() as tape:

        # ---------------------------------------------
        # NESTED EFFICIENTNET
        # ---------------------------------------------

        if gradcam_data["mode"] == "nested":

            backbone_position = gradcam_data[
                "backbone_position"
            ]

            feature_model = gradcam_data[
                "feature_model"
            ]

            x = input_tensor

            # Run layers before the backbone.
            for layer in classifier.layers[:backbone_position]:

                if isinstance(
                    layer,
                    tf.keras.layers.InputLayer
                ):

                    continue

                x = layer(
                    x,
                    training=False
                )

            # Extract feature maps and backbone output.
            conv_outputs, backbone_outputs = feature_model(
                x,
                training=False
            )

            tape.watch(conv_outputs)

            # Replay classifier head.
            predictions = backbone_outputs

            for layer in classifier.layers[
                backbone_position + 1:
            ]:

                if isinstance(
                    layer,
                    tf.keras.layers.InputLayer
                ):

                    continue

                predictions = layer(
                    predictions,
                    training=False
                )

        # ---------------------------------------------
        # DIRECT CLASSIFIER
        # ---------------------------------------------

        else:

            grad_model = gradcam_data["grad_model"]

            conv_outputs, predictions = grad_model(
                input_tensor,
                training=False
            )

            tape.watch(conv_outputs)

        # Validate class index.
        number_of_classes = int(
            predictions.shape[-1]
        )

        if not 0 <= int(class_index) < number_of_classes:

            raise ValueError(
                "Invalid Grad-CAM class index."
            )

        class_score = predictions[:, int(class_index)]

    # ---------------------------------------------
    # GRADIENTS
    # ---------------------------------------------

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:

        raise RuntimeError(
            "Grad-CAM gradients are None. "
            "Check classifier architecture and graph connectivity."
        )

    # ---------------------------------------------
    # GRAD-CAM WEIGHTS
    # ---------------------------------------------

    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2),
        keepdims=True
    )

    cam_tensor = tf.reduce_sum(
        conv_outputs * weights,
        axis=-1
    )

    cam_tensor = tf.nn.relu(
        cam_tensor
    )

    cam = cam_tensor[0].numpy()

    cam = np.asarray(
        cam,
        dtype=np.float32
    )

    if cam.ndim != 2:

        raise ValueError(
            f"Invalid Grad-CAM dimensions: {cam.shape}"
        )

    if not np.all(np.isfinite(cam)):

        raise ValueError(
            "Grad-CAM contains invalid values."
        )

    # Normalize.
    cam_min = float(np.min(cam))
    cam_max = float(np.max(cam))

    cam = cam - cam_min

    if cam_max > cam_min:

        cam = cam / (cam_max - cam_min)

    else:

        raise RuntimeError(
            "Grad-CAM heatmap is zero. Check the selected "
            "convolutional layer and classifier architecture."
        )

    # Resize to original image dimensions.
    original_width, original_height = image.size

    cam = cv2.resize(
        cam,
        (original_width, original_height),
        interpolation=cv2.INTER_LINEAR
    )

    cam = np.clip(
        cam,
        0.0,
        1.0
    )

    if not np.any(cam > 1e-6):

        raise RuntimeError(
            "Grad-CAM produced an empty heatmap."
        )

    return cam


# =========================================================
# 14. GRAD-CAM OVERLAY
# =========================================================

def create_gradcam_overlay(image, cam):

    original = np.asarray(
        image.convert("RGB")
    ).astype(np.uint8)

    heatmap = np.uint8(
        np.clip(cam, 0, 1) * 255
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
        original,
        0.55,
        heatmap,
        0.45,
        0
    )

    return overlay


# =========================================================
# 15. SEGMENTATION PREPROCESSING
# =========================================================

def preprocess_segmentation(image):

    image = image.convert("RGB")

    image = image.resize(
        (
            SEGMENTATION_IMAGE_SIZE,
            SEGMENTATION_IMAGE_SIZE
        ),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    tensor = torch.from_numpy(
        array
    )

    tensor = tensor.permute(
        2, 0, 1
    )

    tensor = tensor.unsqueeze(0)

    return tensor.to(DEVICE)


# =========================================================
# 16. DISEASE SEGMENTATION
# =========================================================

@torch.inference_mode()
def predict_disease_mask(model, image):

    input_tensor = preprocess_segmentation(
        image
    )

    logits = model(
        input_tensor
    )

    probabilities = torch.sigmoid(
        logits
    )

    probabilities = probabilities[0, 0].cpu().numpy()

    mask = (
        probabilities >= SEGMENTATION_THRESHOLD
    ).astype(np.uint8)

    return mask, probabilities


# =========================================================
# 17. APPROXIMATE LEAF MASK
# =========================================================

def create_approximate_leaf_mask(image):

    rgb = np.asarray(
        image.convert("RGB")
    )

    hsv = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2HSV
    )

    lower = np.array(
        [5, 25, 25],
        dtype=np.uint8
    )

    upper = np.array(
        [100, 255, 255],
        dtype=np.uint8
    )

    mask = cv2.inRange(
        hsv,
        lower,
        upper
    )

    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    if count > 1:

        largest = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )

        mask = np.where(
            labels == largest,
            255,
            0
        ).astype(np.uint8)

    return (
        mask > 0
    ).astype(np.uint8)


# =========================================================
# 18. DISEASE SEVERITY
# =========================================================

def calculate_severity(disease_mask, leaf_mask):

    disease_mask = cv2.resize(
        disease_mask.astype(np.uint8),
        (
            leaf_mask.shape[1],
            leaf_mask.shape[0]
        ),
        interpolation=cv2.INTER_NEAREST
    )

    disease_pixels = np.logical_and(
        disease_mask > 0,
        leaf_mask > 0
    ).sum()

    leaf_pixels = (
        leaf_mask > 0
    ).sum()

    if leaf_pixels == 0:

        return None

    severity = (
        disease_pixels / leaf_pixels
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


# =========================================================
# 19. SEGMENTATION VISUALIZATION
# =========================================================

def create_segmentation_overlay(image, disease_mask):

    original = np.asarray(
        image.convert("RGB").resize(
            (
                SEGMENTATION_IMAGE_SIZE,
                SEGMENTATION_IMAGE_SIZE
            ),
            Image.Resampling.BILINEAR
        )
    ).astype(np.uint8)

    mask = disease_mask > 0

    overlay = original.copy()

    overlay[mask] = [
        255, 0, 0
    ]

    result = cv2.addWeighted(
        original,
        0.65,
        overlay,
        0.35,
        0
    )

    return result


def create_mask_image(mask):

    return (
        mask.astype(np.uint8) * 255
    )


# =========================================================
# 20. DISEASE-SPECIFIC RECOMMENDED ACTIONS
# =========================================================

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


# =========================================================
# 21. DISPLAY CLASSIFICATION RESULTS
# =========================================================

def display_classification(
    image,
    classifier,
    class_names
):

    disease, confidence, class_index, probabilities = (
        predict_disease(
            classifier,
            image,
            class_names
        )
    )

    st.subheader(
        "1. Disease Classification"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Predicted Disease",
            disease.replace("_", " ").title()
        )

    with col2:

        st.metric(
            "Classification Confidence",
            f"{confidence * 100:.2f}%"
        )

    st.caption(
        "The displayed score is the classifier output. "
        "It should not be interpreted as calibrated confidence "
        "unless calibration has been validated."
    )

    with st.expander(
        "View all disease probabilities"
    ):

        sorted_indices = np.argsort(
            probabilities
        )[::-1]

        for index in sorted_indices:

            name = class_names[index].replace(
                "_", " "
            ).title()

            value = float(
                probabilities[index]
            )

            st.write(f"**{name}**")

            st.progress(
                float(np.clip(value, 0, 1))
            )

            st.caption(
                f"{value * 100:.2f}%"
            )

    return disease, class_index, confidence


# =========================================================
# 22. DISPLAY GRAD-CAM
# =========================================================

def display_gradcam(
    image,
    classifier,
    class_index
):

    st.subheader(
        "2. Grad-CAM Explainability"
    )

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

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                image,
                caption="Original Leaf Image",
                use_container_width=True
            )

        with col2:

            st.image(
                gradcam_overlay,
                caption="Grad-CAM Heatmap Overlay",
                use_container_width=True
            )

        st.caption(
            "Highlighted regions indicate areas that contributed "
            "to the predicted class score. Grad-CAM is not a "
            "disease segmentation mask."
        )

    except Exception as error:

        st.warning(
            "Classification succeeded, but Grad-CAM "
            "could not be generated."
        )

        st.error(
            f"{type(error).__name__}: {error}"
        )

        with st.expander(
            "Grad-CAM technical details"
        ):

            st.code(
                traceback.format_exc()
            )


# =========================================================
# 23. DISPLAY SEGMENTATION AND SEVERITY
# =========================================================

def display_segmentation(
    image,
    segmentation_model
):

    st.subheader(
        "3. Disease Region Segmentation"
    )

    disease_mask, mask_probabilities = predict_disease_mask(
        segmentation_model,
        image
    )

    resized_image = image.resize(
        (
            SEGMENTATION_IMAGE_SIZE,
            SEGMENTATION_IMAGE_SIZE
        ),
        Image.Resampling.BILINEAR
    )

    leaf_mask = create_approximate_leaf_mask(
        resized_image
    )

    severity = calculate_severity(
        disease_mask,
        leaf_mask
    )

    segmentation_overlay = create_segmentation_overlay(
        image,
        disease_mask
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.image(
            create_mask_image(disease_mask),
            caption="Predicted Disease Mask",
            use_container_width=True
        )

    with col2:

        st.image(
            segmentation_overlay,
            caption="Disease Segmentation Overlay",
            use_container_width=True
        )

    with col3:

        st.image(
            create_mask_image(leaf_mask),
            caption="Approximate Leaf Mask",
            use_container_width=True
        )

    st.subheader(
        "4. Disease Severity Analysis"
    )

    if severity is None:

        st.warning(
            "The leaf region could not be identified. "
            "Severity cannot be calculated."
        )

    else:

        category = severity_category(
            severity
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Estimated Disease Severity",
                f"{severity:.2f}%"
            )

        with col2:

            st.metric(
                "Severity Category",
                category
            )

        st.progress(
            int(round(severity))
        )

        st.caption(
            "Severity = diseased pixels inside the estimated "
            "leaf region / total estimated leaf pixels × 100. "
            "This is an approximate result and depends on "
            "the segmentation and leaf-mask quality."
        )

    return severity


# =========================================================
# 24. DISPLAY RECOMMENDED ACTIONS
# =========================================================

def display_recommended_actions(disease):

    st.subheader(
        "5. Recommended Actions"
    )

    actions = get_disease_actions(
        disease
    )

    for action in actions:

        st.markdown(
            f"- {action}"
        )

    st.caption(
        "These are general crop-monitoring actions, "
        "not pesticide recommendations."
    )


# =========================================================
# 25. MAIN APPLICATION
# =========================================================

def main():

    st.title(
        "🌾 Paddy Leaf Disease Detection System"
    )

    st.write(
        "Upload a paddy leaf image to identify its disease, "
        "view Grad-CAM explainability, inspect disease "
        "segmentation, and estimate disease severity."
    )

    st.caption(
        "AI-assisted screening result. This is not a "
        "confirmed agricultural diagnosis."
    )

    # Sidebar
    st.sidebar.header(
        "Project Information"
    )

    st.sidebar.write(
        "Classification: EfficientNet-B0"
    )

    st.sidebar.write(
        "Explainability: Grad-CAM"
    )

    st.sidebar.write(
        "Segmentation: Deep Residual U-Net"
    )

    st.sidebar.write(
        "Disease classes: 13"
    )

    st.sidebar.write(
        f"Execution device: {DEVICE}"
    )

    st.sidebar.divider()

    st.sidebar.write(
        f"Hugging Face repository: {HF_REPO_ID}"
    )

    # Image upload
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

        image = Image.open(
            uploaded_file
        ).convert("RGB")

    except Exception as error:

        st.error(
            f"Unable to open uploaded image: {error}"
        )

        return

    st.subheader(
        "Uploaded Image"
    )

    st.image(
        image,
        caption="Uploaded Paddy Leaf",
        use_container_width=True
    )

    if st.button(
        "Analyze Paddy Leaf",
        type="primary",
        use_container_width=True
    ):

        try:

            # -----------------------------------------
            # DOWNLOAD MODEL FILES
            # -----------------------------------------

            with st.spinner(
                "Downloading model files from Hugging Face..."
            ):

                model_paths = download_models()

            # -----------------------------------------
            # LOAD CLASS NAMES
            # -----------------------------------------

            with st.spinner(
                "Loading disease classes..."
            ):

                class_names = load_class_names(
                    model_paths["classes"]
                )

            # -----------------------------------------
            # LOAD CLASSIFIER
            # -----------------------------------------

            with st.spinner(
                "Loading EfficientNet-B0 classifier..."
            ):

                classifier = load_classifier(
                    model_paths["classifier"]
                )

            if classifier.output_shape[-1] != len(class_names):

                raise ValueError(
                    "Classifier output count does not match "
                    "the number of disease classes."
                )

            # -----------------------------------------
            # LOAD SEGMENTATION MODEL
            # -----------------------------------------

            with st.spinner(
                "Loading Deep Residual U-Net..."
            ):

                segmentation_model = load_segmentation_model(
                    model_paths["segmentation"]
                )

            # -----------------------------------------
            # CLASSIFICATION
            # -----------------------------------------

            with st.spinner(
                "Predicting paddy disease..."
            ):

                disease, class_index, confidence = (
                    display_classification(
                        image,
                        classifier,
                        class_names
                    )
                )

            # -----------------------------------------
            # GRAD-CAM
            # -----------------------------------------

            with st.spinner(
                "Generating Grad-CAM..."
            ):

                display_gradcam(
                    image,
                    classifier,
                    class_index
                )

            # -----------------------------------------
            # SEGMENTATION AND SEVERITY
            # -----------------------------------------

            with st.spinner(
                "Generating disease segmentation..."
            ):

                severity = display_segmentation(
                    image,
                    segmentation_model
                )

            # -----------------------------------------
            # DISEASE ACTIONS
            # -----------------------------------------

            display_recommended_actions(
                disease
            )

            st.success(
                "Image analysis completed successfully."
            )

        except Exception as error:

            st.error(
                "The application could not complete the analysis."
            )

            st.code(
                f"{type(error).__name__}: {error}"
            )

            with st.expander(
                "Technical traceback"
            ):

                st.code(
                    traceback.format_exc()
                )

    # Footer
    st.divider()

    st.caption(
        "Final-year project: Paddy Disease Detection using "
        "EfficientNet-B0, Grad-CAM and Deep Residual U-Net."
    )


if __name__ == "__main__":

    main()
