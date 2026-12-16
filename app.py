
import json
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

REPO_ID = "jaggu11jj/paddy-disease-models"

CLASSIFIER_FILENAME = "classifier_best.keras"
SEGMENTATION_FILENAME = "segmentation_best.pth"
CLASS_NAMES_FILENAME = "class_names.json"

# Must match your classifier training preprocessing.
CLASSIFIER_PREPROCESSING = "rescale_0_1"

CLASSIFIER_DEFAULT_SIZE = 224
SEGMENTATION_IMAGE_SIZE = 512
SEGMENTATION_THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =========================================================
# 2. DOWNLOAD MODEL FILES
# =========================================================

@st.cache_resource(show_spinner="Downloading trained models...")
def download_models():

    try:

        classifier_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=CLASSIFIER_FILENAME,
            repo_type="model"
        )

        segmentation_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=SEGMENTATION_FILENAME,
            repo_type="model"
        )

        class_names_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=CLASS_NAMES_FILENAME,
            repo_type="model"
        )

        return (
            classifier_path,
            segmentation_path,
            class_names_path
        )

    except Exception as error:

        raise RuntimeError(
            "Unable to download model files from Hugging Face. "
            "Check repository visibility, filenames and permissions."
        ) from error


# =========================================================
# 3. LOAD CLASS NAMES
# =========================================================

def load_class_names(class_names_path):

    with open(
        class_names_path,
        "r",
        encoding="utf-8"
    ) as file:

        class_names = json.load(file)

    if isinstance(class_names, list):

        names = class_names

    elif isinstance(class_names, dict):

        if all(
            isinstance(value, int)
            for value in class_names.values()
        ):

            names = [
                name
                for name, index in sorted(
                    class_names.items(),
                    key=lambda item: item[1]
                )
            ]

        else:

            raise ValueError(
                "Unsupported class_names.json format."
            )

    else:

        raise ValueError(
            "class_names.json must contain a list "
            "or class-to-index dictionary."
        )

    if not names:
        raise ValueError("No class names found.")

    if len(names) != len(set(names)):
        raise ValueError("Duplicate class names found.")

    return names


# =========================================================
# 4. DEEP RESIDUAL U-NET ARCHITECTURE
# =========================================================

class ResidualBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            3,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            3,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        if in_channels != out_channels:

            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    1,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

        else:

            self.shortcut = nn.Identity()

    def forward(self, x):

        identity = self.shortcut(x)

        out = self.relu(
            self.bn1(self.conv1(x))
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
            2,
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

        self.enc1 = ResidualBlock(in_channels, 32)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ResidualBlock(32, 64)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ResidualBlock(64, 128)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = ResidualBlock(128, 256)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = ResidualBlock(256, 512)

        self.dec4 = UpBlock(512, 256, 256)
        self.dec3 = UpBlock(256, 128, 128)
        self.dec2 = UpBlock(128, 64, 64)
        self.dec1 = UpBlock(64, 32, 32)

        self.final_conv = nn.Conv2d(
            32,
            out_channels,
            1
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

        for key in [
            "model_state_dict",
            "state_dict",
            "model"
        ]:

            if (
                key in checkpoint
                and isinstance(checkpoint[key], dict)
            ):

                return checkpoint[key]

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

    try:

        checkpoint = torch.load(
            path,
            map_location=DEVICE,
            weights_only=True
        )

    except TypeError:

        checkpoint = torch.load(
            path,
            map_location=DEVICE
        )

    state_dict = extract_state_dict(checkpoint)

    if not isinstance(state_dict, dict):

        raise ValueError(
            "Invalid segmentation checkpoint."
        )

    return clean_state_dict(state_dict)


# =========================================================
# 6. LOAD TENSORFLOW CLASSIFIER
# =========================================================

@st.cache_resource
def load_classifier():

    classifier_path, _, class_names_path = download_models()

    class_names = load_class_names(
        class_names_path
    )

    model = tf.keras.models.load_model(
        classifier_path,
        compile=False
    )

    if isinstance(model.output_shape, list):

        raise ValueError(
            "Multiple classifier outputs are not supported."
        )

    if len(model.output_shape) != 2:

        raise ValueError(
            "Expected classifier output shape "
            "(batch, number_of_classes)."
        )

    if model.output_shape[-1] != len(class_names):

        raise ValueError(
            "Classifier output count does not match class names."
        )

    return model, class_names


# =========================================================
# 7. LOAD SEGMENTATION MODEL
# =========================================================

@st.cache_resource
def load_segmentation_model():

    _, segmentation_path, _ = download_models()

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
                "Multiple classifier inputs are not supported."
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
# =========================================================

def preprocess_classifier(image, model):

    image = image.convert("RGB")

    height, width = get_classifier_image_size(model)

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
            "Unknown classifier preprocessing method."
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

    if not np.all(np.isfinite(predictions)):

        raise ValueError(
            "Classifier returned invalid predictions."
        )

    # If outputs are logits, convert them to probabilities.
    if (
        np.any(predictions < 0)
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
        predictions[predicted_index] * 100
    )

    return disease, confidence, predictions


# =========================================================
# 11. FIND NESTED EFFICIENTNET BACKBONE
# =========================================================

def find_efficientnet_backbone(classifier):

    candidates = []

    for index, layer in enumerate(classifier.layers):

        if isinstance(layer, tf.keras.Model):

            try:

                output_shape = tuple(
                    layer.output.shape
                )

                if len(output_shape) == 4:

                    candidates.append(
                        (index, layer)
                    )

            except Exception:

                continue

    if not candidates:

        raise ValueError(
            "No nested 4D feature extractor was found. "
            "Your classifier may be a flattened Functional model."
        )

    return candidates[-1]


# =========================================================
# 12. BUILD GRAPH-CONNECTED GRAD-CAM MODEL
# =========================================================

@st.cache_resource
def load_gradcam_model():

    classifier, class_names = load_classifier()

    backbone_position, backbone = find_efficientnet_backbone(
        classifier
    )

    try:

        # Use the original classifier inputs.
        # Do not use backbone.input here.

        grad_model = tf.keras.Model(
            inputs=classifier.inputs,
            outputs=[
                backbone.output,
                classifier.output
            ],
            name="paddy_gradcam_model"
        )

    except Exception as error:

        raise RuntimeError(
            "Unable to connect the backbone feature maps "
            "to the original classifier graph. "
            "Your saved model architecture must be inspected."
        ) from error

    return {
        "classifier": classifier,
        "class_names": class_names,
        "backbone": backbone,
        "backbone_position": backbone_position,
        "grad_model": grad_model
    }


# =========================================================
# 13. NORMALIZE GRAD-CAM
# =========================================================

def normalize_gradcam(cam):

    cam = np.asarray(
        cam,
        dtype=np.float32
    )

    cam = np.nan_to_num(
        cam,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    if cam.size == 0:

        raise ValueError(
            "Grad-CAM heatmap is empty."
        )

    low = float(np.min(cam))
    high = float(np.max(cam))

    if high - low < 1e-12:

        return np.zeros_like(
            cam,
            dtype=np.float32
        )

    cam = (cam - low) / (high - low)

    return np.clip(
        cam,
        0.0,
        1.0
    ).astype(np.float32)


# =========================================================
# 14. GENERATE GRAD-CAM
# =========================================================

def generate_gradcam(image, class_index):

    gradcam_data = load_gradcam_model()

    grad_model = gradcam_data["grad_model"]

    classifier = gradcam_data["classifier"]

    input_tensor = preprocess_classifier(
        image,
        classifier
    )

    # ---------------------------------------------
    # FORWARD PASS
    # ---------------------------------------------

    with tf.GradientTape() as tape:

        feature_maps, predictions = grad_model(
            input_tensor,
            training=False
        )

        if len(feature_maps.shape) != 4:

            raise ValueError(
                "Grad-CAM feature maps must be 4D. "
                f"Received {feature_maps.shape}"
            )

        if len(predictions.shape) != 2:

            raise ValueError(
                "Classifier predictions must be 2D."
            )

        number_of_classes = int(
            predictions.shape[-1]
        )

        if not 0 <= class_index < number_of_classes:

            raise ValueError(
                "Invalid Grad-CAM class index."
            )

        class_score = predictions[:, class_index]

    # ---------------------------------------------
    # GRADIENT CALCULATION
    # ---------------------------------------------

    gradients = tape.gradient(
        class_score,
        feature_maps
    )

    if gradients is None:

        raise RuntimeError(
            "Gradients are None. The feature maps are "
            "disconnected from the classifier output."
        )

    gradients = tf.cast(
        gradients,
        tf.float32
    )

    feature_maps = tf.cast(
        feature_maps,
        tf.float32
    )

    gradient_values = gradients.numpy()

    gradient_max = float(
        np.max(np.abs(gradient_values))
    )

    if (
        not np.all(np.isfinite(gradient_values))
        or gradient_max < 1e-12
    ):

        raise RuntimeError(
            "Gradients are zero or invalid. Check model "
            "architecture, preprocessing and deployed versions."
        )

    # ---------------------------------------------
    # STANDARD GRAD-CAM
    # ---------------------------------------------

    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2),
        keepdims=True
    )

    cam_tensor = tf.reduce_sum(
        feature_maps * weights,
        axis=-1
    )

    cam_tensor = tf.nn.relu(
        cam_tensor
    )

    cam = cam_tensor[0].numpy()

    # ---------------------------------------------
    # FALLBACK FOR NEAR-ZERO STANDARD CAM
    # ---------------------------------------------

    # This uses absolute gradient weights.
    # It is a gradient-magnitude fallback, not
    # mathematically standard positive-only Grad-CAM.

    if (
        not np.all(np.isfinite(cam))
        or float(np.max(cam)) < 1e-12
    ):

        absolute_weights = tf.reduce_mean(
            tf.abs(gradients),
            axis=(1, 2),
            keepdims=True
        )

        fallback_cam = tf.reduce_sum(
            tf.abs(feature_maps) * absolute_weights,
            axis=-1
        )

        fallback_cam = tf.nn.relu(
            fallback_cam
        )

        cam = fallback_cam[0].numpy()

    # ---------------------------------------------
    # VALIDATE
    # ---------------------------------------------

    if (
        not np.all(np.isfinite(cam))
        or float(np.max(cam)) < 1e-12
    ):

        raise RuntimeError(
            "Grad-CAM is almost zero. The selected feature "
            "maps are not producing a usable activation map."
        )

    # ---------------------------------------------
    # NORMALIZE
    # ---------------------------------------------

    cam = normalize_gradcam(cam)

    # ---------------------------------------------
    # RESIZE
    # ---------------------------------------------

    original_width, original_height = image.size

    cam = cv2.resize(
        cam,
        (
            original_width,
            original_height
        ),
        interpolation=cv2.INTER_CUBIC
    )

    cam = normalize_gradcam(cam)

    return cam


# =========================================================
# 15. CREATE GRAD-CAM OVERLAY
# =========================================================

def create_gradcam_overlay(image, cam):

    original = np.asarray(
        image.convert("RGB")
    ).astype(np.uint8)

    cam = cv2.resize(
        np.asarray(cam, dtype=np.float32),
        (original.shape[1], original.shape[0]),
        interpolation=cv2.INTER_LINEAR
    )

    cam = np.clip(
        cam,
        0.0,
        1.0
    )

    heatmap = np.uint8(
        cam * 255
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

    return overlay, heatmap


# =========================================================
# 16. SEGMENTATION PREPROCESSING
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

    tensor = torch.from_numpy(array)

    tensor = tensor.permute(2, 0, 1)

    tensor = tensor.unsqueeze(0)

    return tensor.to(DEVICE)


# =========================================================
# 17. DISEASE SEGMENTATION
# =========================================================

def predict_disease_mask(model, image):

    input_tensor = preprocess_segmentation(
        image
    )

    with torch.no_grad():

        logits = model(input_tensor)

        probabilities = torch.sigmoid(
            logits
        )

        mask = (
            probabilities[0, 0].cpu().numpy()
            >= SEGMENTATION_THRESHOLD
        ).astype(np.uint8)

    return mask


# =========================================================
# 18. APPROXIMATE LEAF MASK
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
        [5, 25, 25]
    )

    upper = np.array(
        [100, 255, 255]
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
# 19. DISEASE SEVERITY
# =========================================================

def calculate_severity(disease_mask, leaf_mask):

    disease_mask = cv2.resize(
        disease_mask,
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
    ) * 100

    return float(
        np.clip(severity, 0, 100)
    )


# =========================================================
# 20. SEGMENTATION OVERLAY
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

    return cv2.addWeighted(
        original,
        0.65,
        overlay,
        0.35,
        0
    )


def create_mask_image(mask):

    return (
        mask * 255
    ).astype(np.uint8)


# =========================================================
# 21. DISEASE-SPECIFIC RECOMMENDED ACTIONS
# =========================================================

DISEASE_ACTIONS = {

    "bacterial_leaf_blight": [
        "Inspect nearby plants for similar symptoms.",
        "Remove heavily affected plant material where appropriate.",
        "Avoid unnecessary movement through wet crops.",
        "Seek local agricultural guidance for field management."
    ],

    "bacterial_leaf_streak": [
        "Monitor affected leaves and nearby plants.",
        "Check whether symptoms are spreading.",
        "Maintain field hygiene.",
        "Seek local agricultural guidance."
    ],

    "bacterial_panicle_blight": [
        "Inspect panicles in nearby plants.",
        "Record affected field area and crop growth stage.",
        "Consult a local agricultural expert."
    ],

    "black_stem_borer": [
        "Inspect stems for signs of borer damage.",
        "Check nearby plants for dead hearts or damaged stems.",
        "Seek local agricultural guidance."
    ],

    "blast": [
        "Monitor leaves and panicles for additional symptoms.",
        "Check nearby areas for disease spread.",
        "Consult an agricultural expert."
    ],

    "brown_spot": [
        "Monitor affected leaves for increasing spots.",
        "Review field nutrition and crop conditions.",
        "Seek local agricultural guidance if symptoms spread."
    ],

    "downy_mildew": [
        "Inspect new leaves and nearby plants.",
        "Monitor crop conditions and disease spread.",
        "Seek confirmation from an agricultural expert."
    ],

    "hispa": [
        "Inspect leaves for scraping and feeding damage.",
        "Check nearby plants for similar insect damage.",
        "Seek local agricultural guidance."
    ],

    "leaf_roller": [
        "Inspect rolled leaves for larvae and feeding damage.",
        "Check nearby plants for additional rolled leaves.",
        "Seek local agricultural guidance."
    ],

    "normal": [
        "No disease class was predicted with the highest score.",
        "Continue regular crop monitoring.",
        "Upload a clear image if symptoms become visible."
    ],

    "tungro": [
        "Inspect nearby plants for similar symptoms.",
        "Record crop growth stage and affected field areas.",
        "Seek confirmation from a local agricultural expert."
    ],

    "white_stem_borer": [
        "Inspect stems for borer damage.",
        "Check nearby plants for dead hearts or white heads.",
        "Seek local agricultural guidance."
    ],

    "yellow_stem_borer": [
        "Inspect stems for signs of borer damage.",
        "Check for dead hearts or white heads.",
        "Seek local agricultural guidance."
    ]
}


# =========================================================
# 22. STREAMLIT USER INTERFACE
# =========================================================

st.title(
    "🌾 Paddy Leaf Disease Detection System"
)

st.write(
    "Upload a paddy leaf image to identify the disease, "
    "view Grad-CAM, inspect segmentation results, "
    "and estimate disease severity."
)

st.caption(
    "AI-assisted screening result. This is not a confirmed "
    "agricultural diagnosis."
)

st.sidebar.header(
    "Project Information"
)

st.sidebar.write(
    "Classification: TensorFlow/Keras EfficientNet-B0"
)

st.sidebar.write(
    "Segmentation: PyTorch Deep Residual U-Net"
)

st.sidebar.write(
    "Explainability: TensorFlow Grad-CAM"
)

st.sidebar.write(
    f"Execution device: {DEVICE}"
)

uploaded_file = st.file_uploader(
    "Upload a paddy leaf image",
    type=["jpg", "jpeg", "png"]
)


# =========================================================
# 23. RUN PREDICTION
# =========================================================

if uploaded_file is not None:

    try:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

    except Exception:

        st.error(
            "Unable to open the uploaded image."
        )

        st.stop()

    st.subheader(
        "Uploaded Image"
    )

    st.image(
        image,
        caption="Uploaded paddy leaf image",
        use_container_width=True
    )

    if st.button(
        "Analyze Image",
        type="primary"
    ):

        try:

            # ---------------------------------------------
            # LOAD MODELS
            # ---------------------------------------------

            with st.spinner(
                "Loading trained models..."
            ):

                classifier, class_names = load_classifier()

                segmentation_model = load_segmentation_model()

            # ---------------------------------------------
            # CLASSIFICATION
            # ---------------------------------------------

            with st.spinner(
                "Predicting paddy disease..."
            ):

                disease, confidence, probabilities = predict_disease(
                    classifier,
                    image,
                    class_names
                )

            st.subheader(
                "Disease Classification"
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
                    f"{confidence:.2f}%"
                )

            # ---------------------------------------------
            # CLASS PROBABILITIES
            # ---------------------------------------------

            with st.expander(
                "View all disease probabilities"
            ):

                probability_data = {
                    "Disease": [
                        name.replace("_", " ").title()
                        for name in class_names
                    ],
                    "Probability (%)": [
                        round(float(value) * 100, 2)
                        for value in probabilities
                    ]
                }

                st.dataframe(
                    probability_data,
                    use_container_width=True
                )

            # ---------------------------------------------
            # GRAD-CAM
            # ---------------------------------------------

            st.subheader(
                "Grad-CAM Visualization"
            )

            with st.spinner(
                "Generating Grad-CAM..."
            ):

                class_index = int(
                    np.argmax(probabilities)
                )

                cam = generate_gradcam(
                    image,
                    class_index
                )

                gradcam_overlay, gradcam_heatmap = (
                    create_gradcam_overlay(
                        image,
                        cam
                    )
                )

            col1, col2, col3 = st.columns(3)

            with col1:

                st.image(
                    image,
                    caption="Original image",
                    use_container_width=True
                )

            with col2:

                st.image(
                    gradcam_heatmap,
                    caption="Grad-CAM heatmap",
                    use_container_width=True
                )

            with col3:

                st.image(
                    gradcam_overlay,
                    caption="Grad-CAM overlay",
                    use_container_width=True
                )

            # ---------------------------------------------
            # SEGMENTATION
            # ---------------------------------------------

            with st.spinner(
                "Generating disease segmentation..."
            ):

                disease_mask = predict_disease_mask(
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

            st.subheader(
                "Segmentation Results"
            )

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    create_mask_image(disease_mask),
                    caption="Predicted disease-region mask",
                    use_container_width=True
                )

            with col2:

                st.image(
                    segmentation_overlay,
                    caption="Disease-region overlay",
                    use_container_width=True
                )

            # ---------------------------------------------
            # LEAF MASK
            # ---------------------------------------------

            with st.expander(
                "View approximate leaf mask"
            ):

                st.image(
                    create_mask_image(leaf_mask),
                    caption="HSV-based approximate leaf mask",
                    use_container_width=True
                )

            # ---------------------------------------------
            # SEVERITY
            # ---------------------------------------------

            st.subheader(
                "Disease Severity Analysis"
            )

            if severity is not None:

                st.metric(
                    "Estimated Disease Severity",
                    f"{severity:.2f}%"
                )

                st.progress(
                    int(round(severity))
                )

                st.caption(
                    "Estimated percentage of leaf-mask pixels "
                    "covered by the predicted disease mask. "
                    "Accuracy depends on segmentation and leaf-mask quality."
                )

            else:

                st.warning(
                    "Could not identify the leaf region. "
                    "Severity could not be calculated."
                )

            # ---------------------------------------------
            # RECOMMENDED ACTIONS
            # ---------------------------------------------

            st.subheader(
                "Recommended Actions"
            )

            actions = DISEASE_ACTIONS.get(
                disease,
                [
                    "Consult a local agricultural expert "
                    "for confirmation."
                ]
            )

            for action in actions:

                st.write(
                    "•", action
                )

            st.success(
                "Image analysis completed successfully."
            )

        except Exception as error:

            st.error(
                "The application encountered an error. "
                "Check model architecture, checkpoints "
                "and preprocessing."
            )

            st.exception(error)


# =========================================================
# 24. FOOTER
# =========================================================

st.divider()

st.caption(
    "Final-year project: Paddy Disease Detection using "
    "EfficientNet-B0, Grad-CAM and Deep Residual U-Net."
)
