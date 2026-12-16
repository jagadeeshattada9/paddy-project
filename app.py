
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

# These settings MUST match the training notebooks.
CLASSIFIER_PREPROCESSING = "rescale_0_1"

CLASSIFIER_DEFAULT_SIZE = 224
SEGMENTATION_IMAGE_SIZE = 512
SEGMENTATION_THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =========================================================
# 2. DOWNLOAD MODELS FROM HUGGING FACE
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
            "Could not download the trained models from Hugging Face.\n\n"
            f"Repository: {REPO_ID}\n"
            "Check that the repository is public and contains:\n"
            f"- {CLASSIFIER_FILENAME}\n"
            f"- {SEGMENTATION_FILENAME}\n"
            f"- {CLASS_NAMES_FILENAME}\n\n"
            f"Original error: {error}"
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

        # Format: {"blast": 0, "brown_spot": 1, ...}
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

        # Format: {"0": "blast", "1": "brown_spot", ...}
        elif all(
            str(key).isdigit()
            for key in class_names.keys()
        ):
            names = [
                class_names[key]
                for key in sorted(
                    class_names.keys(),
                    key=lambda value: int(value)
                )
            ]

        else:
            raise ValueError(
                "Unsupported class_names.json format. "
                "Use a list, class-to-index dictionary, "
                "or index-to-class dictionary."
            )

    else:
        raise ValueError(
            "class_names.json must contain a list or dictionary."
        )

    names = [str(name) for name in names]

    if len(names) == 0:
        raise ValueError("No class names were found.")

    if len(names) != len(set(names)):
        raise ValueError("Duplicate class names were found.")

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

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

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

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "The segmentation checkpoint is not a dictionary."
        )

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
            map_location="cpu",
            weights_only=True
        )

    except TypeError:
        # Compatibility with older PyTorch versions.
        checkpoint = torch.load(
            path,
            map_location="cpu"
        )

    except Exception as error:
        raise RuntimeError(
            "Unable to read the segmentation checkpoint. "
            "Check that the uploaded .pth file is a valid "
            "PyTorch state dictionary."
        ) from error

    state_dict = extract_state_dict(checkpoint)

    return clean_state_dict(state_dict)


# =========================================================
# 6. LOAD TENSORFLOW CLASSIFIER
# =========================================================

@st.cache_resource(show_spinner="Loading EfficientNet-B0...")
def load_classifier():

    classifier_path, _, class_names_path = download_models()

    class_names = load_class_names(class_names_path)

    try:
        model = tf.keras.models.load_model(
            classifier_path,
            compile=False
        )

    except Exception as error:
        raise RuntimeError(
            "Could not load classifier_best.keras. "
            "Check TensorFlow/Keras compatibility between "
            "your training environment and Streamlit Cloud. "
            f"Original error: {error}"
        ) from error

    if isinstance(model.output_shape, list):
        raise ValueError(
            "Multiple classifier outputs are not supported."
        )

    if len(model.output_shape) != 2:
        raise ValueError(
            f"Expected classifier output shape (batch, classes), "
            f"but received {model.output_shape}."
        )

    if int(model.output_shape[-1]) != len(class_names):
        raise ValueError(
            "The number of classifier outputs does not match "
            "the number of class names in class_names.json."
        )

    return model, class_names


# =========================================================
# 7. LOAD SEGMENTATION MODEL
# =========================================================

@st.cache_resource(show_spinner="Loading Deep Residual U-Net...")
def load_segmentation_model():

    _, segmentation_path, _ = download_models()

    model = DeepResidualUNet(
        in_channels=3,
        out_channels=1
    )

    state_dict = load_checkpoint(
        segmentation_path
    )

    try:
        model.load_state_dict(
            state_dict,
            strict=True
        )

    except RuntimeError as error:
        raise RuntimeError(
            "The segmentation checkpoint does not match "
            "the DeepResidualUNet architecture in app.py.\n\n"
            "The model architecture in this file must be "
            "identical to the architecture used during training.\n\n"
            f"Checkpoint error: {error}"
        ) from error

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
            f"Unknown preprocessing setting: "
            f"{CLASSIFIER_PREPROCESSING}"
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
# 10. CLASSIFICATION OUTPUT CONVERSION
# =========================================================

def convert_predictions_to_probabilities(
    model,
    predictions
):

    predictions = np.asarray(
        predictions,
        dtype=np.float32
    )

    if not np.all(np.isfinite(predictions)):
        raise ValueError(
            "Classifier returned NaN or infinite values."
        )

    # Check the final layer activation.
    final_layer = model.layers[-1]

    activation_name = getattr(
        getattr(final_layer, "activation", None),
        "__name__",
        ""
    )

    # Softmax outputs are already probabilities.
    if activation_name == "softmax":

        probabilities = predictions

    # Sigmoid outputs are independent class scores.
    elif activation_name == "sigmoid":

        probabilities = np.clip(
            predictions,
            0.0,
            1.0
        )

    # Linear outputs are treated as logits.
    elif (
        np.any(predictions < 0)
        or np.any(predictions > 1)
        or not np.isclose(
            np.sum(predictions),
            1.0,
            atol=1e-3
        )
    ):

        probabilities = tf.nn.softmax(
            predictions
        ).numpy()

    else:
        probabilities = predictions

    return probabilities


# =========================================================
# 11. DISEASE CLASSIFICATION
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

    predictions = predictions.numpy()[0]

    probabilities = convert_predictions_to_probabilities(
        model,
        predictions
    )

    predicted_index = int(
        np.argmax(probabilities)
    )

    disease = class_names[predicted_index]

    confidence = float(
        probabilities[predicted_index] * 100
    )

    return (
        disease,
        confidence,
        probabilities,
        predicted_index
    )


# =========================================================
# 12. FIND NESTED EFFICIENTNET BACKBONE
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
            "No nested 4D feature-extractor model was found. "
            "The classifier may have a flattened architecture "
            "or a different EfficientNet structure."
        )

    return candidates[-1]


# =========================================================
# 13. BUILD GRAD-CAM MODEL
# =========================================================

@st.cache_resource(show_spinner="Preparing Grad-CAM...")
def load_gradcam_model():

    classifier, class_names = load_classifier()

    backbone_position, backbone = find_efficientnet_backbone(
        classifier
    )

    try:
        feature_shape = tuple(
            backbone.output.shape
        )

    except Exception as error:
        raise RuntimeError(
            "Unable to inspect the EfficientNet backbone output."
        ) from error

    if len(feature_shape) != 4:
        raise ValueError(
            "The selected EfficientNet backbone does not output "
            "4D convolutional feature maps. "
            f"Received shape: {feature_shape}"
        )

    try:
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
            "Unable to connect EfficientNet feature maps to "
            "the classifier output. This may be caused by "
            "a Keras version or model-graph compatibility issue."
        ) from error

    return {
        "classifier": classifier,
        "class_names": class_names,
        "backbone": backbone,
        "backbone_position": backbone_position,
        "grad_model": grad_model,
        "feature_shape": feature_shape
    }


# =========================================================
# 14. NORMALIZE GRAD-CAM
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

    minimum = float(np.min(cam))
    maximum = float(np.max(cam))

    if maximum - minimum < 1e-12:
        raise RuntimeError(
            "Grad-CAM activation is constant or nearly zero."
        )

    cam = (
        cam - minimum
    ) / (
        maximum - minimum
    )

    return np.clip(
        cam,
        0.0,
        1.0
    ).astype(np.float32)


# =========================================================
# 15. GENERATE GRAD-CAM
# =========================================================

def generate_gradcam(image, class_index):

    gradcam_data = load_gradcam_model()

    grad_model = gradcam_data["grad_model"]
    classifier = gradcam_data["classifier"]

    input_tensor = preprocess_classifier(
        image,
        classifier
    )

    with tf.GradientTape() as tape:

        feature_maps, predictions = grad_model(
            input_tensor,
            training=False
        )

        if len(feature_maps.shape) != 4:
            raise ValueError(
                "Grad-CAM requires 4D convolutional features. "
                f"Received: {feature_maps.shape}"
            )

        if len(predictions.shape) != 2:
            raise ValueError(
                "Classifier predictions must have 2 dimensions."
            )

        number_of_classes = int(
            predictions.shape[-1]
        )

        if not 0 <= class_index < number_of_classes:
            raise ValueError(
                "Invalid Grad-CAM class index."
            )

        class_score = predictions[:, class_index]

    gradients = tape.gradient(
        class_score,
        feature_maps
    )

    if gradients is None:
        raise RuntimeError(
            "Grad-CAM gradients are None. "
            "The selected feature maps are disconnected "
            "from the classifier output."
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

    if not np.all(np.isfinite(gradient_values)):
        raise RuntimeError(
            "Grad-CAM gradients contain invalid values."
        )

    gradient_max = float(
        np.max(np.abs(gradient_values))
    )

    if gradient_max < 1e-12:
        raise RuntimeError(
            "Grad-CAM gradients are almost zero. "
            "Check the selected feature layer, model graph, "
            "preprocessing and TensorFlow/Keras versions."
        )

    # Standard Grad-CAM:
    # Average gradients over spatial dimensions.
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

    if (
        not np.all(np.isfinite(cam))
        or float(np.max(cam)) < 1e-12
    ):
        raise RuntimeError(
            "The standard Grad-CAM activation is zero. "
            "No valid Grad-CAM heatmap can be generated "
            "from this selected feature layer."
        )

    cam = normalize_gradcam(cam)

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
# 16. CREATE GRAD-CAM OVERLAY
# =========================================================

def create_gradcam_overlay(image, cam):

    original = np.asarray(
        image.convert("RGB")
    ).astype(np.uint8)

    cam = cv2.resize(
        np.asarray(cam, dtype=np.float32),
        (
            original.shape[1],
            original.shape[0]
        ),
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
# 17. SEGMENTATION PREPROCESSING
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

    tensor = tensor.permute(
        2, 0, 1
    )

    tensor = tensor.unsqueeze(0)

    return tensor.to(DEVICE)


# =========================================================
# 18. DISEASE SEGMENTATION
# =========================================================

def predict_disease_mask(model, image):

    input_tensor = preprocess_segmentation(
        image
    )

    with torch.no_grad():

        logits = model(
            input_tensor
        )

        probabilities = torch.sigmoid(
            logits
        )

        mask = (
            probabilities[0, 0].cpu().numpy()
            >= SEGMENTATION_THRESHOLD
        ).astype(np.uint8)

    return mask


# =========================================================
# 19. APPROXIMATE LEAF MASK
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
# 20. DISEASE SEVERITY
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


# =========================================================
# 21. SEGMENTATION VISUALIZATION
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
        (mask > 0).astype(np.uint8) * 255
    )


# =========================================================
# 22. DISEASE-SPECIFIC RECOMMENDED ACTIONS
# =========================================================

DISEASE_ACTIONS = {

    "bacterial_leaf_blight": [
        "Inspect nearby plants for similar symptoms.",
        "Record whether the affected area is increasing.",
        "Maintain field hygiene and avoid unnecessary movement "
        "through wet crops.",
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
        "Record the affected field area and crop growth stage.",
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
        "Consult an agricultural expert for confirmation."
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
# 23. STREAMLIT USER INTERFACE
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
# 24. RUN PREDICTION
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

        # ---------------------------------------------
        # LOAD MODELS
        # ---------------------------------------------

        try:
            with st.spinner(
                "Loading trained models..."
            ):
                classifier, class_names = load_classifier()

                segmentation_model = load_segmentation_model()

        except Exception as error:
            st.error(
                "Model loading failed. Check your Hugging Face "
                "files, model architecture and package versions."
            )
            st.exception(error)
            st.stop()

        # ---------------------------------------------
        # CLASSIFICATION
        # ---------------------------------------------

        try:
            with st.spinner(
                "Predicting paddy disease..."
            ):
                (
                    disease,
                    confidence,
                    probabilities,
                    class_index
                ) = predict_disease(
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
                    "Classification Score",
                    f"{confidence:.2f}%"
                )

            with st.expander(
                "View all disease scores"
            ):
                probability_data = {
                    "Disease": [
                        name.replace("_", " ").title()
                        for name in class_names
                    ],
                    "Score (%)": [
                        round(float(value) * 100, 2)
                        for value in probabilities
                    ]
                }

                st.dataframe(
                    probability_data,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as error:
            st.error(
                "Disease classification failed."
            )
            st.exception(error)
            st.stop()

        # ---------------------------------------------
        # GRAD-CAM
        # ---------------------------------------------

        st.subheader(
            "Grad-CAM Visualization"
        )

        try:
            with st.spinner(
                "Generating Grad-CAM..."
            ):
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

        except Exception as error:
            st.warning(
                "Grad-CAM could not be generated. "
                "The classification result is available, "
                "but the explanation map is unavailable."
            )
            st.exception(error)

        # ---------------------------------------------
        # SEGMENTATION
        # ---------------------------------------------

        st.subheader(
            "Segmentation Results"
        )

        try:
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

                segmentation_overlay = create_segmentation_overlay(
                    image,
                    disease_mask
                )

                severity = calculate_severity(
                    disease_mask,
                    leaf_mask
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

            with st.expander(
                "View approximate leaf mask"
            ):
                st.image(
                    create_mask_image(leaf_mask),
                    caption="HSV-based approximate leaf mask",
                    use_container_width=True
                )

        except Exception as error:
            st.error(
                "Segmentation failed. Check the Deep Residual "
                "U-Net architecture, checkpoint and preprocessing."
            )
            st.exception(error)
            severity = None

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
                int(
                    np.clip(
                        round(severity),
                        0,
                        100
                    )
                )
            )

            st.caption(
                "Estimated percentage of approximate leaf-region "
                "pixels covered by the predicted disease mask. "
                "This is an image-based estimate, not a laboratory "
                "or field-validated severity measurement."
            )

        else:
            st.warning(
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
                "Seek confirmation from a local agricultural expert."
            ]
        )

        for action in actions:
            st.write(
                f"• {action}"
            )

        st.success(
            "Image analysis completed."
        )


# =========================================================
# 25. FOOTER
# =========================================================

st.divider()

st.caption(
    "Final-year project: Paddy Disease Detection using "
    "EfficientNet-B0, Grad-CAM and Deep Residual U-Net."
)
