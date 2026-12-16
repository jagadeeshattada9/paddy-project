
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


# =========================================================
# 1. APPLICATION CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

CLASSIFIER_PATH = MODEL_DIR / "classifier_best.keras"
SEGMENTATION_PATH = MODEL_DIR / "segmentation_best.pth"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

# Must match your classifier training preprocessing.
CLASSIFIER_PREPROCESSING = "rescale_0_1"

CLASSIFIER_DEFAULT_SIZE = 224

SEGMENTATION_IMAGE_SIZE = 512
SEGMENTATION_THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

st.set_page_config(
    page_title="Paddy Disease Detection",
    page_icon="🌾",
    layout="wide"
)


# =========================================================
# 2. LOAD CLASS NAMES
# =========================================================

def load_class_names():

    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_NAMES_PATH}"
        )

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    if not isinstance(class_names, list) or not class_names:
        raise ValueError(
            "class_names.json must contain a non-empty list."
        )

    return class_names


# =========================================================
# 3. DEEP RESIDUAL U-NET ARCHITECTURE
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
            self.bn1(self.conv1(x))
        )

        out = self.bn2(self.conv2(out))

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
# 4. PYTORCH CHECKPOINT UTILITIES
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

    if not path.exists():

        raise FileNotFoundError(
            f"Segmentation checkpoint not found: {path}"
        )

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
            "Invalid PyTorch checkpoint format."
        )

    return clean_state_dict(state_dict)


# =========================================================
# 5. LOAD KERAS CLASSIFIER
# =========================================================

@st.cache_resource
def load_classifier():

    if not CLASSIFIER_PATH.exists():

        raise FileNotFoundError(
            f"Classifier not found: {CLASSIFIER_PATH}"
        )

    class_names = load_class_names()

    model = tf.keras.models.load_model(
        CLASSIFIER_PATH,
        compile=False
    )

    if len(model.output_shape) != 2:

        raise ValueError(
            "Expected classifier output shape (batch, classes)."
        )

    if model.output_shape[-1] != len(class_names):

        raise ValueError(
            "Classifier output count does not match "
            "class_names.json."
        )

    return model, class_names


# =========================================================
# 6. LOAD PYTORCH DEEP RESIDUAL U-NET
# =========================================================

@st.cache_resource
def load_segmentation_model():

    model = DeepResidualUNet(
        in_channels=3,
        out_channels=1
    )

    state_dict = load_checkpoint(
        SEGMENTATION_PATH
    )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.to(DEVICE)

    model.eval()

    return model


# =========================================================
# 7. CLASSIFIER INPUT SIZE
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
# 8. CLASSIFIER PREPROCESSING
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
# 9. DISEASE CLASSIFICATION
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
# 10. FIND GRAD-CAM CONVOLUTIONAL LAYER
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
# 11. LOAD GRAD-CAM MODEL
# =========================================================

@st.cache_resource
def load_gradcam_model():

    classifier, _ = load_classifier()

    # Search for a nested backbone containing
    # convolutional feature layers.

    backbone = None
    backbone_position = None

    for index, layer in enumerate(classifier.layers):

        if isinstance(layer, tf.keras.Model):

            try:

                find_gradcam_layer(layer)

                backbone = layer
                backbone_position = index

            except ValueError:

                continue

    # -----------------------------------------------------
    # NESTED BACKBONE
    # -----------------------------------------------------

    if backbone is not None:

        target_layer = find_gradcam_layer(backbone)

        # Both outputs originate from the same backbone.
        # This avoids the disconnected graph error.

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
            "classifier": classifier,
            "feature_model": feature_model,
            "backbone_position": backbone_position,
            "target_layer": target_layer.name
        }

    # -----------------------------------------------------
    # DIRECT CLASSIFIER
    # -----------------------------------------------------

    target_layer = find_gradcam_layer(classifier)

    grad_model = tf.keras.Model(
        inputs=classifier.inputs,
        outputs=[
            target_layer.output,
            classifier.output
        ],
        name="direct_gradcam_model"
    )

    return {
        "mode": "direct",
        "classifier": classifier,
        "grad_model": grad_model,
        "target_layer": target_layer.name
    }



# =========================================================
# 12. GENERATE GRAD-CAM
# =========================================================

def generate_gradcam(image, class_index):

    # -----------------------------------------------------
    # 1. LOAD GRAD-CAM MODEL
    # -----------------------------------------------------

    gradcam_data = load_gradcam_model()

    classifier = gradcam_data["classifier"]

    # -----------------------------------------------------
    # 2. PREPROCESS INPUT IMAGE
    # -----------------------------------------------------

    input_tensor = preprocess_classifier(
        image,
        classifier
    )

    # -----------------------------------------------------
    # 3. FORWARD PASS
    # -----------------------------------------------------

    with tf.GradientTape() as tape:

        # ================================================
        # NESTED EFFICIENTNET BACKBONE
        # ================================================

        if gradcam_data["mode"] == "nested":

            backbone_position = gradcam_data[
                "backbone_position"
            ]

            feature_model = gradcam_data[
                "feature_model"
            ]

            x = input_tensor

            # Execute layers before EfficientNet.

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

            # Extract convolutional feature maps
            # and backbone output.

            conv_outputs, backbone_outputs = feature_model(
                x,
                training=False
            )

            # Explicitly watch feature maps.

            tape.watch(conv_outputs)

            # Execute classification head.

            x = backbone_outputs

            for layer in classifier.layers[
                backbone_position + 1:
            ]:

                if isinstance(
                    layer,
                    tf.keras.layers.InputLayer
                ):
                    continue

                x = layer(
                    x,
                    training=False
                )

            predictions = x

        # ================================================
        # DIRECT CLASSIFIER
        # ================================================

        else:

            grad_model = gradcam_data["grad_model"]

            conv_outputs, predictions = grad_model(
                input_tensor,
                training=False
            )

            # Explicitly watch feature maps.

            tape.watch(conv_outputs)

        # ================================================
        # VALIDATE CLASS INDEX
        # ================================================

        if predictions.shape[-1] is None:

            raise ValueError(
                "Unable to determine classifier output classes."
            )

        number_of_classes = int(
            predictions.shape[-1]
        )

        if not isinstance(class_index, (int, np.integer)):

            raise TypeError(
                "class_index must be an integer."
            )

        if class_index < 0 or class_index >= number_of_classes:

            raise ValueError(
                f"Invalid class index: {class_index}. "
                f"Expected 0 to {number_of_classes - 1}."
            )

        # Select predicted class score.

        class_score = predictions[:, class_index]

    # -----------------------------------------------------
    # 4. CALCULATE GRADIENTS
    # -----------------------------------------------------

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:

        raise RuntimeError(
            "Grad-CAM gradients are None. "
            "Check the selected convolutional layer "
            "and classifier architecture."
        )

    # -----------------------------------------------------
    # 5. GLOBAL AVERAGE POOLING
    # -----------------------------------------------------

    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2),
        keepdims=True
    )

    # -----------------------------------------------------
    # 6. WEIGHTED FEATURE MAPS
    # -----------------------------------------------------

    cam_tensor = tf.reduce_sum(
        conv_outputs * weights,
        axis=-1
    )

    cam_tensor = tf.nn.relu(
        cam_tensor
    )

    # Select first image in batch.

    cam_tensor = cam_tensor[0]

    # -----------------------------------------------------
    # 7. CONVERT TENSOR TO NUMPY
    # -----------------------------------------------------

    cam = cam_tensor.numpy()

    cam = np.asarray(
        cam,
        dtype=np.float32
    )

    cam = np.squeeze(cam)

    # -----------------------------------------------------
    # 8. VALIDATE HEATMAP
    # -----------------------------------------------------

    if cam.ndim != 2:

        raise ValueError(
            f"Invalid Grad-CAM dimensions: {cam.shape}. "
            "Expected a 2D heatmap."
        )

    if cam.size == 0:

        raise ValueError(
            "Grad-CAM heatmap is empty."
        )

    if not np.all(np.isfinite(cam)):

        raise ValueError(
            "Grad-CAM contains NaN or infinite values."
        )

    # -----------------------------------------------------
    # 9. NORMALIZE HEATMAP
    # -----------------------------------------------------

    cam_min = float(np.min(cam))

    cam_max = float(np.max(cam))

    cam = cam - cam_min

    if cam_max > cam_min:

        cam = cam / (cam_max - cam_min)

    else:

        # Avoid division by zero.

        cam = np.zeros_like(
            cam,
            dtype=np.float32
        )

    # Ensure supported OpenCV data type.

    cam = np.ascontiguousarray(
        cam,
        dtype=np.float32
    )

    # -----------------------------------------------------
    # 10. VALIDATE ORIGINAL IMAGE SIZE
    # -----------------------------------------------------

    original_width, original_height = image.size

    if original_width <= 0 or original_height <= 0:

        raise ValueError(
            "Invalid original image dimensions."
        )

    # -----------------------------------------------------
    # 11. RESIZE HEATMAP
    # -----------------------------------------------------

    cam = cv2.resize(
        cam,
        (
            int(original_width),
            int(original_height)
        ),
        interpolation=cv2.INTER_LINEAR
    )

    # -----------------------------------------------------
    # 12. FINAL HEATMAP
    # -----------------------------------------------------

    cam = np.asarray(
        cam,
        dtype=np.float32
    )

    cam = np.clip(
        cam,
        0.0,
        1.0
    )

    return cam

# =========================================================
# 13. GRAD-CAM OVERLAY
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
# 14. SEGMENTATION PREPROCESSING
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
# 15. DISEASE SEGMENTATION
# =========================================================

def predict_disease_mask(model, image):

    input_tensor = preprocess_segmentation(
        image
    )

    with torch.no_grad():

        logits = model(input_tensor)

        probabilities = torch.sigmoid(logits)

        mask = (
            probabilities[0, 0].cpu().numpy()
            >= SEGMENTATION_THRESHOLD
        ).astype(np.uint8)

    return mask


# =========================================================
# 16. APPROXIMATE LEAF MASK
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
# 17. DISEASE SEVERITY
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
# 18. SEGMENTATION OVERLAY
# =========================================================

def create_segmentation_overlay(image, disease_mask):

    original = np.asarray(
        image.convert("RGB").resize(
            (
                SEGMENTATION_IMAGE_SIZE,
                SEGMENTATION_IMAGE_SIZE
            )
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
        mask * 255
    ).astype(np.uint8)


# =========================================================
# 19. DISEASE-SPECIFIC RECOMMENDED ACTIONS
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
# 20. STREAMLIT USER INTERFACE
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
# 21. RUN PREDICTION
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

            with st.spinner(
                "Generating Grad-CAM..."
            ):

                class_index = class_names.index(
                    disease
                )

                cam = generate_gradcam(
                    image,
                    class_index
                )

                gradcam_image = create_gradcam_overlay(
                    image,
                    cam
                )

            st.subheader(
                "Grad-CAM Visualization"
            )

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    image,
                    caption="Original image",
                    use_container_width=True
                )

            with col2:

                st.image(
                    gradcam_image,
                    caption="Grad-CAM heatmap overlay",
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
            # APPROXIMATE LEAF MASK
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
                "Check the model architecture, checkpoints, "
                "preprocessing and class names."
            )

            st.exception(error)


# =========================================================
# 22. FOOTER
# =========================================================

st.divider()

st.caption(
    "Final-year project: Paddy Disease Detection using "
    "EfficientNet-B0, Grad-CAM and Deep Residual U-Net."
)
