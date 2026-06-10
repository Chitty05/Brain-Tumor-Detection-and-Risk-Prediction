# =====================================================
# BRAIN TUMOR DETECTION AND SEGMENTATION USING CNN & U-NET
# =====================================================

# Import Required Libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from google.colab import files
from PIL import Image
import io
import tensorflow as tf

def dice_coef(y_true, y_pred):
    smooth = 1e-6

    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])

    intersection = tf.reduce_sum(y_true_f * y_pred_f)

    return (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) +
        tf.reduce_sum(y_pred_f) +
        smooth
    )


def dice_loss(y_true, y_pred):
    return 1 - dice_coef(y_true, y_pred)


def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)

unet_model = load_model(
    "/content/drive/MyDrive/unet_model.keras",
    custom_objects={
        'bce_dice_loss': bce_dice_loss,
        'dice_coef': dice_coef
    }
)

cnn_model = load_model(
    "/content/drive/MyDrive/cnn_model.keras"
)

IMG_SIZE = 128

class_names = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]
uploaded = files.upload()

for file_name in uploaded.keys():

    # Read Image
    img_bytes = uploaded[file_name]

    pil_image = Image.open(io.BytesIO(img_bytes))

    img = np.array(
        pil_image.convert("RGB")
    )

    # Resize Image
    img_resized = cv2.resize(
        img,
        (IMG_SIZE, IMG_SIZE)
    )

    # Normalize Image
    img_norm = img_resized / 255.0



    pred_class = cnn_model.predict(
        img_norm[np.newaxis, ...]
    )

    confidence = np.max(pred_class) * 100

    class_index = np.argmax(pred_class)

    tumor_type = class_names[class_index]

    pred_mask = unet_model.predict(
        img_norm[np.newaxis, ...]
    )

    pred_mask = (
        pred_mask > 0.5
    ).astype(np.uint8)


    tumor_pixels = np.sum(pred_mask)

    total_pixels = IMG_SIZE * IMG_SIZE

    if tumor_pixels == 0:

        status = "No Tumor"

        risk = "No Risk"

        percent = 0

    else:

        status = "Tumor Present"

        percent = (
            tumor_pixels /
            total_pixels
        ) * 100

        if percent < 2:
            risk = "Low Risk"

        elif percent >= 2 and percent < 5:
            risk = "Medium Risk"

        else:
            risk = "High Risk"

    plt.figure(figsize=(12, 4))

    # Original MRI Image
    plt.subplot(1, 3, 1)
    plt.title("Input Image")
    plt.imshow(img_resized)
    plt.axis("off")

    # Segmented Tumor
    plt.subplot(1, 3, 2)
    plt.title("Segmented Tumor")
    plt.imshow(
        pred_mask.squeeze(),
        cmap="gray"
    )
    plt.axis("off")

    # Tumor Highlight Overlay
    overlay = img_resized.copy()

    overlay[
        pred_mask.squeeze() == 1
    ] = [255, 0, 0]

    plt.subplot(1, 3, 3)
    plt.title("Tumor Highlight")
    plt.imshow(overlay)
    plt.axis("off")

    plt.show()


    print("\n========== FINAL RESULT ==========")

    print("Tumor Status :", status)

    print("Tumor Type   :", tumor_type)

    print("Confidence   :", round(confidence, 2), "%")

    print("Tumor Size   :", round(percent, 2), "%")

    print("Risk Level   :", risk)