
import os
import cv2
import uuid
import re
import pytesseract

from ultralytics import YOLO
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename


app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
PROCESSED_FOLDER = os.path.join(BASE_DIR, "static", "processed")

MODEL_PATH = os.path.join(BASE_DIR, "models", "yolo_best.pt")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


# LOAD YOLO MODEL
plate_model = YOLO(MODEL_PATH)


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():

    if "vehicle_image" not in request.files:
        return "No image uploaded"

    file = request.files["vehicle_image"]

    if file.filename == "":
        return "Please select an image"

    if not allowed_file(file.filename):
        return "Only JPG, JPEG and PNG files are allowed"

    # SAVE ORIGINAL IMAGE

    unique_id = str(uuid.uuid4())
    filename = secure_filename(file.filename)

    original_path = os.path.join(
        UPLOAD_FOLDER,
        unique_id + "_" + filename
    )

    file.save(original_path)

    image = cv2.imread(original_path)

    if image is None:
        return "Unable to read image"

    image_height, image_width = image.shape[:2]

    # STEP 1: GRAYSCALE

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray_path = os.path.join(
        PROCESSED_FOLDER,
        unique_id + "_grayscale.jpg"
    )

    cv2.imwrite(gray_path, gray)

    # STEP 2: GAUSSIAN BLUR

    blur = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    blur_path = os.path.join(
        PROCESSED_FOLDER,
        unique_id + "_blur.jpg"
    )

    cv2.imwrite(blur_path, blur)

    # STEP 3: CANNY EDGE DETECTION

    edges = cv2.Canny(
        blur,
        50,
        150
    )

    edges_path = os.path.join(
        PROCESSED_FOLDER,
        unique_id + "_edges.jpg"
    )

    cv2.imwrite(edges_path, edges)

    # STEP 4: YOLO NUMBER PLATE DETECTION

    results = plate_model.predict(
        source=image,
        conf=0.15,
        imgsz=1280,
        device="cpu",
        verbose=False
    )

    plate_box = None
    best_confidence = 0

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            confidence = float(box.conf[0])

            if confidence > best_confidence:

                best_confidence = confidence

                coordinates = box.xyxy[0].cpu().numpy()

                plate_box = coordinates

    # STEP 5: CROP NUMBER PLATE

    plate_path = None
    extracted_text = "Number plate not detected"

    if plate_box is not None:

        x1, y1, x2, y2 = map(int, plate_box)

        # ADD PADDING

        pad_x = int((x2 - x1) * 0.12)
        pad_y = int((y2 - y1) * 0.25)

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)

        x2 = min(image_width, x2 + pad_x)
        y2 = min(image_height, y2 + pad_y)

        if x2 > x1 and y2 > y1:

            plate = image[y1:y2, x1:x2]

            plate_path = os.path.join(
                PROCESSED_FOLDER,
                unique_id + "_plate.jpg"
            )

            cv2.imwrite(plate_path, plate)

            # STEP 6: IMPROVED OCR PROCESSING

            plate_gray = cv2.cvtColor(
                plate,
                cv2.COLOR_BGR2GRAY
            )

            # Enlarge plate image
            plate_gray = cv2.resize(
                plate_gray,
                None,
                fx=3,
                fy=3,
                interpolation=cv2.INTER_CUBIC
            )

            # OCR configuration
            ocr_config = (
                "--oem 3 --psm 6 "
                "-c tessedit_char_whitelist="
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            )

            # Extract text
            ocr_text = pytesseract.image_to_string(
                plate_gray,
                config=ocr_config
            )

            extracted_text = re.sub(
                r"[^A-Z0-9]",
                "",
                ocr_text.upper()
            )

            if not extracted_text:
                extracted_text = "Text not recognized"

    # STEP 7: DISPLAY RESULTS

    return render_template(
        "index.html",

        original_image="/" + os.path.relpath(
            original_path,
            BASE_DIR
        ).replace("\\", "/"),

        grayscale_image="/" + os.path.relpath(
            gray_path,
            BASE_DIR
        ).replace("\\", "/"),

        blur_image="/" + os.path.relpath(
            blur_path,
            BASE_DIR
        ).replace("\\", "/"),

        edges_image="/" + os.path.relpath(
            edges_path,
            BASE_DIR
        ).replace("\\", "/"),

        plate_image=(
            "/" + os.path.relpath(
                plate_path,
                BASE_DIR
            ).replace("\\", "/")
            if plate_path else None
        ),

        extracted_text=extracted_text
    )


if __name__ == "__main__":
    app.run(debug=True)
