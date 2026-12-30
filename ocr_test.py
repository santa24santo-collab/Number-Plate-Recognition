
import os
import glob
import cv2
import pytesseract

folder = "static/processed"

files = glob.glob(os.path.join(folder, "*_plate.jpg"))

if not files:
    print("No cropped plate image found!")
    raise SystemExit

latest_file = max(files, key=os.path.getmtime)

print("Testing image:", latest_file)

image = cv2.imread(latest_file)

if image is None:
    print("Unable to open image")
    raise SystemExit

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

gray = cv2.resize(
    gray,
    None,
    fx=3,
    fy=3,
    interpolation=cv2.INTER_CUBIC
)

_, otsu = cv2.threshold(
    gray,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

images = {
    "GRAY": gray,
    "OTSU": otsu
}

for name, img in images.items():

    for psm in [6, 7, 8, 11, 13]:

        config = (
            f"--oem 3 --psm {psm} "
            "-c tessedit_char_whitelist="
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )

        text = pytesseract.image_to_string(
            img,
            config=config
        )

        print(
            f"{name} | PSM {psm} | RESULT: {text.strip()}"
        )
