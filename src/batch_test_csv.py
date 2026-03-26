import os
import csv
from preprocessing import preprocess_image
from detection import detect_hazards
from scoring import analyze_hazards


def is_image_file(filename):
    return filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))


def main():
    input_dir = "data/raw"
    output_csv = "outputs/results_summary.csv"

    os.makedirs("outputs", exist_ok=True)

    image_files = [f for f in os.listdir(input_dir) if is_image_file(f)]

    rows = []

    for image_file in image_files:
        image_path = os.path.join(input_dir, image_file)

        processed = preprocess_image(image_path)
        detection_results = detect_hazards(processed["enhanced"])
        analysis = analyze_hazards(detection_results["contours"])

        rows.append([
            image_file,
            analysis["hazard_count"],
            round(analysis["largest_area"], 2),
            analysis["total_score"],
            analysis["severity"]
        ])

    with open(output_csv, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "hazards", "largest_area_pixels", "score", "severity"])
        writer.writerows(rows)

    print(f"CSV saved at: {output_csv}")


if __name__ == "__main__":
    main()
    