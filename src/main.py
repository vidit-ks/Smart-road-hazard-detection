import os
import argparse
from preprocessing import preprocess_image
from detection import detect_hazards
from scoring import analyze_hazards
from visualization import draw_hazards, save_image


def process_image(image_path: str, output_dir: str = "outputs"):
    detected_dir = os.path.join(output_dir, "detected")
    intermediate_dir = os.path.join(output_dir, "intermediate")

    os.makedirs(detected_dir, exist_ok=True)
    os.makedirs(intermediate_dir, exist_ok=True)

    filename = os.path.splitext(os.path.basename(image_path))[0]
    final_output_path = os.path.join(detected_dir, f"result_{filename}.jpg")

    processed = preprocess_image(image_path)
    detection_results = detect_hazards(processed["enhanced"])
    analysis = analyze_hazards(detection_results["contours"])

    final_output = draw_hazards(
        processed["resized"],
        detection_results["contours"],
        analysis["severity"]
    )

    save_image(final_output_path, final_output)
    save_image(os.path.join(intermediate_dir, f"{filename}_gray.jpg"), processed["gray"])
    save_image(os.path.join(intermediate_dir, f"{filename}_blurred.jpg"), processed["blurred"])
    save_image(os.path.join(intermediate_dir, f"{filename}_enhanced.jpg"), processed["enhanced"])
    save_image(os.path.join(intermediate_dir, f"{filename}_road_mask.jpg"), detection_results["road_mask"])
    save_image(os.path.join(intermediate_dir, f"{filename}_pothole_blackhat.jpg"), detection_results["pothole_blackhat"])
    save_image(os.path.join(intermediate_dir, f"{filename}_pothole_mask.jpg"), detection_results["pothole_mask"])
    save_image(os.path.join(intermediate_dir, f"{filename}_crack_blackhat.jpg"), detection_results["crack_blackhat"])
    save_image(os.path.join(intermediate_dir, f"{filename}_crack_mask.jpg"), detection_results["crack_mask"])
    save_image(os.path.join(intermediate_dir, f"{filename}_combined.jpg"), detection_results["combined"])

    print("\nProcessing complete.")
    print(f"Input image: {image_path}")
    print(f"Hazards detected: {analysis['hazard_count']}")
    print(f"Largest hazard area: {analysis['largest_area']:.2f} pixels")
    print(f"Total score: {analysis['total_score']}")
    print(f"Severity: {analysis['severity']}")
    print(f"Final output saved at: {final_output_path}")


def main():
    parser = argparse.ArgumentParser(description="Smart Road Hazard Detection System")
    parser.add_argument("--image", type=str, required=True, help="Path to the input road image")
    args = parser.parse_args()
    process_image(args.image)


if __name__ == "__main__":
    main()