import os
from main import process_image


def is_image_file(filename):
    valid_extensions = (".jpg", ".jpeg", ".png", ".bmp")
    return filename.lower().endswith(valid_extensions)


def main():
    input_dir = "data/raw"

    if not os.path.exists(input_dir):
        print(f"Input folder not found: {input_dir}")
        return

    image_files = [f for f in os.listdir(input_dir) if is_image_file(f)]

    if not image_files:
        print("No image files found in data/raw/")
        return

    print(f"Found {len(image_files)} image(s) in {input_dir}\n")

    for image_file in image_files:
        image_path = os.path.join(input_dir, image_file)
        print("=" * 60)
        process_image(image_path)
        print("=" * 60)


if __name__ == "__main__":
    main()