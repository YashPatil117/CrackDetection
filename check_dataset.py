import os
from pathlib import Path


def check_dataset_structure():
    # YOUR EXACT DATASET PATH
    dataset_path = Path("Crack Detection.v1i.yolov8")

    print("🔍 Checking your dataset structure...")
    print(f"📁 Looking in: {dataset_path.absolute()}")

    if not dataset_path.exists():
        print(" Dataset folder not found!")
        return False

    # Check train folder
    train_images = dataset_path / "train" / "images"
    train_labels = dataset_path / "train" / "labels"

    if train_images.exists():
        # Supporting  all image formats #changes due to @#
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.webp']
        images_count = sum(len(list(train_images.glob(ext))) for ext in image_extensions)
        labels_count = len(list(train_labels.glob("*.txt")))
        print(f" Train folder found!")
        print(f"   Images: {images_count}")
        print(f"   Labels: {labels_count}")

    # Check data.yaml and verify class structure
    yaml_file = dataset_path / "data.yaml"
    if yaml_file.exists():
        print(f"Config file: {yaml_file.name}")
        # Verify classes in YAML
        verify_classes(yaml_file)
    else:
        print(" yaml not found!")
        return False

    # List some files to verify
    print(f"\n📸 Sample images:")
    image_files = list(train_images.glob("*.*"))[:3]  # Show first 3 of any type
    for img in image_files:
        if img.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']:
            print(f"   {img.name}")

    return True


def verify_classes(yaml_path):
    """Verify that classes include structure types"""
    import yaml

    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)

    if 'names' in data:
        classes = data['names']
        print(f"  dataset: {classes}")

        # Check if we have structure classes
        structure_classes = ['wall', 'beam', 'column']
        missing_classes = [cls for cls in structure_classes if cls not in classes]

        if missing_classes:
            print(f" Missing structure classes: {missing_classes}")
            print(" Consider adding these classes to your dataset")
        else:
            print(" All structure  present!")

    return data


if __name__ == "__main__":
    check_dataset_structure()