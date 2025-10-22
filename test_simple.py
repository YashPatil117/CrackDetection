from detect_cracks import EnhancedCrackDetector
import os
from pathlib import Path


def enhanced_quick_test():
    # Try segmentation model first, then detection model
    model_paths = [
        "training/crack_segmentation/weights/best.pt",  # Segmentation model
        "training/enhanced_crack_detector/weights/best.pt",  # Detection model
        "training/crack_detector/weights/best.pt"  # Fallback
    ]

    model_path = None
    for path in model_paths:
        if os.path.exists(path):
            model_path = path
            break

    if not model_path:
        print(" No trained model found! Run train_segmentation_model.py first")
        return

    print(f"Using model: {model_path}")

    # Check if it's a segmentation model
    is_segmentation = "segmentation" in model_path.lower()
    print(f" Model type: {'Segmentation' if is_segmentation else 'Detection'}")

    # Initialize detector
    detector = EnhancedCrackDetector(crack_model_path=model_path)

    # Test with various image formats
    test_folders = [
        "test_images",
        "input_images",
        "samples",
    ]

    # Search for test images
    found_images = []
    for folder in test_folders:
        if os.path.exists(folder):
            for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']:
                found_images.extend(Path(folder).glob(f"*{ext}"))
                found_images.extend(Path(folder).glob(f"*{ext.upper()}"))

    # Remove duplicates
    found_images = list(set(found_images))

    if found_images:
        print(f"Found {len(found_images)} test images:")
        for img in found_images[:5]:
            print(f"    {img}")

        # Test with first found image
        test_image = str(found_images[0])
        print(f"\n Testing with: {test_image}")

        try:
            # Try with lower confidence for segmentation models
            confidence = 0.15 if is_segmentation else 0.3
            iou_threshold = 0.3  # ADDED: Strong duplicate removal
            print(f" Using confidence threshold: {confidence}")
            print(f" Using IOU threshold: {iou_threshold}")  # ADDED
            detector.visualize_complete_analysis(test_image, confidence=confidence,
                                                 iou_threshold=iou_threshold)  # UPDATED
        except Exception as e:
            print(f" Error testing {test_image}: {e}")
            # If there's an error with the new parameter, try the old way
            try:
                print(" Trying with default IOU threshold...")
                detector.visualize_complete_analysis(test_image, confidence=confidence)
            except Exception as e2:
                print(f" Error with default parameters: {e2}")
                import traceback
                traceback.print_exc()

    else:
        print(" No test images found!")

        print("1. Add test images to a 'test_images' folder")
        print("2. Or use images from your Roboflow dataset")
        print("3. Supported formats: JPG, JPEG, PNG, BMP, TIFF, WEBP")


def test_single_image(image_path):
    model_paths = [
        "training/crack_segmentation/weights/best.pt",
        "training/enhanced_crack_detector/weights/best.pt",
        "training/crack_detector/weights/best.pt"
    ]

    model_path = None
    for path in model_paths:
        if os.path.exists(path):
            model_path = path
            break

    if not model_path:
        print("No trained model found!")
        return

    detector = EnhancedCrackDetector(crack_model_path=model_path)

    if not os.path.exists(image_path):
        print(f" Image not found: {image_path}")
        return

    if not detector.is_supported_image(image_path):
        print(f" Unsupported image format: {Path(image_path).suffix}")
        return

    print(f" Testing specific image: {image_path}")

    # Use lower confidence for segmentation models
    is_segmentation = "segmentation" in model_path.lower()
    confidence = 0.1 if is_segmentation else 0.3
    iou_threshold = 0

    print(f" Using confidence threshold: {confidence}")
    print(f" Using IOU threshold: {iou_threshold}")  # ADDED

    detector.visualize_complete_analysis(image_path, confidence=confidence, iou_threshold=iou_threshold)  # UPDATED


if __name__ == "__main__":
    enhanced_quick_test()