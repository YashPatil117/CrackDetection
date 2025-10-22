import os
from ultralytics import YOLO
from pathlib import Path
import yaml
import shutil
import random
import torch


def check_dataset_complete():
    """Check if dataset is complete and ready for segmentation training"""
    dataset_path = Path("damage_detection.v1i.yolov8")

    print("🔍 CHECKING DATASET COMPLETENESS FOR SEGMENTATION")
    print(f"📁 Dataset path: {dataset_path.absolute()}")
    print("=" * 50)

    if not dataset_path.exists():
        print("❌ Dataset folder not found!")
        print("📂 Available folders in current directory:")
        for item in Path('.').iterdir():
            if item.is_dir():
                print(f"   📂 {item.name}")
        return False

    # Check train folder structure
    train_images = dataset_path / "train" / "images"
    train_labels = dataset_path / "train" / "labels"

    print(f"📸 Train images: {train_images.exists()}")
    print(f"📝 Train labels: {train_labels.exists()}")

    if not train_images.exists():
        print("❌ Train images folder not found!")
        return False

    if not train_labels.exists():
        print("❌ Train labels folder not found!")
        return False

    # Count files
    image_files = list(train_images.glob("*.*"))
    label_files = list(train_labels.glob("*.txt"))

    print(f"🖼 Training images found: {len(image_files)}")
    print(f"📄 Training labels found: {len(label_files)}")

    if len(image_files) == 0:
        print("❌ No training images found!")
        return False

    if len(label_files) == 0:
        print("❌ No training labels found!")
        return False

    # Check if labels are segmentation format (polygon coordinates)
    print("\n🔍 Checking label format...")
    segmentation_labels = 0
    bbox_labels = 0

    for label_file in label_files[:5]:  # Check first 5 labels
        try:
            with open(label_file, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) > 5:  # Segmentation has multiple coordinates
                        segmentation_labels += 1
                    else:
                        bbox_labels += 1
        except:
            pass

    print(f"📊 Label types - Segmentation: {segmentation_labels}, BBox: {bbox_labels}")

    # Check data.yaml
    yaml_file = dataset_path / "data.yaml"
    print(f"📄 data.yaml: {yaml_file.exists()}")

    if not yaml_file.exists():
        print("❌ data.yaml not found!")
        return False

    # Verify data.yaml content
    try:
        with open(yaml_file, 'r') as f:
            data_config = yaml.safe_load(f)

        print(f"🎯 Classes: {data_config.get('names', [])}")
        print(f"🔢 Number of classes: {data_config.get('nc', 0)}")

    except Exception as e:
        print(f"❌ Error reading data.yaml: {e}")
        return False

    print("✅ Dataset structure is good for segmentation training!")
    return True


def create_validation_split():
    """Create validation split if it doesn't exist"""
    dataset_path = Path("damage_detection.v1i.yolov8")

    print("\n🔄 CHECKING VALIDATION SPLIT")
    print("=" * 50)

    # Check if valid folder already exists
    valid_images = dataset_path / "valid" / "images"
    if valid_images.exists():
        valid_count = len(list(valid_images.glob("*.*")))
        print(f"✅ Validation folder exists with {valid_count} images")
        return True

    print("📦 Creating validation split...")

    train_images_path = dataset_path / "train" / "images"
    image_files = list(train_images_path.glob("*.*"))

    print(f"📊 Total training images: {len(image_files)}")

    if len(image_files) < 5:
        print("❌ Not enough images for validation split")
        return False

    # Create validation split (80% train, 20% validation)
    random.shuffle(image_files)
    split_index = int(0.8 * len(image_files))
    train_files = image_files[:split_index]
    val_files = image_files[split_index:]

    print(f"📈 Split: {len(train_files)} train, {len(val_files)} validation")

    # Create valid folder structure
    valid_path = dataset_path / "valid"
    (valid_path / "images").mkdir(parents=True, exist_ok=True)
    (valid_path / "labels").mkdir(parents=True, exist_ok=True)

    # Copy validation files
    copied_count = 0
    for img_file in val_files:
        try:
            # Copy image
            shutil.copy2(img_file, valid_path / "images" / img_file.name)

            # Copy corresponding label
            label_file = dataset_path / "train" / "labels" / f"{img_file.stem}.txt"
            if label_file.exists():
                shutil.copy2(label_file, valid_path / "labels" / f"{img_file.stem}.txt")
                copied_count += 1
        except Exception as e:
            print(f"⚠️  Error copying {img_file.name}: {e}")

    print(f"✅ Created validation split: {len(val_files)} images, {copied_count} labels")
    return True


def train_crack_segmentation_model():
    """Main training function for segmentation model"""

    print("🚀 STARTING PIXEL-PERFECT CRACK SEGMENTATION TRAINING")
    print("=" * 50)

    # Step 1: Check dataset
    if not check_dataset_complete():
        print("❌ Dataset not ready for training")
        return False

    # Step 2: Create validation split
    if not create_validation_split():
        print("❌ Failed to create validation split")
        return False

    # Step 3: Setup training
    dataset_path = Path("damage_detection.v1i.yolov8")
    dataset_config = str(dataset_path / "data.yaml")

    print(f"\n🎯 SEGMENTATION TRAINING CONFIGURATION")
    print("=" * 50)
    print(f"📁 Dataset config: {dataset_config}")

    # Check device
    device = 'cpu'
    if torch.cuda.is_available():
        device = 0
        print("🔧 Device: GPU (CUDA)")
        print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")
    else:
        print("🔧 Device: CPU")

    try:
        # Load segmentation model (YOLOv8-seg)
        print("🔧 Loading YOLOv8 segmentation model...")
        model = YOLO('yolov8n-seg.pt')  # Segmentation model
        print("✅ Segmentation model loaded successfully")

        # Start segmentation training
        print("🎯 Starting pixel-perfect segmentation training...")
        print("⏳ This may take a while...")

        results = model.train(
            data=dataset_config,
            epochs=15,  # More epochs for better segmentation
            imgsz=640,
            batch=4,  # Smaller batch for segmentation (memory intensive)
            name='crack_segmentation',
            project='training',
            save=True,
            patience=20,  # More patience for segmentation
            lr0=0.01,
            device=device,
            workers=2,  # More workers for data loading
            verbose=True,
            augment=True,  # Augmentation for segmentation
            cache=True,  # Cache images for faster training
            overlap_mask=True,  # Important for segmentation
            mask_ratio=4,  # Mask ratio for segmentation
            # Segmentation-specific parameters
            box=7.5,  # Box loss gain
            cls=0.5,  # Class loss gain
            dfl=1.5,  # Distribution Focal Loss gain
            # Optimization
            optimizer='AdamW',  # Better for segmentation
            weight_decay=0.0005,
            momentum=0.937,
            warmup_epochs=3,
            warmup_momentum=0.8,
            close_mosaic=10,
        )

        print("✅ Segmentation training completed successfully!")
        print("💾 Model saved in: training/crack_segmentation/weights/best.pt")

        # Print training results
        if hasattr(results, 'results_dict'):
            print(f"\n📊 TRAINING RESULTS:")
            print(f"   📈 mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.3f}")
            print(f"   📈 mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A'):.3f}")
            print(f"   🎯 Precision: {results.results_dict.get('metrics/precision(B)', 'N/A'):.3f}")
            print(f"   🔍 Recall: {results.results_dict.get('metrics/recall(B)', 'N/A'):.3f}")

        return True

    except Exception as e:
        print(f"❌ Segmentation training failed: {e}")
        print("\n🔧 TROUBLESHOOTING:")
        print("1. Check if labels are in segmentation format (polygon coordinates)")
        print("2. Try reducing batch size to 2 if GPU memory is low")
        print("3. Check disk space for cache")
        print("4. Verify data.yaml has correct class names")
        print("5. Ensure images and labels are properly paired")
        return False


def validate_segmentation_model():
    """Validate the trained segmentation model"""
    print("\n🔍 VALIDATING SEGMENTATION MODEL")
    print("=" * 50)

    model_path = "training/crack_segmentation/weights/best.pt"

    if not os.path.exists(model_path):
        print("❌ Trained model not found!")
        return False

    try:
        model = YOLO(model_path)
        dataset_config = "damage_detection.v1i.yolov8/data.yaml"

        print("🧪 Running validation...")
        results = model.val(
            data=dataset_config,
            split='val',  # Use validation split
            imgsz=640,
            batch=4,
            save_json=True,  # Save results as JSON
            save_hybrid=True,  # Save hybrid labels
            conf=0.25,  # Confidence threshold
            iou=0.6,  # IoU threshold
        )

        print("✅ Validation completed!")
        return True

    except Exception as e:
        print(f"❌ Validation failed: {e}")
        return False


if __name__ == "__main__":
    print("CRACK SEGMENTATION TRAINING SCRIPT")
    print("=" * 60)

    success = train_crack_segmentation_model()

    if success:
        print("\n🎉 SEGMENTATION TRAINING SUCCESSFUL!")
        print("=" * 50)
        # print("Next steps:")
        # print("1. Run validation: python your_script.py (with validate_segmentation_model())")
        # print("2. Test the model: python test_simple.py")
        # print("3. Check results in 'training/crack_segmentation' folder")
        # print("4. Look for masks and pixel-perfect predictions!")

        # Optional: Run validation
        validate_segmentation_model()
    else:
        print("\n💥 SEGMENTATION TRAINING FAILED")
        print("Check the errors above and try again")