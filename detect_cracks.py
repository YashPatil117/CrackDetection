import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import cv2
import numpy as np
import yaml
from PIL import Image, ExifTags
import matplotlib.pyplot as plt
from ultralytics import YOLO


class EnhancedCrackDetector:
    """
    Enhanced crack detector and structure analyzer.
    - Uses an Ultralytics YOLO model for crack detection (detection or segmentation).
    - Optionally uses a separate structure classification model; otherwise falls back to geometric analysis.
    - Provides visualization, ground-truth parsing, comparison, and reporting.
    """

    def __init__(self,
                 crack_model_path: Optional[str] = None,
                 structure_model_path: Optional[str] = None,
                 data_yaml_path: Optional[str] = None):
        # Load config (class names etc.)
        self.data_config = self._load_data_config(data_yaml_path)
        self.class_names = self.data_config.get('names', ['Crack', 'Exposed rebar', 'Spalling'])
        self.supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

        # Find or validate the crack model path
        if crack_model_path is None:
            crack_model_path = self._find_model_path()

        if not os.path.exists(crack_model_path):
            raise FileNotFoundError(f"Crack model not found: {crack_model_path}")

        # Load YOLO model for cracks
        self.model = YOLO(crack_model_path)
        # Detect whether segmentation capabilities are present
        self.is_segmentation = hasattr(getattr(self.model, "model", None), 'segment')

        # Load optional structure classification model
        self.structure_model = None
        if structure_model_path and os.path.exists(structure_model_path):
            try:
                self.structure_model = YOLO(structure_model_path)
            except Exception:
                self.structure_model = None

        # Print small summary
        print(f"Model loaded: {crack_model_path}")
        print(f"Model type: {'Segmentation' if self.is_segmentation else 'Detection'}")
        print(f"Classes: {self.class_names}")

    # --------------------------
    # Configuration & helpers
    # --------------------------
    def _load_data_config(self, data_yaml_path: Optional[str]) -> Dict:
        default_config = {'names': ['Crack', 'Exposed rebar', 'Spalling'], 'nc': 3}
        if data_yaml_path and os.path.exists(data_yaml_path):
            try:
                with open(data_yaml_path, 'r') as f:
                    cfg = yaml.safe_load(f)
                    if isinstance(cfg, dict):
                        return cfg
            except Exception:
                print("Warning: Could not load data YAML; using default configuration.")
        return default_config

    def _find_model_path(self) -> str:
        possible_paths = [
            "training/crack_segmentation/weights/best.pt",
            "training/enhanced_crack_detector/weights/best.pt",
            "weights/best.pt",
            "runs/detect/train/weights/best.pt"
        ]
        for p in possible_paths:
            if os.path.exists(p):
                return p
        raise FileNotFoundError("No model found in common locations; please provide crack_model_path.")

    def is_supported_image(self, image_path: str) -> bool:
        return Path(image_path).suffix.lower() in self.supported_formats

    # --------------------------
    # YOLO label parsing
    # --------------------------
    def parse_yolo_annotations(self, label_path: str, img_width: int, img_height: int) -> List[Dict]:
        """
        Parse YOLO annotation file and return list of dicts:
          { 'class_id', 'class_name', 'points', 'type' }
        Accepts both bbox (class x y w h) and polygon (class x1 y1 x2 y2 ...).
        """
        if not os.path.exists(label_path):
            return []

        annotations = []
        try:
            with open(label_path, 'r') as f:
                lines = [ln.strip() for ln in f.readlines() if ln.strip()]
        except Exception:
            return []

        for line in lines:
            try:
                parts = list(map(float, line.split()))
            except Exception:
                continue
            if len(parts) < 5:
                continue

            class_id = int(parts[0])
            points = []
            if len(parts) == 5:
                x_center, y_center, w_rel, h_rel = parts[1:5]
                x1 = (x_center - w_rel / 2) * img_width
                y1 = (y_center - h_rel / 2) * img_height
                x2 = (x_center + w_rel / 2) * img_width
                y2 = (y_center + h_rel / 2) * img_height
                points = [(x1, y1), (x2, y2)]
                ann_type = 'bbox'
            else:
                coords = parts[1:]
                pts = []
                for i in range(0, len(coords), 2):
                    if i + 1 < len(coords):
                        x = coords[i] * img_width
                        y = coords[i + 1] * img_height
                        pts.append((x, y))
                points = pts
                ann_type = 'polygon'

            annotations.append({
                'class_id': class_id,
                'class_name': self.class_names[class_id] if class_id < len(self.class_names) else f"Class_{class_id}",
                'points': points,
                'type': ann_type
            })

        return annotations

    # --------------------------
    # Image preprocessing
    # --------------------------
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """
        Load image with PIL to preserve EXIF orientation, convert to BGR (OpenCV).
        Returns OpenCV BGR image (np.ndarray).
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        try:
            with Image.open(image_path) as img:
                img = self._fix_orientation(img)
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                arr = np.array(img)
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                return bgr
        except Exception:
            # Fallback
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Unable to read image: {image_path}")
            return img

    @staticmethod
    def _fix_orientation(img: Image.Image) -> Image.Image:
        """
        Fix orientation using EXIF Orientation if present.
        """
        try:
            exif = img.getexif()
            orientation_tag = None
            for tag, name in ExifTags.TAGS.items():
                if name == 'Orientation':
                    orientation_tag = tag
                    break
            if exif and orientation_tag and orientation_tag in exif:
                orientation = exif[orientation_tag]
                if orientation == 3:
                    img = img.rotate(180, expand=True)
                elif orientation == 6:
                    img = img.rotate(270, expand=True)
                elif orientation == 8:
                    img = img.rotate(90, expand=True)
        except Exception:
            pass
        return img

    # --------------------------
    # IMPROVED Structure Analysis
    # --------------------------
    def enhanced_structure_analysis(self, image: np.ndarray) -> Dict:
        """
        IMPROVED structure classification to properly distinguish:
        - CONCRETE: beams, columns, slabs (structural elements with complex geometry)
        - WALL: plain walls (uniform, flat, regular patterns)
        """
        h, w = image.shape[:2]
        aspect_ratio = w / h if h != 0 else 0

        # Convert to different color spaces for analysis
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

        # 1. GEOMETRIC COMPLEXITY - Concrete has more complex geometry
        geometric_complexity = self._analyze_geometric_complexity(gray)

        # 2. TEXTURE UNIFORMITY - Walls have more uniform texture
        texture_uniformity = self._analyze_texture_uniformity(gray)

        # 3. EDGE STRUCTURE ANALYSIS - Concrete has more structural edges
        edge_structure = self._analyze_edge_structure(gray)

        # 4. PATTERN REGULARITY - Walls have regular patterns (bricks, tiles)
        pattern_regularity = self._analyze_pattern_regularity(gray)

        # 5. SHAPE ANALYSIS - Concrete elements have specific shapes/angles
        shape_analysis = self._analyze_structural_shapes(gray)

        # 6. COLOR CONSISTENCY - Walls have more consistent color
        color_consistency = self._analyze_color_consistency(lab)

        print(f"DEBUG - IMPROVED Structure Analysis:")
        print(f"  Aspect Ratio: {aspect_ratio:.3f}")
        print(f"  Geometric Complexity: {geometric_complexity:.3f}")
        print(f"  Texture Uniformity: {texture_uniformity:.3f}")
        print(f"  Edge Structure: {edge_structure:.3f}")
        print(f"  Pattern Regularity: {pattern_regularity:.3f}")
        print(f"  Shape Analysis: {shape_analysis:.3f}")
        print(f"  Color Consistency: {color_consistency:.3f}")

        # Calculate scores based on IMPROVED features
        wall_score = 0.0
        concrete_score = 0.0

        # WALL CHARACTERISTICS (plain walls)
        if texture_uniformity > 0.7:  # High texture uniformity
            wall_score += 0.25
            print("  + Wall: High texture uniformity")
        if pattern_regularity > 0.6:  # Regular patterns (bricks, tiles)
            wall_score += 0.25
            print("  + Wall: Regular patterns")
        if color_consistency > 0.6:  # Consistent color
            wall_score += 0.20
            print("  + Wall: Consistent color")
        if geometric_complexity < 0.3:  # Simple geometry
            wall_score += 0.15
            print("  + Wall: Simple geometry")
        if edge_structure < 0.4:  # Few structural edges
            wall_score += 0.15
            print("  + Wall: Few structural edges")

        # CONCRETE CHARACTERISTICS (beams, columns, slabs)
        if geometric_complexity > 0.6:  # Complex geometry
            concrete_score += 0.25
            print("  + Concrete: Complex geometry")
        if edge_structure > 0.5:  # Many structural edges
            concrete_score += 0.25
            print("  + Concrete: Structural edges")
        if shape_analysis > 0.5:  # Detected structural shapes
            concrete_score += 0.20
            print("  + Concrete: Structural shapes detected")
        if texture_uniformity < 0.4:  # Rough, non-uniform texture
            concrete_score += 0.15
            print("  + Concrete: Non-uniform texture")
        if pattern_regularity < 0.3:  # Irregular patterns
            concrete_score += 0.15
            print("  + Concrete: Irregular patterns")

        print(f"  Raw Scores - Wall: {wall_score:.3f}, Concrete: {concrete_score:.3f}")

        # Normalize scores
        total = wall_score + concrete_score
        if total > 0:
            wall_score /= total
            concrete_score /= total

        print(f"  Normalized - Wall: {wall_score:.3f}, Concrete: {concrete_score:.3f}")

        # Determine structure type with clearer thresholds
        if wall_score > 0.65:  # Clear wall characteristics
            structure_type = 'wall'
            confidence = wall_score
            print(f"  Result: WALL (confidence: {confidence:.3f})")
        else:
            structure_type = 'concrete'
            confidence = concrete_score
            print(f"  Result: CONCRETE (confidence: {confidence:.3f})")

        return {
            'structure_type': structure_type,
            'confidence': round(confidence, 3),
            'all_scores': {
                'wall': round(wall_score, 3),
                'concrete': round(concrete_score, 3)
            },
            'features': {
                'aspect_ratio': round(aspect_ratio, 3),
                'geometric_complexity': round(geometric_complexity, 3),
                'texture_uniformity': round(texture_uniformity, 3),
                'edge_structure': round(edge_structure, 3),
                'pattern_regularity': round(pattern_regularity, 3),
                'shape_analysis': round(shape_analysis, 3),
                'color_consistency': round(color_consistency, 3),
            },
            'method': 'improved_structural_analysis'
        }

    def _analyze_geometric_complexity(self, gray: np.ndarray) -> float:
        """Analyze geometric complexity - concrete has more complex shapes"""
        try:
            # Use contour analysis to detect complex shapes
            edges = cv2.Canny(gray, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if not contours:
                return 0.0

            total_complexity = 0
            for contour in contours:
                if len(contour) > 5:  # Need enough points for shape analysis
                    # Calculate contour complexity (perimeter^2 / area)
                    area = cv2.contourArea(contour)
                    perimeter = cv2.arcLength(contour, True)
                    if area > 0:
                        complexity = (perimeter ** 2) / area
                        total_complexity += complexity

            # Normalize complexity score
            avg_complexity = total_complexity / len(contours)
            normalized_complexity = min(avg_complexity / 1000.0, 1.0)
            return normalized_complexity
        except Exception as e:
            print(f"Error in geometric complexity analysis: {e}")
            return 0.5

    def _analyze_texture_uniformity(self, gray: np.ndarray) -> float:
        """Analyze how uniform the texture is (walls have uniform texture)"""
        try:
            # Calculate local binary patterns for texture analysis
            lbp = self._calculate_lbp(gray)
            # Uniform textures have lower variance in LBP
            texture_std = np.std(lbp)
            # Normalize to 0-1 (lower = more uniform)
            uniformity = 1.0 - min(texture_std / 50.0, 1.0)
            return uniformity
        except Exception as e:
            print(f"Error in texture uniformity analysis: {e}")
            return 0.5

    def _calculate_lbp(self, image: np.ndarray) -> np.ndarray:
        """Calculate Local Binary Pattern for texture analysis"""
        lbp = np.zeros_like(image, dtype=np.uint8)
        height, width = image.shape

        for i in range(1, height - 1):
            for j in range(1, width - 1):
                center = image[i, j]
                code = 0
                code |= (image[i - 1, j - 1] > center) << 7
                code |= (image[i - 1, j] > center) << 6
                code |= (image[i - 1, j + 1] > center) << 5
                code |= (image[i, j + 1] > center) << 4
                code |= (image[i + 1, j + 1] > center) << 3
                code |= (image[i + 1, j] > center) << 2
                code |= (image[i + 1, j - 1] > center) << 1
                code |= (image[i, j - 1] > center) << 0
                lbp[i, j] = code
        return lbp

    def _analyze_edge_structure(self, gray: np.ndarray) -> float:
        """Analyze structural edges (concrete has more straight structural edges)"""
        try:
            # Detect edges
            edges = cv2.Canny(gray, 50, 150)

            # Detect lines using Hough Transform
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50,
                                    minLineLength=30, maxLineGap=10)

            if lines is None:
                return 0.0

            # Calculate edge density from lines
            line_density = len(lines) / (gray.shape[0] * gray.shape[1]) * 10000
            normalized_density = min(line_density / 50.0, 1.0)

            return normalized_density
        except Exception as e:
            print(f"Error in edge structure analysis: {e}")
            return 0.5

    def _analyze_pattern_regularity(self, gray: np.ndarray) -> float:
        """Analyze pattern regularity using Fourier transform"""
        try:
            # Apply Fourier transform to detect regular patterns
            f_transform = np.fft.fft2(gray)
            f_shift = np.fft.fftshift(f_transform)
            magnitude_spectrum = np.log(np.abs(f_shift) + 1)

            # Regular patterns (walls) have distinct peaks in frequency domain
            center = np.array(magnitude_spectrum.shape) // 2
            y, x = np.ogrid[-center[0]:magnitude_spectrum.shape[0] - center[0],
            -center[1]:magnitude_spectrum.shape[1] - center[1]]
            mask = x * x + y * y <= min(center) ** 2

            # Calculate energy distribution
            center_energy = np.mean(magnitude_spectrum[mask])
            total_energy = np.mean(magnitude_spectrum)

            if total_energy > 0:
                regularity = center_energy / total_energy
                return min(regularity, 1.0)
            return 0.0
        except Exception as e:
            print(f"Error in pattern regularity analysis: {e}")
            return 0.5

    def _analyze_structural_shapes(self, gray: np.ndarray) -> float:
        """Detect structural shapes like rectangles (beams, columns)"""
        try:
            edges = cv2.Canny(gray, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            structural_shapes = 0
            total_contours = len(contours)

            if total_contours == 0:
                return 0.0

            for contour in contours:
                if len(contour) >= 4:
                    # Approximate contour to polygon
                    epsilon = 0.02 * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)

                    # Check if it's a quadrilateral (structural shape)
                    if len(approx) == 4:
                        structural_shapes += 1

            return structural_shapes / total_contours
        except Exception as e:
            print(f"Error in structural shape analysis: {e}")
            return 0.5

    def _analyze_color_consistency(self, lab: np.ndarray) -> float:
        """Analyze color consistency (walls have consistent color)"""
        try:
            # Use LAB color space for better perceptual color difference
            lab_std = np.std(lab, axis=(0, 1))
            color_variation = np.mean(lab_std) / 50.0
            # Invert to get consistency (lower variation = higher consistency)
            consistency = 1.0 - min(color_variation, 1.0)
            return consistency
        except Exception as e:
            print(f"Error in color consistency analysis: {e}")
            return 0.5

    # --------------------------
    # Structure classification wrapper
    # --------------------------
    def classify_structure(self, image: np.ndarray) -> Dict:
        """
        Structure classification - Uses improved structural analysis
        """
        # If structure model exists, use it
        if self.structure_model:
            try:
                results = self.structure_model(image)
                res0 = results[0]
                if getattr(res0, "probs", None) is not None:
                    probs = res0.probs.data.tolist()
                    labels = ['wall', 'concrete'][:len(probs)]
                    max_prob = max(probs)
                    idx = probs.index(max_prob)
                    return {
                        'structure_type': labels[idx],
                        'confidence': float(max_prob),
                        'all_scores': dict(zip(labels, probs)),
                        'method': 'model'
                    }
            except Exception:
                pass

        # Use improved structural analysis
        return self.enhanced_structure_analysis(image)

    # --------------------------
    # Crack detection wrapper
    # --------------------------
    def detect_cracks_with_structure(self, image_path: str, confidence: float = 0.3,
                                     iou_threshold: float = 0.5,  # NEW: IOU threshold for NMS
                                     compare_with_gt: bool = False) -> Dict:
        """
        Top-level function to run structure classification and crack detection
        with improved duplicate detection handling.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = self.preprocess_image(image_path)
        original = image.copy()

        # Classify structure
        structure_info = self.classify_structure(image)

        # Run YOLO detection/segmentation with STRONGER NMS
        print(f"\nRUNNING YOLO DETECTION WITH CONFIDENCE: {confidence}, IOU: {iou_threshold}")

        # Use iou parameter for better duplicate suppression
        if self.is_segmentation:
            results = self.model(image, conf=confidence, iou=iou_threshold, retina_masks=True)
        else:
            results = self.model(image, conf=confidence, iou=iou_threshold)  # Added iou parameter

        result = results[0]

        # DEBUG: Check what YOLO actually found
        print(f"YOLO RAW RESULTS:")
        if hasattr(result, 'boxes') and result.boxes is not None:
            print(f"  - Boxes found: {len(result.boxes)}")
            for i, box in enumerate(result.boxes):
                if hasattr(box, 'cls') and box.cls is not None:
                    class_id = int(box.cls[0].item())
                    class_name = result.names[class_id] if class_id < len(result.names) else f"Class_{class_id}"
                    conf = float(box.conf[0].item()) if hasattr(box, 'conf') and box.conf is not None else 0.0
                    print(f"    Box {i + 1}: {class_name} (confidence: {conf:.3f})")

        # Extract detections info
        detection_info = self._extract_detailed_detections(result, image.shape, structure_info)

        # APPLY ADDITIONAL DUPLICATE REMOVAL (NEW)
        detection_info = self._remove_duplicate_detections(detection_info, iou_threshold)

        # Create visualization
        result_image = self._create_enhanced_visualization(original, result, detection_info, structure_info)

        if compare_with_gt:
            label_path = image_path.replace('images', 'labels').replace(Path(image_path).suffix, '.txt')
            gt_annotations = self.parse_yolo_annotations(label_path, image.shape[1], image.shape[0])
            self._compare_with_ground_truth(detection_info, gt_annotations)

        return {
            'result_image': result_image,
            'detections': detection_info,
            'structure_info': structure_info,
            'image_shape': image.shape,
            'model_type': 'segmentation' if self.is_segmentation else 'detection'
        }

    def _remove_duplicate_detections(self, detections: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
        """
        Remove duplicate detections using Non-Maximum Suppression (NMS).
        Keeps only the highest confidence detection when multiple boxes overlap too much.
        """
        if len(detections) <= 1:
            return detections

        print(f"Applying NMS to remove duplicates from {len(detections)} detections...")

        # Sort by confidence (highest first)
        detections.sort(key=lambda x: x['confidence'], reverse=True)

        filtered_detections = []

        while detections:
            # Take the highest confidence detection
            best_det = detections.pop(0)
            filtered_detections.append(best_det)

            # Remove duplicates that overlap too much with the best detection
            detections = [det for det in detections
                          if self._calculate_iou(best_det, det) < iou_threshold]

        print(f"After NMS: {len(filtered_detections)} detections remaining")
        return filtered_detections
    #
    # def _calculate_iou(self, det1: Dict, det2: Dict) -> float:
    #     """
    #     Calculate Intersection over Union (IOU) between two detections.
    #     """
    #     # Get bounding boxes
    #     if det1.get('detection_type') == 'segmentation':
    #         box1 = det1.get('bounding_box', [0, 0, 0, 0])
    #     else:
    #         box1 = det1.get('bbox', [0, 0, 0, 0])
    #
    #     if det2.get('detection_type') == 'segmentation':
    #         box2 = det2.get('bounding_box', [0, 0, 0, 0])
    #     else:
    #         box2 = det2.get('bbox', [0, 0, 0, 0])
    #
    #     x11, y1_1, x2_1, y2_1 = box1
    #     x1_2, y1_2, x2_2, y2_2 = box2
    #
    #     # Calculate intersection area
    #     x_left = max(x1_1, x1_2)
    #     y_top = max(y1_1, y1_2)
    #     x_right = min(x2_1, x2_2)
    #     y_bottom = min(y2_1, y2_2)
    #
    #     if x_right < x_left or y_bottom < y_top:
    #         return 0.0
    #
    #     intersection_area = (x_right - x_left) * (y_bottom - y_top)
    #
    #     # Calculate union area
    #     area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    #     area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    #     union_area = area1 + area2 - intersection_area
    #
    #     if union_area == 0:
    #         return 0.0
    #
    #     return intersection_area / union_area
    def _calculate_iou(self, det1: Dict, det2: Dict) -> float:
        """
        Calculate Intersection over Union (IOU) between two detections.
        """
        # Get bounding boxes
        if det1.get('detection_type') == 'segmentation':
            box1 = det1.get('bounding_box', [0, 0, 0, 0])
        else:
            box1 = det1.get('bbox', [0, 0, 0, 0])

        if det2.get('detection_type') == 'segmentation':
            box2 = det2.get('bounding_box', [0, 0, 0, 0])
        else:
            box2 = det2.get('bbox', [0, 0, 0, 0])

        # FIXED: Use proper variable names (no underscores in numbers)
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2

        # Convert to integers
        x1_1, y1_1, x2_1, y2_1 = int(x1_1), int(y1_1), int(x2_1), int(y2_1)
        x1_2, y1_2, x2_2, y2_2 = int(x1_2), int(y1_2), int(x2_2), int(y2_2)

        # Calculate intersection area
        x_left = max(x1_1, x1_2)
        y_top = max(y1_1, y1_2)
        x_right = min(x2_1, x2_2)
        y_bottom = min(y2_1, y2_2)

        if x_right < x_left or y_bottom < y_top:
            return 0.0

        intersection_area = (x_right - x_left) * (y_bottom - y_top)

        # Calculate union area
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = area1 + area2 - intersection_area

        if union_area == 0:
            return 0.0

        return intersection_area / union_area

    def _extract_detailed_detections(self, result, image_shape: Tuple[int, int, int], structure_info: Dict) -> List[
        Dict]:
        """
        Extract detection details from Ultralytics result object.
        """
        detections = []
        height, width = image_shape[:2]

        print(f"DEBUG: YOLO result boxes: {len(result.boxes) if result.boxes is not None else 0}")

        # Detection (bounding box) path - PRIMARY METHOD
        if getattr(result, 'boxes', None) is not None and len(result.boxes) > 0:
            print(f"DEBUG: Processing {len(result.boxes)} detection boxes")
            for i, box in enumerate(result.boxes):
                try:
                    # Extract basic info
                    confidence = float(box.conf[0].item()) if hasattr(box, 'conf') and box.conf is not None else 0.0
                    class_id = int(box.cls[0].item()) if hasattr(box, 'cls') and box.cls is not None else 0
                    class_name = result.names[class_id] if class_id < len(result.names) else f"Class_{class_id}"

                    # Extract bounding box
                    bbox = box.xyxy[0].tolist() if hasattr(box, 'xyxy') and box.xyxy is not None else [0, 0, 0, 0]

                    print(f"DEBUG: Detection {i + 1} - {class_name} (conf: {confidence:.3f}) at {bbox}")

                    # Calculate bbox metrics
                    bbox_width = bbox[2] - bbox[0]
                    bbox_height = bbox[3] - bbox[1]
                    bbox_area = float(bbox_width * bbox_height)
                    area_percentage = float((bbox_area / (width * height)) * 100) if (width * height) > 0 else 0.0

                    # Calculate center coordinates
                    x_center = (bbox[0] + bbox[2]) / 2
                    y_center = (bbox[1] + bbox[3]) / 2

                    detections.append({
                        'id': i + 1,
                        'class': class_name,
                        'confidence': confidence,
                        'bbox': [int(coord) for coord in bbox],
                        'bbox_area': bbox_area,
                        'area_percentage': area_percentage,
                        'center_coordinates': (int(x_center), int(y_center)),
                        'structure_type': structure_info['structure_type'],
                        'detection_type': 'detection'
                    })

                except Exception as e:
                    print(f"DEBUG: Error processing box {i}: {e}")
                    continue

        # Segmentation path (secondary) - ONLY if no boxes were found above
        elif self.is_segmentation and getattr(result, 'masks', None) is not None:
            print("DEBUG: Processing segmentation masks")
            masks = result.masks.data
            boxes = getattr(result, 'boxes', [])
            for i, (mask, box) in enumerate(zip(masks, boxes)):
                try:
                    mask_np = mask.cpu().numpy()
                    mask_resized = cv2.resize(mask_np, (width, height))
                    crack_pixels = int(np.sum(mask_resized > 0.5))

                    # Only include if we actually found pixels
                    if crack_pixels > 0:
                        total_pixels = width * height
                        area_percentage = float((crack_pixels / total_pixels) * 100) if total_pixels > 0 else 0.0

                        bbox = box.xyxy[0].tolist() if hasattr(box, 'xyxy') and box.xyxy is not None else [0, 0, 0, 0]
                        confidence = float(box.conf[0].item()) if hasattr(box, 'conf') and box.conf is not None else 0.0
                        class_id = int(box.cls[0].item()) if hasattr(box, 'cls') and box.cls is not None else 0
                        class_name = result.names[class_id] if class_id < len(result.names) else f"Class_{class_id}"

                        # Calculate center coordinates
                        x_center = (bbox[0] + bbox[2]) / 2
                        y_center = (bbox[1] + bbox[3]) / 2

                        detections.append({
                            'id': i + 1,
                            'class': class_name,
                            'confidence': confidence,
                            'pixel_area': crack_pixels,
                            'area_percentage': area_percentage,
                            'bounding_box': [int(coord) for coord in bbox],
                            'center_coordinates': (int(x_center), int(y_center)),
                            'structure_type': structure_info['structure_type'],
                            'detection_type': 'segmentation'
                        })

                except Exception as e:
                    print(f"DEBUG: Error processing mask {i}: {e}")
                    continue

        print(f"DEBUG: Total detections extracted: {len(detections)}")
        return detections

    # --------------------------
    # Visualization
    # --------------------------
    def _create_enhanced_visualization(self, image: np.ndarray, result, detection_info: List[Dict],
                                       structure_info: Dict) -> np.ndarray:
        """
        Compose segmentation or detection visual, then add annotations and labels.
        """
        if self.is_segmentation and getattr(result, 'masks', None) is not None:
            viz = self._create_segmentation_viz(image, result, structure_info)
        else:
            viz = self._create_detection_viz(image, result)

        viz = self._add_comprehensive_annotations(viz, detection_info, structure_info)
        return viz

    def _create_segmentation_viz(self, image: np.ndarray, result, structure_info: Dict) -> np.ndarray:
        out = image.copy()
        color = self._get_structure_color(structure_info['structure_type'])
        if getattr(result, 'masks', None) is None:
            return out

        for mask in result.masks.data:
            try:
                mask_np = mask.cpu().numpy()
                mask_resized = cv2.resize(mask_np, (image.shape[1], image.shape[0]))
                mask_uint8 = (mask_resized * 255).astype(np.uint8)
                contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    if len(cnt) > 2:
                        cv2.drawContours(out, [cnt], -1, color, 2)
                        overlay = out.copy()
                        cv2.fillPoly(overlay, [cnt], color)
                        cv2.addWeighted(overlay, 0.2, out, 0.8, 0, out)
            except Exception:
                continue
        return out

    def _create_detection_viz(self, image: np.ndarray, result) -> np.ndarray:
        """
        Use Ultralytics result.plot() if available; otherwise draw boxes manually.
        """
        try:
            if hasattr(result, 'plot'):
                plotted = result.plot()
                if plotted is not None:
                    return cv2.cvtColor(plotted, cv2.COLOR_RGB2BGR)
        except Exception:
            pass

        # Manual fallback
        out = image.copy()
        if getattr(result, 'boxes', None) is not None:
            for box in result.boxes:
                try:
                    xy = box.xyxy[0].tolist()
                    cls_id = int(box.cls[0].item()) if getattr(box, 'cls', None) else 0
                    conf = float(box.conf[0].item()) if getattr(box, 'conf', None) else 0.0
                    label = result.names[cls_id] if cls_id < len(result.names) else f"Class_{cls_id}"
                    x1, y1, x2, y2 = int(xy[0]), int(xy[1]), int(xy[2]), int(xy[3])
                    color = (0, 255, 0)
                    cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(out, f"{label} {conf:.2f}", (x1, y1 - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                except Exception:
                    continue
        return out

    @staticmethod
    def _get_structure_color(structure_type: str) -> Tuple[int, int, int]:
        colors = {
            'wall': (0, 255, 0),  # green
            'concrete': (0, 0, 255)  # red
        }
        return colors.get(structure_type, (255, 255, 0))

    def _add_comprehensive_annotations(self, image: np.ndarray, detection_info: List[Dict],
                                       structure_info: Dict) -> np.ndarray:
        """
        Add header texts and detection labels directly onto the image.
        """
        annotated = image.copy()
        h, w = annotated.shape[:2]

        # Draw structure and method (top-left)
        structure_text = f"STRUCTURE: {structure_info['structure_type'].upper()} (Conf: {structure_info['confidence']:.3f})"
        method_text = f"METHOD: {structure_info.get('method', 'unknown').upper()}"
        cv2.putText(annotated, structure_text, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, method_text, (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Draw damage count top-right
        count_text = f"DAMAGE COUNT: {len(detection_info)}"
        (txt_w, txt_h), _ = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        count_x = max(16, w - txt_w - 20)
        cv2.putText(annotated, count_text, (count_x, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Draw each detection label
        for det in detection_info:
            try:
                if det.get('detection_type') == 'segmentation':
                    bbox = det.get('bounding_box', [0, 0, 0, 0])
                else:
                    bbox = det.get('bbox', [0, 0, 0, 0])

                x1, y1 = int(max(0, bbox[0])), int(max(0, bbox[1]))
                x2, y2 = int(min(w - 1, bbox[2])), int(min(h - 1, bbox[3]))

                label = f"{det.get('class', 'Unknown')} ({det.get('confidence', 0.0):.2f})"
                color = self._get_structure_color(det.get('structure_type', structure_info['structure_type']))

                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                lw, lh = label_size
                pad = 6
                label_x = x1
                label_y = y1 - 8
                if label_y - lh - pad < 0:
                    label_y = y1 + lh + 8
                if label_x + lw + pad > w:
                    label_x = w - lw - pad - 2

                cv2.rectangle(annotated, (label_x - 2, label_y - lh - 2), (label_x + lw + 4, label_y + 4), color, -1)
                cv2.putText(annotated, label, (label_x + 2, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255),
                            1)
            except Exception:
                continue

        return annotated

    # --------------------------
    # FILE OUTPUT FUNCTIONS
    # --------------------------
    def save_detection_report(self, results: Dict, image_path: str, output_dir: str = "detection_results"):
        """
        Save detailed detection report to TXT file and annotated image to folder.
        """
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        detections = results.get('detections', [])
        structure_info = results.get('structure_info', {})
        image_name = Path(image_path).stem

        # Save TXT report
        txt_path = os.path.join(output_dir, f"{image_name}_report.txt")
        with open(txt_path, 'w') as f:
            f.write("STRUCTURAL DAMAGE DETECTION REPORT\n")
            f.write("=" * 50 + "\n\n")

            f.write(f"Image: {image_name}\n")
            f.write(f"Structure Type: {structure_info.get('structure_type', 'unknown').upper()}\n")
            f.write(f"Structure Confidence: {structure_info.get('confidence', 0.0):.3f}\n")
            f.write(f"Detection Method: {structure_info.get('method', 'unknown')}\n\n")

            f.write(f"TOTAL CRACKS DETECTED: {len(detections)}\n")
            f.write("-" * 30 + "\n\n")

            if detections:
                total_crack_area = 0
                for i, det in enumerate(detections, 1):
                    f.write(f"CRACK {i}:\n")
                    f.write(f"  Type: {det.get('class', 'Unknown')}\n")
                    f.write(f"  Confidence: {det.get('confidence', 0.0):.3f}\n")

                    # Get area based on detection type
                    if det.get('detection_type') == 'segmentation':
                        area = det.get('pixel_area', 0)
                        area_percent = det.get('area_percentage', 0.0)
                    else:
                        area = det.get('bbox_area', 0)
                        area_percent = det.get('area_percentage', 0.0)

                    f.write(f"  Area: {area} pixels ({area_percent:.2f}% of image)\n")

                    # Coordinates
                    coords = det.get('center_coordinates', (0, 0))
                    f.write(f"  Center Coordinates: ({coords[0]}, {coords[1]})\n")

                    bbox = det.get('bounding_box', det.get('bbox', [0, 0, 0, 0]))
                    f.write(f"  Bounding Box: [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]\n")
                    f.write("\n")

                    total_crack_area += area

                f.write(f"TOTAL CRACK AREA: {total_crack_area} pixels\n")

                # Severity assessment
                if len(detections) > 5:
                    severity = "HIGH - Multiple cracks detected, immediate attention required"
                elif len(detections) > 2:
                    severity = "MEDIUM - Several cracks detected, schedule inspection"
                elif len(detections) > 0:
                    severity = "LOW - Minor cracks detected, monitor regularly"
                else:
                    severity = "NONE - No cracks detected"

                f.write(f"SEVERITY LEVEL: {severity}\n")
            else:
                f.write("No cracks detected in the structure.\n")
                f.write("SEVERITY LEVEL: NONE - Structure appears intact\n")

        print(f"Report saved: {txt_path}")

        # Save annotated image
        img_output_path = os.path.join(output_dir, f"{image_name}_annotated.jpg")
        cv2.imwrite(img_output_path, results['result_image'])
        print(f"Annotated image saved: {img_output_path}")

        return txt_path, img_output_path

    # --------------------------
    # Ground truth and comparison
    # --------------------------
    def _compare_with_ground_truth(self, detections: List[Dict], gt_annotations: List[Dict]):
        """
        Simple comparison printing.
        """
        print("\nCOMPARISON WITH GROUND TRUTH:")
        print("=" * 60)
        print(f"Detections: {len(detections)} | Ground Truth: {len(gt_annotations)}")

        detected_classes = [d.get('class') for d in detections]
        gt_classes = [g.get('class_name') for g in gt_annotations]

        print(f"Detected classes: {detected_classes}")
        print(f"Ground truth classes: {gt_classes}")

        tp = len(set(detected_classes) & set(gt_classes))
        precision = tp / len(detected_classes) if detections else 0.0
        recall = tp / len(gt_annotations) if gt_annotations else 0.0

        print(f"True Positives: {tp}")
        print(f"Precision: {precision:.3f}")
        print(f"Recall: {recall:.3f}")

    # --------------------------
    # Visualization methods
    # --------------------------
    def visualize_ground_truth(self, image_path: str, label_path: Optional[str] = None):
        """
        Show original image and ground-truth annotations side-by-side.
        """
        image = self.preprocess_image(image_path)
        h, w = image.shape[:2]
        if label_path is None:
            label_path = image_path.replace('images', 'labels').replace(Path(image_path).suffix, '.txt')
        annotations = self.parse_yolo_annotations(label_path, w, h)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

        ax1.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax1.set_title('Original Image')
        ax1.axis('off')

        annotated = image.copy()
        colors = {'Crack': (255, 0, 0), 'Exposed rebar': (0, 255, 0), 'Spalling': (0, 0, 255)}
        for ann in annotations:
            color = colors.get(ann['class_name'], (255, 255, 0))
            pts = np.array(ann['points'], np.int32)
            if ann['type'] == 'polygon' and len(pts) >= 3:
                cv2.polylines(annotated, [pts], True, color, 2)
                overlay = annotated.copy()
                cv2.fillPoly(overlay, [pts], color)
                cv2.addWeighted(overlay, 0.2, annotated, 0.8, 0, annotated)
            else:
                x1, y1 = int(pts[0][0]), int(pts[0][1])
                x2, y2 = int(pts[1][0]), int(pts[1][1])
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(annotated, ann['class_name'], (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color,
                            2)

        ax2.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        ax2.set_title('Ground Truth Annotations')
        ax2.axis('off')

        plt.tight_layout()
        plt.show()

        print("\nGROUND TRUTH ANNOTATIONS:")
        print("=" * 40)
        for ann in annotations:
            print(f"Class: {ann['class_name']}, Type: {ann['type']}, Points: {len(ann['points'])}")

        return annotations

    # def visualize_complete_analysis(self, image_path: str, confidence: float = 0.3):
    #     """
    #     Run complete analysis and save results to files.
    #     """
    #     results = self.detect_cracks_with_structure(image_path, confidence, compare_with_gt=True)
    #
    #     # Save report and annotated image
    #     txt_path, img_path = self.save_detection_report(results, image_path)
    #
    #     # Display results
    #     original = self.preprocess_image(image_path)
    #     result_rgb = cv2.cvtColor(results['result_image'], cv2.COLOR_BGR2RGB)
    #
    #     fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    #     axes[0, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    #     axes[0, 0].set_title('Original Image')
    #     axes[0, 0].axis('off')
    #
    #     axes[0, 1].imshow(result_rgb)
    #     axes[0, 1].set_title('Crack Detection Result')
    #     axes[0, 1].axis('off')
    #
    #     # Structure analysis chart
    #     self._plot_structure_analysis(axes[1, 0], results['structure_info'])
    #
    #     # Detection stats chart
    #     self._plot_detection_stats(axes[1, 1], results['detections'])
    #
    #     plt.tight_layout()
    #     plt.show()
    #
    #     # Print summary to console
    #     self._print_detailed_report(results)
    #     return results
    def visualize_complete_analysis(self, image_path: str, confidence: float = 0.3,
                                    iou_threshold: float = 0.5):  # ADD iou_threshold
        """
        Run complete analysis and save results to files.
        """
        # Pass iou_threshold to detect_cracks_with_structure
        results = self.detect_cracks_with_structure(image_path, confidence, iou_threshold=iou_threshold,
                                                    compare_with_gt=True)  # UPDATED

        # Save report and annotated image
        txt_path, img_path = self.save_detection_report(results, image_path)

        # Display results
        original = self.preprocess_image(image_path)
        result_rgb = cv2.cvtColor(results['result_image'], cv2.COLOR_BGR2RGB)

        fig, axes = plt.subplots(2, 2, figsize=(18, 14))
        axes[0, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(result_rgb)
        axes[0, 1].set_title('Crack Detection Result')
        axes[0, 1].axis('off')

        # Structure analysis chart
        self._plot_structure_analysis(axes[1, 0], results['structure_info'])

        # Detection stats chart
        self._plot_detection_stats(axes[1, 1], results['detections'])

        plt.tight_layout()
        plt.show()

        # Print summary to console
        self._print_detailed_report(results)
        return results

    @staticmethod
    def _plot_structure_analysis(ax, structure_info: Dict):
        scores = structure_info.get('all_scores', {})
        structures = list(scores.keys())
        confidences = [scores[s] for s in structures]
        colors = ['green' if s == structure_info['structure_type'] else 'gray' for s in structures]
        bars = ax.bar(structures, confidences, color=colors, alpha=0.8)
        ax.set_ylim(0, 1)
        ax.set_title('Structure Type Confidence')
        ax.set_ylabel('Confidence')
        for bar, conf in zip(bars, confidences):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{conf:.3f}", ha='center', va='bottom')

    @staticmethod
    def _plot_detection_stats(ax, detections: List[Dict]):
        if not detections:
            ax.text(0.5, 0.5, 'No Cracks Detected', ha='center', va='center', fontsize=14)
            ax.axis('off')
            ax.set_title('Crack Detection Summary')
            return

        counts = {}
        for d in detections:
            cls = d.get('class', 'Unknown')
            counts[cls] = counts.get(cls, 0) + 1

        classes = list(counts.keys())
        values = [counts[c] for c in classes]
        bars = ax.bar(classes, values, alpha=0.8)
        ax.set_title('Crack Type Distribution')
        ax.set_ylabel('Count')
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05, str(v), ha='center', va='bottom')


    @staticmethod
    def _print_detailed_report(results: Dict):
        detections = results.get('detections', [])
        structure_info = results.get('structure_info', {})

        print("\nCRACK DETECTION SUMMARY")
        print("=" * 50)
        print(f"Structure Type: {structure_info.get('structure_type', 'unknown').upper()}")
        print(f"Total Cracks Found: {len(detections)}")

        if detections:
            print("\nDETECTED CRACKS:")
            for i, det in enumerate(detections, 1):
                print(f"  {i}. {det.get('class', 'Crack')} - Confidence: {det.get('confidence', 0.0):.3f}")
                coords = det.get('center_coordinates', (0, 0))
                print(f"     Location: ({coords[0]}, {coords[1]})")
        else:
            print("No cracks detected - structure appears intact")

        # Severity assessment
        if len(detections) > 3:
            print("\n🚨 SEVERITY: HIGH - Multiple cracks detected, immediate inspection recommended!")
        elif len(detections) > 1:
            print("\n⚠️  SEVERITY: MEDIUM - Several cracks detected, schedule inspection")
        elif len(detections) > 0:
            print("\nℹ️  SEVERITY: LOW - Minor cracks detected, monitor regularly")
        else:
            print("\n✅ SEVERITY: NONE - No cracks detected")


def main():
    # Initialize detector
    crack_model = "training/crack_detector/weights/best.pt"  # Update with your model path
    structure_model = None  # No structure model, using improved structural analysis
    data_yaml = "data.yaml"  # Update with your data.yaml path

    detector = EnhancedCrackDetector(
        crack_model_path=crack_model,
        structure_model_path=structure_model,
        data_yaml_path=data_yaml
    )

    img_path = "test_image.jpg"  # Update with your test image path


   # results = detector.visualize_complete_analysis(img_path, confidence=0.3)

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE!")
    print("Check the 'detection_results' folder for:")
    print("  - Detailed TXT report with crack coordinates")
    print("  - Annotated image showing crack locations")
    print("=" * 60)


if __name__ == "__main__":
    main()