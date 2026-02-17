"""
Beyblade Tracker V2 - With Color-Based Re-identification
Prevents ID swapping during collisions using color histograms.
"""

import cv2
import numpy as np
from collections import OrderedDict, deque
from scipy.spatial import distance as dist
import time


class ColorAwareTracker:
    """Tracker that uses color histograms to prevent ID swapping during collisions."""
    
    def __init__(self, max_objects=3, max_disappeared=5, max_distance=40, 
                 min_hits=5, max_velocity=60, size_tolerance=0.4,
                 stationary_threshold=5, stationary_frames=3,
                 color_weight=0.3, distance_weight=0.7):
        """
        Args:
            color_weight: Weight for color similarity in matching (0-1)
            distance_weight: Weight for distance in matching (0-1)
        """
        self.max_objects = max_objects
        self.available_ids = list(range(max_objects))
        
        self.objects = OrderedDict()           # {id: centroid}
        self.sizes = OrderedDict()             # {id: (width, height)}
        self.bboxes = OrderedDict()            # {id: (x, y, w, h)}
        self.velocities = OrderedDict()        # {id: (vx, vy)}
        self.disappeared = OrderedDict()       # {id: frames_missing}
        self.hit_counts = OrderedDict()        # {id: consecutive_hits}
        self.confirmed = OrderedDict()         # {id: True/False}
        
        # Color histograms for each object
        self.color_histograms = OrderedDict()  # {id: histogram}
        
        # Stationary detection
        self.position_history = OrderedDict()
        self.stationary_count = OrderedDict()
        
        # Parameters
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.min_hits = min_hits
        self.max_velocity = max_velocity
        self.size_tolerance = size_tolerance
        self.stationary_threshold = stationary_threshold
        self.stationary_frames = stationary_frames
        self.color_weight = color_weight
        self.distance_weight = distance_weight
    
    def compute_color_histogram(self, frame, bbox):
        """Compute color histogram for a bounding box region."""
        x, y, w, h = bbox
        
        # Ensure bbox is within frame bounds
        x = max(0, x)
        y = max(0, y)
        x2 = min(frame.shape[1], x + w)
        y2 = min(frame.shape[0], y + h)
        
        if x2 <= x or y2 <= y:
            return None
        
        roi = frame[y:y2, x:x2]
        
        if roi.size == 0:
            return None
        
        # Convert to HSV for better color representation
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Create mask for center region (ignore edges)
        mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        center_margin = 0.2
        ch, cw = roi.shape[:2]
        y1_m = int(ch * center_margin)
        y2_m = int(ch * (1 - center_margin))
        x1_m = int(cw * center_margin)
        x2_m = int(cw * (1 - center_margin))
        if y2_m > y1_m and x2_m > x1_m:
            mask[y1_m:y2_m, x1_m:x2_m] = 255
        else:
            mask[:, :] = 255
        
        # Compute histogram (H and S channels)
        hist = cv2.calcHist([hsv], [0, 1], mask, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        
        return hist.flatten()
    
    def compare_histograms(self, hist1, hist2):
        """Compare two histograms. Returns similarity score (0-1, higher = more similar)."""
        if hist1 is None or hist2 is None:
            return 0.5  # Neutral score if histogram unavailable
        
        # Use correlation method (returns -1 to 1, we normalize to 0-1)
        correlation = cv2.compareHist(
            hist1.reshape(-1, 1).astype(np.float32), 
            hist2.reshape(-1, 1).astype(np.float32), 
            cv2.HISTCMP_CORREL
        )
        return (correlation + 1) / 2  # Normalize to 0-1
    
    def register(self, centroid, size, bbox, histogram):
        """Register a new object."""
        if len(self.available_ids) == 0:
            return None
        
        object_id = min(self.available_ids)
        self.available_ids.remove(object_id)
        
        self.objects[object_id] = centroid
        self.sizes[object_id] = size
        self.bboxes[object_id] = bbox
        self.velocities[object_id] = (0, 0)
        self.disappeared[object_id] = 0
        self.hit_counts[object_id] = 1
        self.confirmed[object_id] = False
        self.color_histograms[object_id] = histogram
        self.position_history[object_id] = deque(maxlen=30)
        self.position_history[object_id].append(centroid)
        self.stationary_count[object_id] = 0
        
        return object_id
    
    def deregister(self, object_id, reason=""):
        """Remove an object."""
        if object_id not in self.objects:
            return
            
        del self.objects[object_id]
        del self.sizes[object_id]
        del self.bboxes[object_id]
        del self.velocities[object_id]
        del self.disappeared[object_id]
        del self.hit_counts[object_id]
        del self.confirmed[object_id]
        del self.color_histograms[object_id]
        del self.position_history[object_id]
        del self.stationary_count[object_id]
        self.available_ids.append(object_id)
        
        if reason:
            print(f"  [ID #{object_id}] Removed: {reason}")
    
    def predict_position(self, object_id):
        """Predict next position based on velocity."""
        cx, cy = self.objects[object_id]
        vx, vy = self.velocities[object_id]
        return (int(cx + vx), int(cy + vy))
    
    def check_size_consistency(self, object_id, new_size):
        """Check if new size is consistent."""
        old_w, old_h = self.sizes[object_id]
        new_w, new_h = new_size
        
        if old_w == 0 or old_h == 0:
            return True
        
        w_ratio = new_w / old_w
        h_ratio = new_h / old_h
        
        min_ratio = 1 - self.size_tolerance
        max_ratio = 1 + self.size_tolerance
        
        return (min_ratio <= w_ratio <= max_ratio and 
                min_ratio <= h_ratio <= max_ratio)
    
    def check_stationary(self, object_id, new_centroid):
        """Check if object is stationary."""
        if len(self.position_history[object_id]) > 0:
            old = self.position_history[object_id][-1]
            movement = np.sqrt((new_centroid[0] - old[0])**2 + (new_centroid[1] - old[1])**2)
            
            if movement < self.stationary_threshold:
                self.stationary_count[object_id] += 1
            else:
                self.stationary_count[object_id] = 0
        
        self.position_history[object_id].append(new_centroid)
        return self.stationary_count[object_id] >= self.stationary_frames
    
    def update_histogram(self, object_id, new_histogram, alpha=0.3):
        """Update histogram with exponential moving average."""
        if new_histogram is None:
            return
        
        if self.color_histograms[object_id] is None:
            self.color_histograms[object_id] = new_histogram
        else:
            # Blend old and new histogram
            self.color_histograms[object_id] = (
                (1 - alpha) * self.color_histograms[object_id] + 
                alpha * new_histogram
            )
    
    def update(self, frame, rects):
        """Update tracked objects using both position and color matching."""
        
        # If no detections
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                self.hit_counts[object_id] = 0
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id, "disappeared")
            return self._get_confirmed_objects()
        
        # Compute centroids, sizes, and histograms for detections
        input_centroids = []
        input_sizes = []
        input_bboxes = []
        input_histograms = []
        
        for (x, y, w, h) in rects:
            cx = int(x + w / 2)
            cy = int(y + h / 2)
            input_centroids.append((cx, cy))
            input_sizes.append((w, h))
            input_bboxes.append((x, y, w, h))
            hist = self.compute_color_histogram(frame, (x, y, w, h))
            input_histograms.append(hist)
        
        input_centroids = np.array(input_centroids)
        
        # If no objects tracked, register all
        if len(self.objects) == 0:
            for i in range(min(len(rects), self.max_objects)):
                self.register(
                    input_centroids[i], 
                    input_sizes[i], 
                    input_bboxes[i],
                    input_histograms[i]
                )
            return self._get_confirmed_objects()
        
        # === MATCHING WITH COLOR + DISTANCE ===
        object_ids = list(self.objects.keys())
        num_objects = len(object_ids)
        num_detections = len(input_centroids)
        
        # Build cost matrix combining distance and color
        cost_matrix = np.zeros((num_objects, num_detections))
        
        for row, object_id in enumerate(object_ids):
            predicted = self.predict_position(object_id)
            obj_histogram = self.color_histograms[object_id]
            
            for col in range(num_detections):
                detection_pos = input_centroids[col]
                detection_hist = input_histograms[col]
                
                # Distance cost (normalized)
                dist_val = np.sqrt(
                    (predicted[0] - detection_pos[0])**2 + 
                    (predicted[1] - detection_pos[1])**2
                )
                # Normalize distance to 0-1 (assuming max_distance * 3 as upper bound)
                dist_cost = min(dist_val / (self.max_distance * 3), 1.0)
                
                # Color similarity (0 = different, 1 = same)
                color_sim = self.compare_histograms(obj_histogram, detection_hist)
                color_cost = 1 - color_sim  # Convert to cost
                
                # Combined cost
                cost_matrix[row, col] = (
                    self.distance_weight * dist_cost + 
                    self.color_weight * color_cost
                )
        
        # Hungarian-style matching: greedy assignment by lowest cost
        used_rows = set()
        used_cols = set()
        matches = []
        
        # Sort all (row, col) pairs by cost
        flat_indices = []
        for row in range(num_objects):
            for col in range(num_detections):
                flat_indices.append((cost_matrix[row, col], row, col))
        flat_indices.sort(key=lambda x: x[0])
        
        for cost, row, col in flat_indices:
            if row in used_rows or col in used_cols:
                continue
            
            object_id = object_ids[row]
            
            # Validate match
            predicted = self.predict_position(object_id)
            detection_pos = input_centroids[col]
            dist_val = np.sqrt(
                (predicted[0] - detection_pos[0])**2 + 
                (predicted[1] - detection_pos[1])**2
            )
            
            # Distance threshold check
            if dist_val > self.max_distance * 2:  # Allow slightly larger for color-confirmed
                continue
            
            # Velocity check
            old_centroid = self.objects[object_id]
            actual_velocity = np.sqrt(
                (detection_pos[0] - old_centroid[0])**2 + 
                (detection_pos[1] - old_centroid[1])**2
            )
            if actual_velocity > self.max_velocity:
                continue
            
            # Size check
            if not self.check_size_consistency(object_id, input_sizes[col]):
                continue
            
            matches.append((row, col, cost))
            used_rows.add(row)
            used_cols.add(col)
        
        # Apply matches
        for row, col, cost in matches:
            object_id = object_ids[row]
            new_centroid = tuple(input_centroids[col])
            new_size = input_sizes[col]
            new_bbox = input_bboxes[col]
            new_histogram = input_histograms[col]
            
            # Check stationary
            if self.check_stationary(object_id, new_centroid):
                self.deregister(object_id, "stationary too long")
                continue
            
            # Update velocity
            old_centroid = self.objects[object_id]
            new_vx = 0.7 * (new_centroid[0] - old_centroid[0]) + 0.3 * self.velocities[object_id][0]
            new_vy = 0.7 * (new_centroid[1] - old_centroid[1]) + 0.3 * self.velocities[object_id][1]
            
            self.objects[object_id] = new_centroid
            self.sizes[object_id] = new_size
            self.bboxes[object_id] = new_bbox
            self.velocities[object_id] = (new_vx, new_vy)
            self.disappeared[object_id] = 0
            self.hit_counts[object_id] += 1
            
            # Update color histogram (slowly adapt)
            self.update_histogram(object_id, new_histogram, alpha=0.2)
            
            if self.hit_counts[object_id] >= self.min_hits:
                self.confirmed[object_id] = True
        
        # Handle unmatched existing objects
        for row in range(num_objects):
            if row not in used_rows:
                object_id = object_ids[row]
                if object_id in self.disappeared:
                    self.disappeared[object_id] += 1
                    self.hit_counts[object_id] = 0
                    if self.disappeared[object_id] > self.max_disappeared:
                        self.deregister(object_id, "disappeared")
        
        # Register new objects
        for col in range(num_detections):
            if col not in used_cols and len(self.available_ids) > 0:
                self.register(
                    tuple(input_centroids[col]),
                    input_sizes[col],
                    input_bboxes[col],
                    input_histograms[col]
                )
        
        return self._get_confirmed_objects()
    
    def _get_confirmed_objects(self):
        """Return only confirmed objects."""
        return OrderedDict([
            (oid, centroid) for oid, centroid in self.objects.items()
            if self.confirmed.get(oid, False)
        ])
    
    def get_all_objects(self):
        """Return all objects."""
        return self.objects.copy()
    
    def get_stationary_info(self, object_id):
        """Get stationary count."""
        return self.stationary_count.get(object_id, 0)
    
    def get_color_confidence(self, object_id):
        """Get color histogram confidence (how strong the color signature is)."""
        hist = self.color_histograms.get(object_id)
        if hist is None:
            return 0
        return np.max(hist)  # Peak value indicates distinctiveness


class StrictBeybladeDetector:
    """Beyblade detector."""
    
    def __init__(self, min_area=800, max_area=15000, min_circularity=0.35):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=150, varThreshold=30, detectShadows=True
        )
        self.min_area = min_area
        self.max_area = max_area
        self.min_circularity = min_circularity
    
    def detect(self, frame):
        """Detect beyblades."""
        fg_mask = self.bg_subtractor.apply(frame)
        _, fg_mask = cv2.threshold(fg_mask, 250, 255, cv2.THRESH_BINARY)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        bounding_boxes = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if not (self.min_area < area < self.max_area):
                continue
            
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            if circularity < self.min_circularity:
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = float(w) / h if h > 0 else 0
            if not (0.5 < aspect_ratio < 2.0):
                continue
            
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0 and (area / hull_area) < 0.45:
                continue
            
            bounding_boxes.append((x, y, w, h))
        
        return bounding_boxes, fg_mask


def enhance_contrast(frame, clip_limit=2.5, tile_size=8):
    """Enhance contrast using CLAHE."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l_enhanced = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l_enhanced, a, b]), cv2.COLOR_LAB2BGR)


def main():
    VIDEO_PATH = "video3.mp4"
    OUTPUT_PATH = "output_tracked_v2_3.mp4"
    
    # ============ RESOLUTION ============
    SCALE_FACTOR = 0.5
    
    # ============ 3 BEYBLADES ONLY ============
    MAX_OBJECTS = 3
    
    # ============ DETECTION (scaled) ============
    MIN_AREA = int(800 * (SCALE_FACTOR ** 2))
    MAX_AREA = int(15000 * (SCALE_FACTOR ** 2))
    MIN_CIRCULARITY = 0.35
    
    # ============ TRACKING (scaled) ============
    MAX_DISAPPEARED = 25
    MAX_DISTANCE = int(35 * SCALE_FACTOR)
    MIN_HITS = 4
    MAX_VELOCITY = int(70 * SCALE_FACTOR)
    SIZE_TOLERANCE = 0.45
    
    # ============ COLOR MATCHING (KEY FOR COLLISION) ============
    COLOR_WEIGHT = 0.55      # Higher = rely more on color (0-1)
    DISTANCE_WEIGHT = 0.45   # Higher = rely more on position
    
    # ============ STATIONARY REMOVAL ============
    STATIONARY_THRESHOLD = int(5 * SCALE_FACTOR)
    STATIONARY_FRAMES = 45
    
    # ============ CONTRAST ============
    ENABLE_CONTRAST = True
    
    # Open video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: Could not open '{VIDEO_PATH}'")
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    proc_width = int(orig_width * SCALE_FACTOR)
    proc_height = int(orig_height * SCALE_FACTOR)
    
    print(f"Video: {orig_width}x{orig_height} @ {fps}fps")
    print(f"\n{'='*60}")
    print(f"  TRACKER V2 - COLOR-AWARE (Anti ID-Swap)")
    print(f"{'='*60}")
    print(f"  Processing: {proc_width}x{proc_height} ({SCALE_FACTOR*100:.0f}%)")
    print(f"  Color weight: {COLOR_WEIGHT:.0%} | Distance weight: {DISTANCE_WEIGHT:.0%}")
    print(f"  This helps prevent ID swapping during collisions!")
    print(f"{'='*60}\n")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (orig_width, orig_height))
    
    detector = StrictBeybladeDetector(MIN_AREA, MAX_AREA, MIN_CIRCULARITY)
    tracker = ColorAwareTracker(
        max_objects=MAX_OBJECTS,
        max_disappeared=MAX_DISAPPEARED,
        max_distance=MAX_DISTANCE,
        min_hits=MIN_HITS,
        max_velocity=MAX_VELOCITY,
        size_tolerance=SIZE_TOLERANCE,
        stationary_threshold=STATIONARY_THRESHOLD,
        stationary_frames=STATIONARY_FRAMES,
        color_weight=COLOR_WEIGHT,
        distance_weight=DISTANCE_WEIGHT
    )
    
    # Fixed colors matching beyblade appearance (adjust if needed)
    colors = [
        (0, 0, 255),      # Red (ID 0)
        (0, 255, 0),      # Green (ID 1)
        (255, 0, 0),      # Blue (ID 2)
    ]
    beyblade_names = ["RED", "GREEN", "BLUE"]
    
    frame_count = 0
    fps_counter = 0
    fps_start_time = time.time()
    current_fps = 0
    
    print("Controls: 'q' quit | 's' screenshot | 'd' debug | 'c' contrast")
    show_debug = False
    contrast_enabled = ENABLE_CONTRAST
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        fps_counter += 1
        
        elapsed = time.time() - fps_start_time
        if elapsed >= 1.0:
            current_fps = fps_counter / elapsed
            fps_counter = 0
            fps_start_time = time.time()
        
        # Resize for processing
        small_frame = cv2.resize(frame, (proc_width, proc_height))
        
        if contrast_enabled:
            small_frame = enhance_contrast(small_frame)
        
        # Detect
        bounding_boxes, mask = detector.detect(small_frame)
        
        # Update tracker with frame (needed for color histogram)
        confirmed_objects = tracker.update(small_frame, bounding_boxes)
        all_objects = tracker.get_all_objects()
        
        # Scale back
        scale_inv = 1.0 / SCALE_FACTOR
        
        # Draw on original frame
        output_frame = frame.copy()
        if contrast_enabled:
            output_frame = enhance_contrast(output_frame)
        
        # Draw bounding boxes
        for (x, y, w, h) in bounding_boxes:
            x_o, y_o = int(x * scale_inv), int(y * scale_inv)
            w_o, h_o = int(w * scale_inv), int(h * scale_inv)
            cv2.rectangle(output_frame, (x_o, y_o), (x_o + w_o, y_o + h_o), (0, 255, 0), 2)
        
        # Draw confirmed objects
        for (object_id, centroid) in confirmed_objects.items():
            color = colors[object_id % len(colors)]
            cx = int(centroid[0] * scale_inv)
            cy = int(centroid[1] * scale_inv)
            
            stationary = tracker.get_stationary_info(object_id)
            
            # Draw centroid
            cv2.circle(output_frame, (cx, cy), 16, (255, 255, 255), 3)
            cv2.circle(output_frame, (cx, cy), 14, color, -1)
            
            # Labels
            label_id = f"#{object_id} {beyblade_names[object_id]}"
            label_pos = f"X:{cx} Y:{cy}"
            
            if stationary > STATIONARY_FRAMES // 2:
                label_pos += f" [STILL:{stationary}]"
            
            id_size, _ = cv2.getTextSize(label_id, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            pos_size, _ = cv2.getTextSize(label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            box_width = max(id_size[0], pos_size[0]) + 24
            
            cv2.rectangle(output_frame, (cx - 12, cy - 85),
                         (cx - 12 + box_width, cy - 22), color, -1)
            cv2.rectangle(output_frame, (cx - 12, cy - 85),
                         (cx - 12 + box_width, cy - 22), (255, 255, 255), 2)
            
            cv2.putText(output_frame, label_id, (cx - 6, cy - 58),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(output_frame, label_pos, (cx - 6, cy - 32),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw unconfirmed
        for (object_id, centroid) in all_objects.items():
            if object_id not in confirmed_objects:
                hits = tracker.hit_counts.get(object_id, 0)
                cx = int(centroid[0] * scale_inv)
                cy = int(centroid[1] * scale_inv)
                cv2.circle(output_frame, (cx, cy), 8, (128, 128, 128), 2)
                cv2.putText(output_frame, f"?{hits}/{tracker.min_hits}",
                           (cx + 10, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1)
        
        # Status panel
        cv2.rectangle(output_frame, (5, 5), (450, 135), (0, 0, 0), -1)
        cv2.rectangle(output_frame, (5, 5), (450, 135), (255, 255, 255), 1)
        
        cv2.putText(output_frame, f"TRACKER V2 - COLOR AWARE", (15, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.putText(output_frame, f"Frame: {frame_count}/{total_frames} | FPS: {current_fps:.1f}",
                   (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(output_frame, f"Color: {COLOR_WEIGHT:.0%} + Distance: {DISTANCE_WEIGHT:.0%}",
                   (15, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        y_offset = 82
        for i in range(MAX_OBJECTS):
            color = colors[i]
            name = beyblade_names[i]
            
            if i in confirmed_objects:
                cx = int(confirmed_objects[i][0] * scale_inv)
                cy = int(confirmed_objects[i][1] * scale_inv)
                stationary = tracker.get_stationary_info(i)
                if stationary > STATIONARY_FRAMES // 2:
                    status = f"SLOWING"
                    status_color = (0, 165, 255)
                else:
                    status = "ACTIVE"
                    status_color = (0, 255, 0)
                pos_text = f"({cx},{cy})"
            elif i in all_objects:
                status = "DETECTING"
                status_color = (0, 255, 255)
                pos_text = ""
            else:
                status = "LOST"
                status_color = (0, 0, 255)
                pos_text = ""
            
            cv2.circle(output_frame, (22, y_offset), 8, color, -1)
            cv2.putText(output_frame, f"#{i} {name}: {status} {pos_text}",
                       (38, y_offset + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_color, 1)
            y_offset += 18
        
        out.write(output_frame)
        
        # Display
        display_frame = output_frame
        if orig_width > 1280:
            scale = 1280 / orig_width
            display_frame = cv2.resize(output_frame, None, fx=scale, fy=scale)
        
        if show_debug:
            mask_resized = cv2.resize(mask, (int(proc_width), int(proc_height)))
            mask_colored = cv2.cvtColor(mask_resized, cv2.COLOR_GRAY2BGR)
            mask_scaled = cv2.resize(mask_colored, (display_frame.shape[1], display_frame.shape[0]))
            display_frame = np.hstack([display_frame, mask_scaled])
        
        cv2.imshow("Beyblade Tracker V2 (Color-Aware)", display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite(f"screenshot_{frame_count}.png", output_frame)
            print(f"Saved screenshot_{frame_count}.png")
        elif key == ord('d'):
            show_debug = not show_debug
        elif key == ord('c'):
            contrast_enabled = not contrast_enabled
    
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    print(f"\nDone! Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
