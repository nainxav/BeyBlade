"""
Beyblade Tracker - Detects and assigns IDs to beyblades in video
Features:
- Resolution scaling for better FPS
- Limited to exactly 3 beyblades (IDs: 0, 1, 2)
- Stationary object removal
- Immediate marker hiding during collision/detection loss
- Contrast enhancement
- X, Y coordinate display
- OSC output for external applications
"""

import cv2
import numpy as np
from collections import OrderedDict, deque
from scipy.spatial import distance as dist
import time

# OSC support
try:
    from pythonosc import udp_client
    from pythonosc.osc_message_builder import OscMessageBuilder
    OSC_AVAILABLE = True
except ImportError:
    OSC_AVAILABLE = False
    print("Warning: python-osc not installed. OSC output disabled.")
    print("Install with: pip install python-osc")


class OSCSender:
    """Sends beyblade tracking data via OSC."""
    
    def __init__(self, ip="127.0.0.1", port=8000, enabled=True):
        """
        Args:
            ip: Target IP address (default: localhost)
            port: Target port (default: 8000)
            enabled: Whether OSC is enabled
        """
        self.enabled = enabled and OSC_AVAILABLE
        self.ip = ip
        self.port = port
        self.client = None
        
        if self.enabled:
            try:
                self.client = udp_client.SimpleUDPClient(ip, port)
                print(f"OSC: Sending to {ip}:{port}")
            except Exception as e:
                print(f"OSC Error: {e}")
                self.enabled = False
    
    def send_all_beyblades(self, confirmed_objects, tracker, scale_inv, max_objects=3):
        """Send all beyblade positions in one message.
        
        OSC Address: /beyblades
        Arguments: x1, y1, active1, x2, y2, active2, x3, y3, active3
        """
        if not self.enabled or not self.client:
            return
        
        try:
            # Build message: x1,y1,active1, x2,y2,active2, x3,y3,active3
            data = []
            
            for i in range(max_objects):
                if i in confirmed_objects:
                    x = int(confirmed_objects[i][0] * scale_inv)
                    y = int(confirmed_objects[i][1] * scale_inv)
                    active = 1
                else:
                    x = 0
                    y = 0
                    active = 0
                
                data.extend([x, y, active])
            
            # Send: /beyblades x1 y1 active1 x2 y2 active2 x3 y3 active3
            self.client.send_message("/beyblades", data)
            
        except Exception as e:
            pass


class StrictCentroidTracker:
    """Tracker with stationary removal and collision handling."""
    
    def __init__(self, max_objects=3, max_disappeared=20, max_distance=40, 
                 min_hits=5, max_velocity=60, size_tolerance=0.4,
                 stationary_threshold=5, stationary_frames=45):
        """
        Args:
            max_objects: Maximum number of objects to track (exactly 3 beyblades)
            max_disappeared: Frames before completely removing ID
            max_distance: Max pixel distance for matching
            min_hits: Minimum consecutive detections to confirm ID
            max_velocity: Maximum expected movement per frame
            size_tolerance: Allowed size variation ratio
            stationary_threshold: Pixels - if movement < this, considered stationary
            stationary_frames: Frames - remove if stationary for this many frames
        """
        self.max_objects = max_objects
        self.available_ids = list(range(max_objects))  # [0, 1, 2]
        
        self.objects = OrderedDict()       # {id: centroid}
        self.sizes = OrderedDict()         # {id: (width, height)}
        self.velocities = OrderedDict()    # {id: (vx, vy)}
        self.disappeared = OrderedDict()   # {id: frames_missing}
        self.hit_counts = OrderedDict()    # {id: consecutive_hits}
        self.confirmed = OrderedDict()     # {id: True/False}
        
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
    
    def register(self, centroid, size):
        """Register a new object using available ID (0, 1, or 2)."""
        if len(self.available_ids) == 0:
            return
        
        object_id = min(self.available_ids)
        self.available_ids.remove(object_id)
        
        self.objects[object_id] = centroid
        self.sizes[object_id] = size
        self.velocities[object_id] = (0, 0)
        self.disappeared[object_id] = 0
        self.hit_counts[object_id] = 1
        self.confirmed[object_id] = False
        self.position_history[object_id] = deque(maxlen=30)
        self.position_history[object_id].append(centroid)
        self.stationary_count[object_id] = 0
    
    def deregister(self, object_id, reason=""):
        """Remove an object and return its ID to the pool."""
        if object_id in self.objects:
            del self.objects[object_id]
            del self.sizes[object_id]
            del self.velocities[object_id]
            del self.disappeared[object_id]
            del self.hit_counts[object_id]
            del self.confirmed[object_id]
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
        """Check if new size is consistent with previous size."""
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
        """Check if object is stationary and update counter."""
        if len(self.position_history[object_id]) > 0:
            old_centroid = self.position_history[object_id][-1]
            movement = np.sqrt(
                (new_centroid[0] - old_centroid[0])**2 + 
                (new_centroid[1] - old_centroid[1])**2
            )
            
            if movement < self.stationary_threshold:
                self.stationary_count[object_id] += 1
            else:
                self.stationary_count[object_id] = 0
        
        self.position_history[object_id].append(new_centroid)
        return self.stationary_count[object_id] >= self.stationary_frames
    
    def update(self, rects):
        """Update tracked objects with new detections."""
        # If no detections, mark all as disappeared
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                self.hit_counts[object_id] = 0
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id, "disappeared")
            return self._get_confirmed_objects()
        
        # Compute centroids and sizes
        input_centroids = np.zeros((len(rects), 2), dtype="int")
        input_sizes = []
        for (i, (x, y, w, h)) in enumerate(rects):
            cx = int(x + w / 2)
            cy = int(y + h / 2)
            input_centroids[i] = (cx, cy)
            input_sizes.append((w, h))
        
        # If no objects tracked, register up to max_objects
        if len(self.objects) == 0:
            for i, centroid in enumerate(input_centroids[:self.max_objects]):
                self.register(centroid, input_sizes[i])
        else:
            object_ids = list(self.objects.keys())
            
            # Use predicted positions for matching
            predicted_centroids = np.array([
                self.predict_position(oid) for oid in object_ids
            ])
            
            # Compute distances
            D = dist.cdist(predicted_centroids, input_centroids)
            
            # Sort by smallest distance
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]
            
            used_rows = set()
            used_cols = set()
            
            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                
                object_id = object_ids[row]
                distance = D[row, col]
                new_centroid = input_centroids[col]
                new_size = input_sizes[col]
                
                # Distance threshold check
                if distance > self.max_distance:
                    continue
                
                # Velocity check
                old_centroid = self.objects[object_id]
                actual_velocity = np.sqrt(
                    (new_centroid[0] - old_centroid[0])**2 + 
                    (new_centroid[1] - old_centroid[1])**2
                )
                if actual_velocity > self.max_velocity:
                    continue
                
                # Size consistency check
                if not self.check_size_consistency(object_id, new_size):
                    continue
                
                # Check if stationary too long
                if self.check_stationary(object_id, new_centroid):
                    self.deregister(object_id, "stationary too long")
                    used_rows.add(row)
                    continue
                
                # Update object
                new_vx = 0.7 * (new_centroid[0] - old_centroid[0]) + 0.3 * self.velocities[object_id][0]
                new_vy = 0.7 * (new_centroid[1] - old_centroid[1]) + 0.3 * self.velocities[object_id][1]
                
                self.objects[object_id] = new_centroid
                self.sizes[object_id] = new_size
                self.velocities[object_id] = (new_vx, new_vy)
                self.disappeared[object_id] = 0
                self.hit_counts[object_id] += 1
                
                if self.hit_counts[object_id] >= self.min_hits:
                    self.confirmed[object_id] = True
                
                used_rows.add(row)
                used_cols.add(col)
            
            # Handle unmatched existing objects
            unused_rows = set(range(D.shape[0])).difference(used_rows)
            for row in unused_rows:
                object_id = object_ids[row]
                if object_id in self.disappeared:
                    self.disappeared[object_id] += 1
                    self.hit_counts[object_id] = 0
                    if self.disappeared[object_id] > self.max_disappeared:
                        self.deregister(object_id, "disappeared")
            
            # Register new objects from unmatched detections
            unused_cols = set(range(D.shape[1])).difference(used_cols)
            for col in unused_cols:
                if len(self.available_ids) > 0:
                    self.register(input_centroids[col], input_sizes[col])
        
        return self._get_confirmed_objects()
    
    def _get_confirmed_objects(self):
        """Return only confirmed objects that are ACTIVELY being detected."""
        return OrderedDict([
            (oid, centroid) for oid, centroid in self.objects.items()
            if self.confirmed.get(oid, False) and self.disappeared.get(oid, 0) == 0
        ])
    
    def get_all_objects(self):
        """Return all objects including unconfirmed."""
        return self.objects.copy()
    
    def get_stationary_info(self, object_id):
        """Get stationary frame count for an object."""
        return self.stationary_count.get(object_id, 0)
    
    def get_disappeared_count(self, object_id):
        """Get how many frames the object has been missing."""
        return self.disappeared.get(object_id, 0)
    
    def is_in_collision(self, object_id):
        """Check if object is temporarily lost (likely in collision)."""
        return (self.confirmed.get(object_id, False) and 
                self.disappeared.get(object_id, 0) > 0)


class StrictBeybladeDetector:
    """Beyblade detector using background subtraction."""
    
    def __init__(self, min_area=800, max_area=15000, min_circularity=0.4):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=150,
            varThreshold=30,
            detectShadows=True
        )
        self.min_area = min_area
        self.max_area = max_area
        self.min_circularity = min_circularity
    
    def detect(self, frame):
        """Detect beyblades with filtering."""
        fg_mask = self.bg_subtractor.apply(frame)
        _, fg_mask = cv2.threshold(fg_mask, 250, 255, cv2.THRESH_BINARY)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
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
            if not (0.6 < aspect_ratio < 1.7):
                continue
            
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                solidity = area / hull_area
                if solidity < 0.5:
                    continue
            
            bounding_boxes.append((x, y, w, h))
        
        return bounding_boxes, fg_mask


def enhance_contrast(frame, clip_limit=2.5, tile_size=8):
    """Enhance frame contrast using CLAHE."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l_enhanced = clahe.apply(l)
    lab_enhanced = cv2.merge([l_enhanced, a, b])
    enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    return enhanced


def generate_colors(n):
    """Generate distinct colors for beyblades."""
    fixed_colors = [
        (0, 0, 255),      # Red (ID 0)
        (0, 255, 0),      # Green (ID 1)
        (255, 0, 0),      # Blue (ID 2)
    ]
    return fixed_colors[:n]


def main():
    # Configuration
    VIDEO_PATH = "video3.mp4"
    OUTPUT_PATH = "output_tracked3(3).mp4"
    
    # ============ OSC OUTPUT SETTINGS ============
    OSC_ENABLED = True           # Enable/disable OSC output
    OSC_IP = "127.0.0.1"         # Target IP (localhost)
    OSC_PORT = 8000              # Target port
    
    # ============ RESOLUTION SCALING FOR BETTER FPS ============
    SCALE_FACTOR = 0.5           # Process at 50% resolution
                                 # Options: 0.25, 0.5, 0.75, 1.0
    
    # ============ EXACTLY 3 BEYBLADES ============
    MAX_OBJECTS = 3
    
    # ============ DETECTION PARAMETERS (scaled) ============
    MIN_AREA = int(800 * (SCALE_FACTOR ** 2))
    MAX_AREA = int(15000 * (SCALE_FACTOR ** 2))
    MIN_CIRCULARITY = 0.4
    
    # ============ TRACKING PARAMETERS (scaled) ============
    MAX_DISAPPEARED = 20         # Frames before removing ID completely
    MAX_DISTANCE = int(40 * SCALE_FACTOR)
    MIN_HITS = 4
    MAX_VELOCITY = int(60 * SCALE_FACTOR)
    SIZE_TOLERANCE = 0.4
    
    # ============ STATIONARY REMOVAL ============
    STATIONARY_THRESHOLD = int(5 * SCALE_FACTOR)
    STATIONARY_FRAMES = 50
    
    # ============ CONTRAST ============
    ENABLE_CONTRAST = True
    CLAHE_CLIP_LIMIT = 2.5
    
    # Open video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: Could not open video file '{VIDEO_PATH}'")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Scaled dimensions
    proc_width = int(orig_width * SCALE_FACTOR)
    proc_height = int(orig_height * SCALE_FACTOR)
    
    print(f"Video: {orig_width}x{orig_height} @ {fps}fps, {total_frames} frames")
    print(f"\n{'='*55}")
    print(f"  BEYBLADE TRACKER - {MAX_OBJECTS} BEYBLADES")
    print(f"{'='*55}")
    print(f"  Processing resolution: {proc_width}x{proc_height} ({SCALE_FACTOR*100:.0f}%)")
    print(f"  Stationary removal: {STATIONARY_FRAMES} frames ({STATIONARY_FRAMES/fps:.1f}s)")
    print(f"  Max distance: {MAX_DISTANCE}px | Max velocity: {MAX_VELOCITY}px/frame")
    if OSC_ENABLED:
        print(f"  OSC Output: {OSC_IP}:{OSC_PORT}")
    print(f"{'='*55}\n")
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (orig_width, orig_height))
    
    # Initialize detector and tracker
    detector = StrictBeybladeDetector(
        min_area=MIN_AREA, 
        max_area=MAX_AREA,
        min_circularity=MIN_CIRCULARITY
    )
    tracker = StrictCentroidTracker(
        max_objects=MAX_OBJECTS,
        max_disappeared=MAX_DISAPPEARED,
        max_distance=MAX_DISTANCE,
        min_hits=MIN_HITS,
        max_velocity=MAX_VELOCITY,
        size_tolerance=SIZE_TOLERANCE,
        stationary_threshold=STATIONARY_THRESHOLD,
        stationary_frames=STATIONARY_FRAMES
    )
    
    # Initialize OSC sender
    osc_sender = OSCSender(ip=OSC_IP, port=OSC_PORT, enabled=OSC_ENABLED)
    
    colors = generate_colors(MAX_OBJECTS)
    beyblade_names = ["RED", "GREEN", "BLUE"]
    
    frame_count = 0
    fps_counter = 0
    fps_start_time = time.time()
    current_fps = 0
    
    print("Processing... (LOOPING ENABLED - will restart at end)")
    print("Controls: 'q' quit | 's' screenshot | 'd' debug | 'c' contrast | 'o' OSC toggle")
    show_debug = False
    contrast_enabled = ENABLE_CONTRAST
    
    loop_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            # Loop video: seek back to beginning
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            loop_count += 1
            print(f"\n[Loop {loop_count}] Video restarted. Press 'q' or Ctrl+C to stop.")
            
            # Reset background subtractor for clean loop
            detector.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=150, varThreshold=30, detectShadows=True
            )
            continue
        
        frame_count += 1
        fps_counter += 1
        
        # Calculate FPS every second
        elapsed = time.time() - fps_start_time
        if elapsed >= 1.0:
            current_fps = fps_counter / elapsed
            fps_counter = 0
            fps_start_time = time.time()
        
        # Resize for processing
        small_frame = cv2.resize(frame, (proc_width, proc_height))
        
        # Apply contrast enhancement
        if contrast_enabled:
            small_frame = enhance_contrast(small_frame, CLAHE_CLIP_LIMIT)
        
        # Detect beyblades
        bounding_boxes, mask = detector.detect(small_frame)
        
        # Update tracker
        confirmed_objects = tracker.update(bounding_boxes)
        all_objects = tracker.get_all_objects()
        
        # Scale coordinates back to original resolution
        scale_inv = 1.0 / SCALE_FACTOR
        
        # Send OSC data
        osc_sender.send_all_beyblades(confirmed_objects, tracker, scale_inv, MAX_OBJECTS)
        
        # Draw on original frame
        output_frame = frame.copy()
        if contrast_enabled:
            output_frame = enhance_contrast(output_frame, CLAHE_CLIP_LIMIT)
        
        # Draw bounding boxes with X,Y coordinates (scaled back)
        for (x, y, w, h) in bounding_boxes:
            x_orig = int(x * scale_inv)
            y_orig = int(y * scale_inv)
            w_orig = int(w * scale_inv)
            h_orig = int(h * scale_inv)
            
            # Calculate center point
            cx_det = x_orig + w_orig // 2
            cy_det = y_orig + h_orig // 2
            
            # Draw bounding box
            cv2.rectangle(output_frame, (x_orig, y_orig), 
                         (x_orig + w_orig, y_orig + h_orig), (0, 255, 0), 2)
            
            # Draw center point
            cv2.circle(output_frame, (cx_det, cy_det), 4, (0, 255, 0), -1)
            
            # Draw X,Y coordinates at bottom of bounding box
            coord_text = f"({cx_det},{cy_det})"
            cv2.putText(output_frame, coord_text,
                       (x_orig, y_orig + h_orig + 18),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        
        # Draw CONFIRMED tracked objects (only when actively detected)
        for (object_id, centroid) in confirmed_objects.items():
            color = colors[object_id % len(colors)]
            cx = int(centroid[0] * scale_inv)
            cy = int(centroid[1] * scale_inv)
            
            stationary = tracker.get_stationary_info(object_id)
            
            # Draw centroid
            cv2.circle(output_frame, (cx, cy), 14, (255, 255, 255), 3)
            cv2.circle(output_frame, (cx, cy), 12, color, -1)
            
            # Labels
            label_id = f"#{object_id} {beyblade_names[object_id]}"
            label_pos = f"X:{cx} Y:{cy}"
            
            if stationary > STATIONARY_FRAMES // 2:
                label_pos += f" [STILL:{stationary}]"
            
            id_size, _ = cv2.getTextSize(label_id, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            pos_size, _ = cv2.getTextSize(label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            box_width = max(id_size[0], pos_size[0]) + 20
            
            cv2.rectangle(output_frame, (cx - 10, cy - 75),
                         (cx - 10 + box_width, cy - 20), color, -1)
            cv2.rectangle(output_frame, (cx - 10, cy - 75),
                         (cx - 10 + box_width, cy - 20), (255, 255, 255), 2)
            
            cv2.putText(output_frame, label_id, (cx - 5, cy - 52),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(output_frame, label_pos, (cx - 5, cy - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        
        # Draw UNCONFIRMED objects (tentative)
        for (object_id, centroid) in all_objects.items():
            if object_id not in confirmed_objects and not tracker.is_in_collision(object_id):
                hits = tracker.hit_counts.get(object_id, 0)
                cx = int(centroid[0] * scale_inv)
                cy = int(centroid[1] * scale_inv)
                cv2.circle(output_frame, (cx, cy), 8, (128, 128, 128), 2)
                cv2.putText(output_frame, f"?{hits}/{tracker.min_hits}",
                           (cx + 10, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1)
        
        # Status panel
        panel_height = 120
        cv2.rectangle(output_frame, (5, 5), (420, panel_height), (0, 0, 0), -1)
        cv2.rectangle(output_frame, (5, 5), (420, panel_height), (255, 255, 255), 1)
        
        cv2.putText(output_frame, f"Frame: {frame_count}/{total_frames} | FPS: {current_fps:.1f}",
                   (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        
        # Resolution and OSC status
        osc_status = f"OSC: {'ON' if osc_sender.enabled else 'OFF'}"
        cv2.putText(output_frame, f"Res: {proc_width}x{proc_height} | {osc_status}",
                   (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        
        # Beyblade status
        y_offset = 65
        for i in range(MAX_OBJECTS):
            color = colors[i]
            name = beyblade_names[i]
            
            if i in confirmed_objects:
                # Actively detected
                cx = int(confirmed_objects[i][0] * scale_inv)
                cy = int(confirmed_objects[i][1] * scale_inv)
                stationary = tracker.get_stationary_info(i)
                if stationary > STATIONARY_FRAMES // 2:
                    status = f"SLOWING ({stationary}/{STATIONARY_FRAMES})"
                    status_color = (0, 165, 255)  # Orange
                else:
                    status = "ACTIVE"
                    status_color = (0, 255, 0)
                pos_text = f"({cx},{cy})"
            elif tracker.is_in_collision(i):
                # Confirmed but temporarily lost (collision)
                status = "COLLISION"
                status_color = (0, 0, 255)  # Red
                pos_text = f"(lost {tracker.get_disappeared_count(i)}f)"
            elif i in all_objects:
                # Being detected but not confirmed yet
                status = "DETECTING"
                status_color = (0, 255, 255)
                pos_text = ""
            else:
                # Completely removed/not tracking
                status = "GONE"
                status_color = (128, 128, 128)
                pos_text = ""
            
            cv2.circle(output_frame, (20, y_offset), 8, color, -1)
            cv2.putText(output_frame, f"#{i} {name}: {status} {pos_text}",
                       (35, y_offset + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1)
            y_offset += 18
        
        # Write to output
        out.write(output_frame)
        
        # Display
        display_frame = output_frame
        if orig_width > 1280:
            scale = 1280 / orig_width
            display_frame = cv2.resize(output_frame, None, fx=scale, fy=scale)
        
        if show_debug:
            mask_large = cv2.resize(mask, (proc_width, proc_height))
            mask_colored = cv2.cvtColor(mask_large, cv2.COLOR_GRAY2BGR)
            if orig_width > 1280:
                mask_colored = cv2.resize(mask_colored, None, fx=scale, fy=scale)
            else:
                mask_colored = cv2.resize(mask_colored, (orig_width, orig_height))
            display_frame = np.hstack([display_frame, mask_colored])
        
        #cv2.imshow("Beyblade Tracker", display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Quit by user")
            break
        elif key == ord('s'):
            cv2.imwrite(f"screenshot_{frame_count}.png", output_frame)
            print(f"Saved screenshot_{frame_count}.png")
        elif key == ord('d'):
            show_debug = not show_debug
            print(f"Debug view: {'ON' if show_debug else 'OFF'}")
        elif key == ord('c'):
            contrast_enabled = not contrast_enabled
            print(f"Contrast: {'ON' if contrast_enabled else 'OFF'}")
        elif key == ord('o'):
            osc_sender.enabled = not osc_sender.enabled
            print(f"OSC Output: {'ON' if osc_sender.enabled else 'OFF'}")
    
    # Cleanup
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    print(f"\nDone! Processed {frame_count} frames")
    print(f"Output saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()