import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray
import cv2
import numpy as np
from cv_bridge import CvBridge
import time


class ObjectDetection(Node):
    def __init__(self):
        super().__init__('object_detection')

        # Publishers
        self.coordinates_publisher = self.create_publisher(Float64MultiArray, 'object_coordinates', 10)
        self.image_publisher = self.create_publisher(Image, 'detection_image', 10)

        # CV Bridge
        self.bridge = CvBridge()

        # Camera initialization
        self.camera_source = "/dev/video0"  # Keep the camera source the same
        self.cam = cv2.VideoCapture(self.camera_source)
        if not self.cam.isOpened():
            self.get_logger().error(f"Failed to open camera at {self.camera_source}. Exiting.")
            return

        # Calibration
        self.pixel_to_mm = self.calibrate_camera()
        if self.pixel_to_mm is not None:
            self.get_logger().info(f"Calibration complete: {self.pixel_to_mm:.3f} mm/pixel")
            self.detect_objects()
        else:
            self.get_logger().error("Calibration failed. Exiting.")
            self.cam.release()





    def calibrate_camera(self):
        """
        Automatically calibrates the camera using a known object size over 2 seconds.
        Returns the pixel-to-mm conversion factor.
        """
        duration = 2.0
        known_width_mm = 15
        known_height_mm = 65.85
        all_widths = []
        all_heights = []

        self.get_logger().info("Calibrating camera. Ensure the calibration object is in view.")
        start_time = time.time()

        while time.time() - start_time < duration:
            ret, frame = self.cam.read()
            if not ret:
                self.get_logger().warn("Failed to read frame during calibration.")
                continue

            hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lower_red1 = np.array([0, 120, 70])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([170, 120, 70])
            upper_red2 = np.array([180, 255, 255])

            mask1 = cv2.inRange(hsv_frame, lower_red1, upper_red1)
            mask2 = cv2.inRange(hsv_frame, lower_red2, upper_red2)
            mask = cv2.bitwise_or(mask1, mask2)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            largest_contour = max(contours, key=cv2.contourArea, default=None)

            if largest_contour is not None:
                rect = cv2.minAreaRect(largest_contour)
                width, height = sorted(rect[1])  # Shorter side as width
                if width > 0 and height > 0:
                    all_widths.append(width)
                    all_heights.append(height)

        if all_widths and all_heights:
            avg_width = np.mean(all_widths)
            avg_height = np.mean(all_heights)
            pixel_to_mm_width = known_width_mm / avg_width
            pixel_to_mm_height = known_height_mm / avg_height
            return (pixel_to_mm_width + pixel_to_mm_height) / 2  # Average
        else:
            return None






    def detect_objects(self):
        """
        Detects objects of multiple colors and publishes their coordinates and image data.
        """
        pixel_to_cm = self.pixel_to_mm / 10  # Convert to cm
        y_offset = 11-2.23 # Offset for manipulator

        colors = {"Red": 0, "Green": 1, "Yellow": 2, "Blue": 3}
        hsv_ranges = {
            "Red": [(0, 120, 70), (10, 255, 255), (170, 120, 70), (180, 255, 255)],
            "Green": [(35, 50, 50), (90, 255, 255)],
            "Yellow": [(20, 50, 50), (40, 255, 255)],
            "Blue": [(90, 50, 50), (140, 255, 255)],
        }

        while rclpy.ok():
            ret, frame = self.cam.read()
            if not ret:
                self.get_logger().warn("Failed to read frame during object detection.")
                continue

            hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            frame_height, frame_width = frame.shape[:2]
            origin_x, origin_y = frame_width // 2, frame_height // 2
            for color, color_id in colors.items():
                ranges = hsv_ranges[color]
                if len(ranges) == 4:
                    lower1, upper1, lower2, upper2 = ranges
                    mask1 = cv2.inRange(hsv_frame, np.array(lower1), np.array(upper1))
                    mask2 = cv2.inRange(hsv_frame, np.array(lower2), np.array(upper2))
                    mask = cv2.bitwise_or(mask1, mask2)
                else:
                    lower, upper = ranges
                    mask = cv2.inRange(hsv_frame, np.array(lower), np.array(upper))

                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    if cv2.contourArea(contour) < 1000:  # Ignore small objects
                        continue

                    rect = cv2.minAreaRect(contour)
                    center_x, center_y = rect[0]
                    box = cv2.boxPoints(rect)
                    box = np.int0(box)

                    # Calculate offsets and real-world coordinates
                    x_pixel_offset = center_x - origin_x
                    y_pixel_offset = origin_y - center_y
                    x_cm = (y_pixel_offset * pixel_to_cm + y_offset)/100
                    y_cm = (x_pixel_offset * pixel_to_cm +1.5)/100

                    # Publish coordinates
                    msg = Float64MultiArray()
                    msg.data = [float(x_cm), float(y_cm), float(color_id)]
                    self.coordinates_publisher.publish(msg)

                    # Draw bounding box and centroid on frame
                    cv2.drawContours(frame, [box], 0, (0, 255, 0), 2)  # Green bounding box
                    cv2.circle(frame, (int(center_x), int(center_y)), 5, (0, 0, 255), -1)  # Red centroid
                    label = f"{color} ({x_cm:.1f}, {y_cm:.1f})"
                    cv2.putText(frame, label, (int(center_x) - 50, int(center_y) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            # Publish processed frame for RViz2
            self.image_publisher.publish(self.bridge.cv2_to_imgmsg(frame, encoding="bgr8"))

        self.cam.release()




def main(args=None):
    rclpy.init(args=args)
    node = ObjectDetection()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
