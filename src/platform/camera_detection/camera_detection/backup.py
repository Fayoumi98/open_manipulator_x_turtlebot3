import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
import cv2
import numpy as np
import time

class ObjectDetection(Node):
    def __init__(self):
        super().__init__('object_detection')
        self.publisher_ = self.create_publisher(Float64MultiArray, 'object_coordinates', 10)
        self.pixel_to_mm = self.calibrate_camera()
        if self.pixel_to_mm is not None:
            self.detect_objects()
        else:
            self.get_logger().error("Calibration failed. Exiting.")

    def calibrate_camera(self):
        """
        Calibrates the camera using a known red block of fixed dimensions.
        Returns the pixel-to-mm conversion factor.
        """
        duration = 2

        known_width_mm = 37.14  # Known width of the red block in mm
        known_height_mm = 22.24  # Known height of the red block in mm

        cam = cv2.VideoCapture("/dev/video0")
        if not cam.isOpened():
            raise RuntimeError("Could not open the camera.")

        pixel_to_mm_values = []
        start_time = time.time()

        while time.time() - start_time < duration:
            ret, frame = cam.read()
            if not ret:
                continue

            # Convert to HSV and isolate red
            hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lower_red1 = np.array([0, 120, 70])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([170, 120, 70])
            upper_red2 = np.array([180, 255, 255])
            mask1 = cv2.inRange(hsv_frame, lower_red1, upper_red1)
            mask2 = cv2.inRange(hsv_frame, lower_red2, upper_red2)
            mask = cv2.bitwise_or(mask1, mask2)

            # Morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            # Detect contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            largest_contour = max(contours, key=cv2.contourArea, default=None)

            if largest_contour is not None:
                rect = cv2.minAreaRect(largest_contour)
                width, height = rect[1]
                if width > 0 and height > 0:
                    pixel_to_mm_width = known_width_mm / width
                    pixel_to_mm_height = known_height_mm / height
                    pixel_to_mm = (pixel_to_mm_width + pixel_to_mm_height) / 2
                    pixel_to_mm_values.append(pixel_to_mm)

        cam.release()
        if pixel_to_mm_values:
            return np.mean(pixel_to_mm_values)
        else:
            raise RuntimeError("Calibration failed. No valid contours detected.")

    def detect_objects(self):   
        pixel_to_cm = self.pixel_to_mm / 10  # cm/pixel
        y_offset = 11.3  # cm offset in the Y direction
        manipulator_origin = (-11.3 + 2.54, 0)  # Manipulator origin in real-world coordinates

        cam = cv2.VideoCapture("/dev/video0")
        if not cam.isOpened():
            self.get_logger().error("Could not open the camera.")
            return

        while rclpy.ok():
            ret, frame = cam.read()
            if not ret:
                self.get_logger().error("Failed to capture image.")
                break

            # Convert to HSV
            hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lower_red1 = np.array([0, 120, 70])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([170, 120, 70])
            upper_red2 = np.array([180, 255, 255])
            mask1 = cv2.inRange(hsv_frame, lower_red1, upper_red1)
            mask2 = cv2.inRange(hsv_frame, lower_red2, upper_red2)
            mask = cv2.bitwise_or(mask1, mask2)

            # Morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            # Detect contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 1000:
                    continue

                rect = cv2.minAreaRect(contour)
                center_x, center_y = rect[0]

                # Convert to real-world coordinates
                frame_height, frame_width = frame.shape[:2]
                origin_x, origin_y = frame_width // 2, frame_height // 2
                x_pixel_offset = center_x - origin_x
                y_pixel_offset = origin_y - center_y

                y_cm = (x_pixel_offset * pixel_to_cm)/100
                x_cm = (y_pixel_offset * pixel_to_cm + y_offset)/100

                # Publish coordinates
                msg = Float64MultiArray()
                msg.data = [x_cm, y_cm]
                self.publisher_.publish(msg)
                self.get_logger().info(f"Published coordinates: X={x_cm:.2f} cm, Y={y_cm:.2f} cm")

        cam.release()

def main(args=None):
    rclpy.init(args=args)
    node = ObjectDetection()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
