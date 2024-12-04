import rclpy
from rclpy.node import Node
import numpy as np
from std_msgs.msg import Float64MultiArray
from open_manipulator_msgs.srv import SetJointPosition, SetKinematicsPose
from sensor_msgs.msg import JointState
from std_msgs.msg import String




class PolynomialPlanner(Node):
    def __init__(self):
        super().__init__('polynomial_planner')

        # Initialize service client
        self.client = self.create_client(SetJointPosition, '/goal_joint_space_path')
        
        # Wait for the service to be available
        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Service not available, waiting again...')

        # Initialize gripper action publisher
        self.gripper_action_publisher = self.create_publisher(String, '/gripper_action', 10)

        # Time and polynomial parameters
        self.t0 = 0          # Start time
        self.tf = 8          # End time
        self.dt = (self.tf - self.t0) / 100  # Planning timestep

        self.current_joint_states = [0.0] * 4  # Adjust for a 4-DOF manipulator

        # Subscribers
        self.create_subscription(JointState, '/joint_states', self.get_current_joint_states, 10)
        self.create_subscription(Float64MultiArray, '/goal_joint_angles', self.planner_callback, 10)

        # Timer for repetitive calls
        self.timer = None
        self.trajectories = []
        self.current_trajectory_index = 0
        self.request_in_progress = False





    def get_current_joint_states(self, msg):
        self.current_joint_states = list(msg.position[:4])  # Assuming 4-DOF manipulator







    def planner_callback(self, msg):
        # Plan a 5th-order polynomial trajectory for each joint
        self.trajectories = []

        for i in range(4):  # Adjust for 4-DOF manipulator
            p0 = self.current_joint_states[i]
            pf = msg.data[i]

            coefficients = self.calculate_polynomial_coefficients(self.t0, self.tf, p0, pf, 0, 0, 0, 0)

            t = self.t0
            joint_trajectory = []

            # Iterate over time step and calculate the trajectory for the joint
            while t <= self.tf:
                joint_trajectory.append(self.evaluate_polynomial(coefficients, t))
                t += self.dt

            self.trajectories.append(joint_trajectory)

        # Start sending the requests using a timer
        self.current_trajectory_index = 0
        if self.timer is None:
            self.timer = self.create_timer(1.0, self.send_next_request)







    def calculate_polynomial_coefficients(self, t0, tf, p0, pf, v0, vf, a0, af):
        # Solve for polynomial coefficients
        A = np.array([
            [1, t0, t0**2, t0**3, t0**4, t0**5],
            [0, 1, 2 * t0, 3 * t0**2, 4 * t0**3, 5 * t0**4],
            [0, 0, 2, 6 * t0, 12 * t0**2, 20 * t0**3],
            [1, tf, tf**2, tf**3, tf**4, tf**5],
            [0, 1, 2 * tf, 3 * tf**2, 4 * tf**3, 5 * tf**4],
            [0, 0, 2, 6 * tf, 12 * tf**2, 20 * tf**3]
        ])

        B = np.array([p0, v0, a0, pf, vf, af])

        return np.linalg.solve(A, B)






    def evaluate_polynomial(self, coefficients, t):
        return sum(c * (t ** i) for i, c in enumerate(coefficients))





    def send_next_request(self):
        # Check if there's an ongoing request
        if self.request_in_progress or self.current_trajectory_index >= len(self.trajectories[0]):
            if self.current_trajectory_index >= len(self.trajectories[0]):
                self.timer.cancel()
                self.timer = None
            return

        self.request_in_progress = True

        # Extract the current positions for the trajectory
        current_positions = [
            traj[self.current_trajectory_index] for traj in self.trajectories
        ]

        # Create the service request
        request = SetJointPosition.Request()
        request.planning_group = 'open_manipulator_x'
        request.joint_position.joint_name = ['joint_1', 'joint_2', 'joint_3', 'joint_4']
        request.joint_position.position = current_positions
        request.path_time = float(self.tf)

        # Send the request
        future = self.client.call_async(request)
        future.add_done_callback(self.handle_service_response)





    def handle_service_response(self, future):
        try:
            response = future.result()
            self.get_logger().info('Service call successful')
        except Exception as e:
            self.get_logger().error(f'Service call failed: {e}')
        finally:
            self.request_in_progress = False
            self.current_trajectory_index += 1  # Proceed to the next trajectory point





    def control_gripper(self, action):
        """
        Control the gripper by publishing an 'open' or 'close' command.
        """
        if action not in ['open', 'close']:
            self.get_logger().error(f"Invalid gripper action: {action}")
            return

        msg = String()
        msg.data = action
        self.gripper_action_publisher.publish(msg)
        self.get_logger().info(f"Gripper action '{action}' published.")

        # Optionally, you can add a delay for the gripper to execute the action.
        self.get_logger().info("Gripper action complete.")







def main(args=None):
    rclpy.init(args=args)
    planner = PolynomialPlanner()
    rclpy.spin(planner)
    planner.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()