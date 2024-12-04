import rclpy
from rclpy.node import Node
import numpy as np
from std_msgs.msg import Float64MultiArray
from open_manipulator_msgs.srv import SetJointPosition, SetKinematicsPose
from sensor_msgs.msg import JointState
from std_msgs.msg import String
import matplotlib.pyplot as plt



class PolynomialPlanner(Node):
    def __init__(self):
        super().__init__('polynomial_planner')

        # Initialize service clients
        self.client = self.create_client(SetJointPosition, '/goal_joint_space_path')
        self.gripper_client = self.create_client(SetJointPosition, '/goal_tool_control')

        # Wait for the services to be available
        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Service for joint control not available, waiting again...')
        while not self.gripper_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Service for gripper control not available, waiting again...')

        # Time and polynomial parameters
        self.t0 = 0          # Start time
        self.tf = 3.0          # End time
        self.dt = (self.tf - self.t0) / 100  # Planning Timestep

        self.current_joint_states = [0.0] * 5  # Initial joint states

        # Flag to manage service calls
        self.request_in_progress = False
        self.new_goal_received = False
        self.latest_goal = None

        # Subscribers
        self.create_subscription(JointState, '/joint_states', self.get_current_joint_states, 10)
        self.create_subscription(Float64MultiArray, '/goal_joint_angles', self.planner_callback, 10)
        self.create_subscription(String, '/gripper_action', self.control_gripper, 10)

        # Store profiles
        self.trajectories = []  # Stores position, velocity, and acceleration profiles for each joint





    def get_current_joint_states(self, msg):
        self.current_joint_states = list(msg.position[:5])  # Assuming a 5-DOF manipulator





    def planner_callback(self, msg):
        # Save the latest goal
        self.latest_goal = msg
        self.new_goal_received = True

        # If no request is in progress, start processing the new goal
        if not self.request_in_progress:
            self.process_new_goal()





    def process_new_goal(self):
        if not self.new_goal_received:
            return

        self.new_goal_received = False  # Reset the new goal flag
        trajectories = []
        self.trajectories = []
        
        for i in range(5):
            p0 = self.current_joint_states[i]
            pf = self.latest_goal.data[i]

            coefficients = self.calculate_polynomial_coefficients(self.t0, self.tf, p0, pf, 0, 0, 0, 0)

            t = self.t0
            positions, velocities, accelerations = [], [], []

            joint_trajectory = []

            while t <= self.tf:
                joint_trajectory.append(self.evaluate_polynomial(coefficients, t))
                positions.append(self.evaluate_polynomial(coefficients, t))
                velocities.append(self.evaluate_derivative(coefficients, t, 1))
                accelerations.append(self.evaluate_derivative(coefficients, t, 2))
                t += self.dt

            trajectories.append(joint_trajectory)
            self.trajectories.append((positions, velocities, accelerations))
        self.send_request(trajectories)
        




    def evaluate_derivative(self, coefficients, t, order):
        if order == 1:  # First derivative (velocity)
            return sum(i * c * (t ** (i - 1)) for i, c in enumerate(coefficients) if i > 0)
        elif order == 2:  # Second derivative (acceleration)
            return sum(i * (i - 1) * c * (t ** (i - 2)) for i, c in enumerate(coefficients) if i > 1)
        else:
            return 0






    def calculate_polynomial_coefficients(self, t0, tf, p0, pf, v0, vf, a0, af):
        A = np.array([
            [1, t0, t0**2, t0**3, t0**4, t0**5],
            [0, 1, 2*t0, 3*t0**2, 4*t0**3, 5*t0**4],
            [0, 0, 2, 6*t0, 12*t0**2, 20*t0**3],
            [1, tf, tf**2, tf**3, tf**4, tf**5],
            [0, 1, 2*tf, 3*tf**2, 4*tf**3, 5*tf**4],
            [0, 0, 2, 6*tf, 12*tf**2, 20*tf**3]
        ])

        B = np.array([p0, v0, a0, pf, vf, af])

        return np.linalg.solve(A, B)

    def evaluate_polynomial(self, coefficients, t):
        return sum(c * (t ** i) for i, c in enumerate(coefficients))

    def send_request(self, trajectories):
        self.request_in_progress = True  # Set the flag to indicate a request is in progress

        request = SetJointPosition.Request()
        request.planning_group = 'open_manipulator_x'
        request.joint_position.joint_name = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5']
        request.joint_position.position = [traj[-1] for traj in trajectories]  # Final positions
        request.path_time = float(self.tf)

        future = self.client.call_async(request)
        future.add_done_callback(self.handle_service_response)

    def handle_service_response(self, future):
        try:
            response = future.result()
            if response:
                self.get_logger().info('Service call successful')
                #self.plot_trajectories()  # Plot after the service finishes
        except Exception as e:
            self.get_logger().error(f'Service call failed: {e}')
        finally:
            self.request_in_progress = False  # Reset the flag
            # Check for new goals
            if self.new_goal_received:
                self.process_new_goal()







    def control_gripper(self, action_msg):
        """
        Control the gripper by sending a position value.
        For example, 0.01 for open, -0.007 for close.
        """
        action = action_msg.data  # Extract the string from the String message
        if action not in ['open', 'close']:
            self.get_logger().error(f"Invalid gripper action: {action}")
            return

        position = -0.007 if action == 'close' else 0.01  # Define positions for 'close' and 'open'

        # Create a service request
        request = SetJointPosition.Request()
        request.planning_group = 'gripper'
        request.joint_position.joint_name = ['gripper']
        request.joint_position.position = [position]
        request.path_time = 1.0  # Time to execute gripper action

        # Call the gripper service
        future = self.gripper_client.call_async(request)
        future.add_done_callback(self.handle_gripper_response)



    def handle_gripper_response(self, future):
        """
        Handle the response for the gripper service call.
        """
        try:
            response = future.result()
            if response:
                self.get_logger().info('Gripper action successful')
        except Exception as e:
            self.get_logger().error(f'Gripper action failed: {e}')




    def plot_trajectories(self):
        """Plots and saves position, velocity, and acceleration profiles"""
        time = np.linspace(self.t0, self.tf, len(self.trajectories[0][0]))
        colors = ['r', 'g', 'b', 'c']  # Colors for each joint
        joints_to_plot = self.trajectories[1:]  # Skip the first joint

        # Create a figure with three subplots
        plt.figure(figsize=(16, 9))

        # Plot Position Profiles
        plt.subplot(3, 1, 1)
        for i, (positions, _, _) in enumerate(joints_to_plot, start=1):
            plt.plot(time, positions, label=f'Joint {i + 1}', color=colors[(i - 1) % len(colors)])
        plt.title('Position Profiles', fontsize=20)
        plt.xlabel('Time (s)', fontsize=16)
        plt.ylabel('Position (rad)', fontsize=16)
        plt.legend(fontsize=12)
        plt.grid(True)

        # Plot Velocity Profiles
        plt.subplot(3, 1, 2)
        for i, (_, velocities, _) in enumerate(joints_to_plot, start=1):
            plt.plot(time, velocities, label=f'Joint {i + 1}', color=colors[(i - 1) % len(colors)])
        plt.title('Velocity Profiles', fontsize=20)
        plt.xlabel('Time (s)', fontsize=16)
        plt.ylabel('Velocity (rad/s)', fontsize=16)
        plt.legend(fontsize=12)
        plt.grid(True)

        # Plot Acceleration Profiles
        plt.subplot(3, 1, 3)
        for i, (_, _, accelerations) in enumerate(joints_to_plot, start=1):
            plt.plot(time, accelerations, label=f'Joint {i + 1}', color=colors[(i - 1) % len(colors)])
        plt.title('Acceleration Profiles', fontsize=20)
        plt.xlabel('Time (s)', fontsize=16)
        plt.ylabel('Acceleration (rad/s²)', fontsize=16)
        plt.legend(fontsize=12)
        plt.grid(True)

        # Adjust layout and save the figure
        plt.tight_layout()
        plt.savefig('joint_profiles.png', dpi=300, bbox_inches='tight')
        plt.close()






def main(args=None):
    rclpy.init(args=args)
    planner = PolynomialPlanner()
    rclpy.spin(planner)
    planner.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()