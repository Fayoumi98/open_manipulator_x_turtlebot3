import rclpy
from rclpy.node import Node
import numpy as np
from std_msgs.msg import Float64MultiArray
from open_manipulator_msgs.srv import SetJointPosition, SetKinematicsPose
from sensor_msgs.msg import JointState



class PolynomialPlanner(Node):
    def __init__(self):
        super().__init__('polynomial_planner')

        # Initialize service client
        self.client = self.create_client(SetJointPosition, '/goal_joint_space_path')
        
        # Wait for the service to be available
        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Service not available, waiting again...')

        # Time and polynomial parameters
        self.t0 = 0          # Start time
        self.tf = 10         # End time
        self.dt = (self.tf - self.t0) / 100  # Planning Timestep

        self.current_joint_states = [0.0] * 5  # Initial joint states

        # Subscribers
        self.create_subscription(JointState, '/joint_states', self.get_current_joint_states, 10)
        self.create_subscription(Float64MultiArray, '/goal_joint_angles', self.planner_callback, 10)

    def get_current_joint_states(self, msg):
        
        self.current_joint_states = list(msg.position[:5])  # Assuming a 5-DOF manipulator

    def planner_callback(self, msg):

        # Plan a 5th-order polynomial trajectory for each joint
        trajectories = []
        
        for i in range(5):

            p0 = self.current_joint_states[i]
            pf = msg.data[i]

            coefficients = self.calculate_polynomial_coefficients(self.t0, self.tf, p0, pf, 0, 0, 0, 0)

            t = self.t0
            joint_trajectory = []

            # iterate over time step and calculate the trajectory for the joint given the coefficients
            while t <= self.tf:
                joint_trajectory.append(self.evaluate_polynomial(coefficients, t))
                t += self.dt

            trajectories.append(joint_trajectory)

        # Send the request to the service
        self.send_request(trajectories)



    def calculate_polynomial_coefficients(self, t0, tf, p0, pf, v0, vf, a0, af):

        # Solve for polynomial coefficients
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

        request = SetJointPosition.Request()
        request.planning_group = 'open_manipulator_x'
        request.joint_position.joint_name = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5']
        request.joint_position.position = [traj[-1] for traj in trajectories]  # Final positions of the joints
        request.path_time = float(self.tf)  # Time to execute the trajectory

        future = self.client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        if future.result() is not None:
            self.get_logger().info('Service call successful')
        else:
            self.get_logger().error('Service call failed')




def main(args=None):
    rclpy.init(args=args)
    planner = PolynomialPlanner()
    rclpy.spin(planner)
    planner.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
