import rclpy
from rclpy.node import Node
import numpy as np
from open_manipulator_msgs.srv import SetJointPosition
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

class TrapezoidalPlanner(Node):
    def __init__(self):
        super().__init__('trapezoidal_planner')

        # Initialize service client
        self.client = self.create_client(SetJointPosition, '/goal_joint_space_path')
        
        # Wait for the service to be available
        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Service not available, waiting again...')

        # Motion parameters
        self.p0 = 0.0          # Start position
        self.pf = 1.0          # End position
        self.v_max = 1.0       # Maximum velocity
        self.a_max = 0.5       # Maximum acceleration

        # Initial joint states
        self.current_joint_states = [0.0] * 5

        # Subscribers
        self.create_subscription(JointState, '/joint_states', self.get_current_joint_states, 10)
        self.create_subscription(Float64MultiArray, '/goal_joint_angles', self.planner_callback, 10)

    def get_current_joint_states(self, msg):
        self.current_joint_states = list(msg.position[:5])

    def planner_callback(self, msg):
        trajectories = []
        for i in range(5):
            p0 = self.current_joint_states[i]
            pf = msg.data[i] if i < len(msg.data) else p0

            # Calculate trapezoidal trajectory
            t_acc, t_flat, t_total, t1, t2 = self.trapezoidal_trajectory(p0, pf, self.v_max, self.a_max)

            # Generate positions over time
            positions = []
            t = 0.0
            while t <= t_total:
                pos = self.position_trapezoidal(t, p0, self.v_max, self.a_max, t1, t2, t_total)
                positions.append(pos)
                t += 0.1  # Step size (adjust as needed)

            trajectories.append(positions)

        self.send_request([traj[-1] for traj in trajectories])

    def trapezoidal_trajectory(self, p0, pf, v_max, a_max):
        distance = abs(pf - p0)
        t_acc = v_max / a_max
        d_acc = 0.5 * a_max * t_acc**2

        if 2 * d_acc >= distance:
            t_acc = np.sqrt(distance / a_max)
            t_flat = 0
        else:
            d_flat = distance - 2 * d_acc
            t_flat = d_flat / v_max

        t_total = 2 * t_acc + t_flat
        t1 = t_acc
        t2 = t_acc + t_flat

        return t_acc, t_flat, t_total, t1, t2

    def position_trapezoidal(self, t, p0, v_max, a_max, t1, t2, t_total):
        if t < t1:
            return p0 + 0.5 * a_max * t**2
        elif t < t2:
            return p0 + 0.5 * a_max * t1**2 + v_max * (t - t1)
        else:
            return p0 + 0.5 * a_max * t1**2 + v_max * (t2 - t1) - 0.5 * a_max * (t - t2)**2

    def send_request(self, joint_positions):
        request = SetJointPosition.Request()
        request.planning_group = 'open_manipulator_x'
        request.joint_position.joint_name = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5']
        request.joint_position.position = joint_positions
        request.path_time = 2.0  # Total execution time

        future = self.client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        if future.result() is not None:
            self.get_logger().info('Service call successful')
        else:
            self.get_logger().error('Service call failed')

def main(args=None):
    rclpy.init(args=args)
    planner = TrapezoidalPlanner()
    rclpy.spin(planner)
    planner.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
