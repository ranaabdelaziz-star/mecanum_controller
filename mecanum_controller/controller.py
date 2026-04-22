import rclpy
from rclpy.node import Node
import math

from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float32MultiArray


def normalize_angle(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


class MecanumController(Node):

    def __init__(self):
        super().__init__('mecanum_controller')

        # === Subscribers ===
        self.sub_odom = self.create_subscription(
            Odometry, '/odom', self.odom_cb, 10)

        self.sub_target = self.create_subscription(
            PoseStamped, '/target_pose', self.target_cb, 10)

        # === Publisher ===
        self.pub = self.create_publisher(
            Float32MultiArray, '/wheel_vel', 10)

        # === Timer ===
        self.timer = self.create_timer(0.02, self.control_loop)

        # === Current pose ===
        self.x = self.y = self.theta = 0.0

        # === Path handling ===
        self.path = []
        self.index = 0
        self.goal_reached = False

        # === Smoothed target ===
        self.xr_s = 0.0
        self.yr_s = 0.0

        # === Gains ===
        self.Kp = 1.0
        self.Ktheta = 2.0

        # === Robot params ===
        self.r = 0.05
        self.L = 0.2
        self.W = 0.2
        self.k = self.L + self.W

        # === Limits ===
        self.vx_max = 0.5
        self.vy_max = 0.5
        self.omega_max = 1.0

        # === Velocity ramp ===
        self.vx_prev = 0.0
        self.vy_prev = 0.0
        self.omega_prev = 0.0

    # =========================
    # ODOM CALLBACK
    # =========================
    def odom_cb(self, msg):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        self.theta = math.atan2(
            2*(q.w*q.z + q.x*q.y),
            1 - 2*(q.y*q.y + q.z*q.z)
        )

    # =========================
    # TARGET CALLBACK
    # =========================
    def target_cb(self, msg):
        xr = msg.pose.position.x
        yr = msg.pose.position.y

        q = msg.pose.orientation
        thetar = math.atan2(
            2*(q.w*q.z + q.x*q.y),
            1 - 2*(q.y*q.y + q.z*q.z)
        )

        # store as single-point path
        self.path = [(xr, yr, thetar)]
        self.index = 0
        self.goal_reached = False

    # =========================
    # CLAMP FUNCTION
    # =========================
    def clamp(self, val, min_val, max_val):
        return max(min(val, max_val), min_val)

    # =========================
    # CONTROL LOOP
    # =========================
    def control_loop(self):

        # --- No path ---
        if len(self.path) == 0:
            return

        # --- Current target ---
        xr, yr, thetar = self.path[self.index]

        # --- Smoothing target ---
        alpha = 0.1
        self.xr_s += alpha * (xr - self.xr_s)
        self.yr_s += alpha * (yr - self.yr_s)

        # --- Error ---
        ex = self.xr_s - self.x
        ey = self.yr_s - self.y
        etheta = normalize_angle(thetar - self.theta)

        # --- Waypoint switching ---
        distance = math.sqrt(ex**2 + ey**2)
        if distance < 0.05:
            self.goal_reached = True

        if self.goal_reached:
            msg = Float32MultiArray()
            msg.data = [0.0, 0.0, 0.0, 0.0]
            self.pub.publish(msg)
            return

        # --- Transform to body frame ---
        ex_b = math.cos(self.theta)*ex + math.sin(self.theta)*ey
        ey_b = -math.sin(self.theta)*ex + math.cos(self.theta)*ey

        # --- PD control ---
        vx = self.Kp * ex_b
        vy = self.Kp * ey_b
        omega = self.Ktheta * etheta

        # --- Smooth rotation influence ---
        scale = max(0.0, 1.0 - abs(etheta))
        vx *= scale
        vy *= scale

        # --- Clamp ---
        vx = self.clamp(vx, -self.vx_max, self.vx_max)
        vy = self.clamp(vy, -self.vy_max, self.vy_max)
        omega = self.clamp(omega, -self.omega_max, self.omega_max)

        # --- Velocity ramp ---
        alpha_v = 0.2
        vx = self.vx_prev + alpha_v*(vx - self.vx_prev)
        vy = self.vy_prev + alpha_v*(vy - self.vy_prev)
        omega = self.omega_prev + alpha_v*(omega - self.omega_prev)

        self.vx_prev = vx
        self.vy_prev = vy
        self.omega_prev = omega

        # --- Mecanum kinematics ---
        w_fl = (vx - vy - self.k * omega) / self.r
        w_fr = (vx + vy + self.k * omega) / self.r
        w_rl = (vx + vy - self.k * omega) / self.r
        w_rr = (vx - vy + self.k * omega) / self.r

        # --- Normalize wheel speeds ---
        max_w = max(abs(w_fl), abs(w_fr), abs(w_rl), abs(w_rr))
        max_allowed = 10.0

        if max_w > max_allowed:
            scale = max_allowed / max_w
            w_fl *= scale
            w_fr *= scale
            w_rl *= scale
            w_rr *= scale

        # --- Publish ---
        msg = Float32MultiArray()
        msg.data = [w_fl, w_fr, w_rl, w_rr]
        self.pub.publish(msg)

        # --- Debug ---
        self.get_logger().info(
            f"ex:{ex:.2f}, ey:{ey:.2f}, vx:{vx:.2f}, vy:{vy:.2f}, w:{omega:.2f}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = MecanumController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
