import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from tf_transformations import euler_from_quaternion, quaternion_from_euler
import std_msgs.msg
import numpy as np
import torch
import torch.nn as nn
import genesis as gs
from .rl_driver.observations import build_observation
from .rl_driver.utils import build_step_state, load_track_state, invalidate_step_caches, inv_transform_by_quat
from .rl_driver.core import SquashedGaussianMLPActor
import math
from typing import Any
import os
import logging
import datetime


class DriverNode(Node):
    def __init__(self):
        super().__init__('driver_node')
        self.get_logger().info("Driver starting")
        
        self.sub_odom = self.create_subscription(
            Odometry,
            '/ego_racecar/odom',
            self.odom_cb,
            10
        )

        self.sub_scan = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_cb,
            10
        )

        self.pub_drive = self.create_publisher(
            AckermannDriveStamped,
            '/drive',
            10
        )
        
        self.timer = self.create_timer(0.1, self.publish_drive)
        
        self.pub_future_points = self.create_publisher(
            MarkerArray,
            '/future_track_points',
            10
        )

        self.device = gs.device if gs.device is not None else torch.device("cpu")

        self.step = 0
        self.track_state = load_track_state("Austin", os.path.join(os.path.dirname(os.path.dirname(__file__)), 'rl_driver'), self.device)

        self.hidden_layers = [256, 256]
        self.num_obs = 368
        self.num_actions = 2
        self.action_clip = 1.0
        self.obs_cfg = {
            "num_obs": 368,
            "obs_scales": {
                "lin_vel": 1.0,
                "ang_vel": 1.0,
            },
            "contact_margin_m": 0.08,
            "future_track_num_points": 60,
            "future_track_horizon_s": 6.0,
            "future_track_width": 2.0,
        }
        self.track_cache_id = 'track'

        self.lookahead_time = 6.0
        self.dt = 0.1
        self.max_steps = self.lookahead_time / self.dt

        self.center = self.track_state["centerline"]
        self.left = self.track_state["w_tr_left"]
        self.right = self.track_state["w_tr_right"]
        
        
        
        # state
        self.lin_vel = torch.zeros(
            (1, 3), dtype=torch.float32, device=gs.device
        )
        self.ang_vel = torch.zeros(
            (1, 3), dtype=torch.float32, device=gs.device
        )
        self.pos = torch.empty(
            (1, 3), dtype=torch.float32, device=gs.device
        )
        self.quat = torch.empty(
            (1, 4), dtype=torch.float32, device=gs.device
        )

        self.episode_steps_buf = torch.zeros(
            (1,), dtype=torch.int32, device=gs.device
        )

        self.obs_buf = torch.zeros(
            (1, self.num_obs), dtype=torch.float32, device=gs.device
        )

        self._step_state: dict[str, Any] = {}
        self._step_state_valid = False

        self.actions = torch.zeros(
            (1, self.num_actions), dtype=torch.float32, device=gs.device
        )
        self.last_actions = torch.zeros_like(self.actions)

        
        
        self._model: SquashedGaussianMLPActor = SquashedGaussianMLPActor(
            obs_dim=self.num_obs,
            act_dim=self.num_actions,
            hidden_sizes=self.hidden_layers,
            activation=nn.ReLU,
            act_limit=1.0,
        )
        
        
        model_path = os.path.join('/sim_ws','src','f1tenth_gym_ros','f1tenth_gym_ros','rl_driver','policy_00000085.pt')
        checkpoint = torch.load(model_path)
        self._model.load_state_dict(checkpoint)
        
        self._model.eval()
        self.prev_time = datetime.datetime.now()

        self.get_logger().info("Init complete")
        

    def _get_step_state(self) -> dict[str, Any]:
        self.get_logger().debug("_get_step_state")
        if not self._step_state_valid:
            self._step_state = build_step_state(
                base_pos=self.pos,
                episode_steps_buf=self.episode_steps_buf,
                track_state=self.track_state,
                device=self.device,
                cache_id=self.track_cache_id,
            )
            self._step_state_valid = True
        
        return self._step_state

    def _update_observation(self):
        self.get_logger().debug("_update_observation")
        step_state = self._get_step_state()
        self.obs_buf = build_observation(
            num_obs=self.num_obs,
            base_lin_vel=self.lin_vel,
            base_ang_vel=self.ang_vel,
            base_pos=self.pos,
            base_quat=self.quat,
            centerline=self.center,
            obs_cfg=self.obs_cfg,
            step_state=step_state,
            device=self.device,
        )

    def _get_actions(self, exploit: bool = False) -> torch.Tensor:
        self.get_logger().debug("_get_actions")
        observation = self.obs_buf
        with torch.no_grad():
            model_obs = observation.to(dtype=torch.float32, device=self.device)
            
            model_action, _ = self._model.forward(
                model_obs,
                deterministic=exploit,
                with_logprob=False,
            )
            
            action = model_action.to(device=self.device, dtype=torch.float32)
        
        action = torch.clamp(action, -self.action_clip, self.action_clip)
        action = action.detach().cpu()
        
        speed = float(action[0])
        steering = float(action[1])


        # self.get_logger().info(action)
        return (speed, steering)
        # return torch.Tensor([0.5, 0.5])
    
    def odom_cb(self, msg):
        self.last_msg = msg
        

    def scan_cb(self, msg):
        ranges = np.array(msg.ranges)

    def compute_steering(self):
        steering = 0.0
        return steering

    def publish_drive(self):
        self.get_logger().info('publish_driver')
        msg = self.last_msg
        if msg is None:
            return
        
        self.curr_time = datetime.datetime.now()
        self.get_logger().info(f'time between callbacks: {self.curr_time - self.prev_time}')
        self.prev_time = self.curr_time

        pos = msg.pose.pose.position
        quat = msg.pose.pose.orientation
        lin_vel = msg.twist.twist.linear
        ang_vel = msg.twist.twist.angular

        self.pos = torch.Tensor([pos.x, -pos.y, pos.z])
        self.quat = torch.Tensor([quat.x, -quat.y, quat.z, quat.w])
        self.lin_vel = inv_transform_by_quat(torch.Tensor([lin_vel.x, -lin_vel.y, lin_vel.z]), self.quat)
        self.ang_vel = inv_transform_by_quat(torch.Tensor([ang_vel.x, -ang_vel.y, ang_vel.z]), self.quat)
        # self.lin_vel = torch.Tensor([lin_vel.x, lin_vel.y, lin_vel.z])
        # self.ang_vel = torch.Tensor([ang_vel.x, ang_vel.y, ang_vel.z])

        self.speed = msg.twist.twist.linear.x

        siny_cosp = 2.0 * (quat.w * quat.z + quat.x * -quat.y)
        cosy_cosp = 1.0 - 2.0 * (quat.y * -quat.y + quat.z * quat.z)
        self.car_heading = math.atan2(siny_cosp, cosy_cosp)
        

        invalidate_step_caches(self.track_state)
        self._step_state_valid = False


        self._update_observation()
        action = self._get_actions()
        
        speed = max(action[0], -1.0)
        steering_angle = action[1]
        # steering_angle = self.compute_steering()
        # speed = 0.1
        
        # self.publish_drive(speed=1.0, steering_angle=0)
        
        # self.publish_drive(speed=max(action[0], -0.3), steering_angle=action[1])
        self.publish_future_points()

        # self.get_logger().info(f"speed: {float(speed)}, steering: {float(steering_angle)}")
        msg = AckermannDriveStamped()
        msg.drive.speed = float(speed)
        msg.drive.steering_angle = float(np.clip((steering_angle - 0.5), -0.4, 0.4))
        self.pub_drive.publish(msg)

    def publish_future_points(self):
        point_buf = self.obs_buf[8:]
        point_buf = point_buf.reshape(60, 6)
        center_pts = -point_buf[:, 0:2]
        left_pts = -point_buf[:, 2:4]
        right_pts = -point_buf[:, 4:6]
        
        marker_array = MarkerArray()

        cos_y = math.cos(self.car_heading)
        sin_y = math.sin(self.car_heading)

        def local_to_global(pts):
            pts = pts.squeeze(0).detach().cpu().numpy()
            # x_global = cos_y * pts[:, 0] - sin_y * pts[:, 1] + float(self.pos[0])
            # y_global = sin_y * pts[:, 0] + cos_y * pts[:, 1] + float(self.pos[1])
            x_global = pts[:, 0] + float(self.pos[0])
            y_global = pts[:, 1] + float(self.pos[1])

            return x_global, y_global

        configs = [
            ('center', center_pts, (0.0, 1.0, 0.0)),  # green
            ('left',   left_pts,   (1.0, 0.0, 0.0)),  # red
            ('right',  right_pts,  (0.0, 0.0, 1.0)),  # blue
        ]

        for i, (name, pts, color) in enumerate(configs):
            x_g, y_g = local_to_global(pts)

            marker = Marker()
            marker.header.frame_id = 'map'
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = name
            marker.id = i
            marker.type = Marker.POINTS
            marker.action = Marker.ADD
            marker.scale.x = 0.05
            marker.scale.y = 0.05
            marker.color.r = color[0]
            marker.color.g = color[1]
            marker.color.b = color[2]
            marker.color.a = 1.0

            for x, y in zip(x_g, y_g):
                p = Point()
                p.x = float(x)
                p.y = float(y)
                p.z = 0.0
                marker.points.append(p)

            marker_array.markers.append(marker)


        tmp = self.obs_buf.detach().cpu().numpy()

        marker = Marker()
        marker.header.frame_id = 'map'
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'velocity'
        marker.id = 3
        marker.type = Marker.ARROW
        marker.action = Marker.ADD
        marker.scale.x = 0.1
        marker.scale.y = 0.2
        marker.scale.z = 0.1
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 1.0
        marker.color.a = 1.0
        
        p = Point()
        p.x = 0.0
        p.y = 0.0
        marker.points.append(p)

        p = Point()
        p.x = float(tmp[0]) * 5
        p.y = float(tmp[1]) * 5
        marker.points.append(p)

        marker_array.markers.append(marker)

        # marker = Marker()
        # marker.header.frame_id = 'map'
        # marker.header.stamp = self.get_clock().now().to_msg()
        # marker.ns = 'x'
        # marker.id = 5
        # marker.type = Marker.ARROW
        # marker.action = Marker.ADD
        # marker.scale.x = 0.1
        # marker.scale.y = 0.2
        # marker.scale.z = 0.1
        # marker.color.r = 1.0
        # marker.color.g = 0.0
        # marker.color.b = 0.0
        # marker.color.a = 1.0
        
        # p = Point()
        # p.x = 0.0
        # p.y = 0.0
        # marker.points.append(p)

        # p = Point()
        # p.x = 5.0
        # p.y = 0.0
        # marker.points.append(p)
        
        # marker_array.markers.append(marker)
        # marker = Marker()
        # marker.header.frame_id = 'map'
        # marker.header.stamp = self.get_clock().now().to_msg()
        # marker.ns = 'y'
        # marker.id = 4
        # marker.type = Marker.ARROW
        # marker.action = Marker.ADD
        # marker.scale.x = 0.1
        # marker.scale.y = 0.2
        # marker.scale.z = 0.1
        # marker.color.r = 0.0
        # marker.color.g = 0.0
        # marker.color.b = 1.0
        # marker.color.a = 1.0
        
        # p = Point()
        # p.x = 0.0
        # p.y = 0.0
        # marker.points.append(p)

        # p = Point()
        # p.x = 0.0
        # p.y = 5.0
        # marker.points.append(p)

        # marker_array.markers.append(marker)

        
        self.pub_future_points.publish(marker_array)


def main(args=None):
    rclpy.init(args=args)
    logging.basicConfig(level=logging.INFO)
    node = DriverNode()
    rclpy.spin(node)


if __name__ == '__main__':
    main()