#!/usr/bin/env python

from __future__ import print_function  # for print function in python2
import sys, select, termios, tty
import os

import rospy
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty
import rosgraph
import roslaunch
import socket
import rospkg
import math

from rospy.exceptions import TransportInitError

takeoff_height = 0.3
half_pi = math.pi / 2.0

instruction_msg = """
Instruction:

r: reset all gimbals and arming motor (please do before takeoff)
t: takeoff  Not recommended, since it will make the robot unstable don't know why.
h: disarming motor (halt)

m: reset all gimbals
n: reset all joints

NOTE: Only safe to move between consecutive targets
0: sea horse
1: spiral model
2: V shape
3: reset
4: W (horizontal)
5: reverse_reset

---------------------------

     q           w           e           [
   (open)    (forward)     (close)   (move up)

     a           s           d           ]
(move left)  (backward) (move right) (move down)


Please don't have caps lock on.
CTRL+c to quit
---------------------------
"""

init_joints_angles = [0.0, 1.571, 0.0, 1.571, 0.0, 1.571]

joints_ctrl_msg = JointState()
joints_ctrl_msg.position = init_joints_angles

def getKey():
    tty.setraw(sys.stdin.fileno())
    select.select([sys.stdin], [], [], 0)
    key = sys.stdin.read(1)
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    return key


def printMsg(msg, msg_len=50):
    print(msg.ljust(msg_len) + "\r", end="")


if __name__ == "__main__":
    settings = termios.tcgetattr(sys.stdin)
    rospy.init_node("dragon_mpc_keyboard_cmd")
    robot_ns = rospy.get_param("~robot_ns", "")
    print(instruction_msg)

    if not robot_ns:
        master = rosgraph.Master('/rostopic')
        try:
            _, subs, _ = master.getSystemState()

        except socket.error:
            raise TransportInitError("Unable to communicate with master!")

        teleop_topics = [topic[0] for topic in subs if 'teleop_command/start' in topic[0]]
        if len(teleop_topics) == 1:
            robot_ns = teleop_topics[0].split('/teleop')[0]

    ns = robot_ns + "/teleop_command"
    start_pub = rospy.Publisher(ns + '/start', Empty, queue_size=1)
    halt_pub = rospy.Publisher(ns + '/halt', Empty, queue_size=1)

    target_com_pos_pub = rospy.Publisher('/dragon_mpc/target_com_offset', PoseStamped, queue_size=1)
    target_joint_state_pub = rospy.Publisher('/dragon_mpc/target_joints', JointState, queue_size=1)

    gimbal_ctrl_pub = rospy.Publisher('dragon/gimbals_ctrl', JointState, queue_size=1)
    joints_ctrl_pub = rospy.Publisher('dragon/joints_ctrl', JointState, queue_size=1)

    xy_vel = rospy.get_param("xy_vel", 0.5)
    z_vel = rospy.get_param("z_vel", 0.5)
    yaw_vel = rospy.get_param("yaw_vel", 0.2)

    freq = rospy.get_param("~freq", 100)

    # launch
    uuid = roslaunch.rlutil.get_or_generate_uuid(None, False)
    roslaunch.configure_logging(uuid)

    rospack = rospkg.RosPack()
    pkg_path = rospack.get_path("dragon_mpc")
    launch_file = os.path.join(pkg_path, "launch/dragon_mpc.launch")

    launch_args = [f"com_target_offset:=[0.0, 0.0, {takeoff_height}]"]

    roslaunch_file = [(launch_file, launch_args)]

    parent = roslaunch.parent.ROSLaunchParent(uuid, roslaunch_file)

    try:
        while True:
            key = getKey()

            msg = ""

            # if key == 'l':
            #     land_pub.publish(Empty())
            #     msg = "send land command"
            if key == 'r':
                gimbal_ctrl_msg = JointState()
                gimbal_ctrl_msg.header.stamp = rospy.Time.now()

                gimbal_ctrl_msg.position = [0.0] * 8  # Reset gimbal position
                gimbal_ctrl_pub.publish(gimbal_ctrl_msg)
                msg = "send reset gimbal state command\n"

                start_pub.publish(Empty())
                msg += "send motor-arming command"
            if key == 'h':
                halt_pub.publish(Empty())
                parent.shutdown()
                msg = "send motor-disarming (halt) command"
            # if key == 'f':
            #     force_landing_pub.publish(Empty())
            #     msg = "send force landing command"
            if key == 't':
                msg = f"launch dragon_mpc with com_target_offset: {takeoff_height}"
                parent = roslaunch.parent.ROSLaunchParent(uuid, roslaunch_file)
                parent.start()
            # if key == 'x':
            #     motion_start_pub.publish()
            #     msg = "send task-start command"
            # ============= joints control ==============
            if key == '0':
                joints_ctrl_msg.header.stamp = rospy.Time.now()
                joints_ctrl_msg.position = [-0.6, -half_pi, -0.6, 0, 0, half_pi]
                target_joint_state_pub.publish(joints_ctrl_msg)
                msg = "send sea horse joint state command"
            if key == '1':
                joints_ctrl_msg.header.stamp = rospy.Time.now()
                joints_ctrl_msg.position = [-0.8, 1.2, -0.8, 1.2, -0.8, 1.2]
                target_joint_state_pub.publish(joints_ctrl_msg)
                msg = "send spiral model joint state command"
            if key == '2':
                joint_state_msg = JointState()
                joint_state_msg.header.stamp = rospy.Time.now()

                joint_state_msg.position = [0.0, half_pi, -1.0, 0.0, 0.0, half_pi]
                target_joint_state_pub.publish(joint_state_msg)
                msg = "send V shape joint state command"
            if key == '3':
                joints_ctrl_msg.header.stamp = rospy.Time.now()
                joints_ctrl_msg.position = [0.0, half_pi, 0.0, half_pi, 0.0, half_pi]
                target_joint_state_pub.publish(joints_ctrl_msg)
                msg = "send reset joint state command"
            if key == '4':
                joint_state_msg = JointState()
                joint_state_msg.header.stamp = rospy.Time.now()

                joint_state_msg.position = [0.0, half_pi, 0.0, -half_pi, 0.0, half_pi]
                target_joint_state_pub.publish(joint_state_msg)
                msg = "send W (horizontal) joint state command"
            if key == '5':
                joints_ctrl_msg.header.stamp = rospy.Time.now()
                joints_ctrl_msg.position = [0.0, -half_pi, 0.0, -half_pi, 0.0, -half_pi]
                target_joint_state_pub.publish(joints_ctrl_msg)
                msg = "send reverse reset joint state command"

            if key == 'q':  # open the arm
                joints_ctrl_msg.header.stamp = rospy.Time.now()
                for i in {1, 3, 5}:
                    joints_ctrl_msg.position[i] -= 0.05
                    if joints_ctrl_msg.position[i] < 0:
                        joints_ctrl_msg.position[i] = 0

                target_joint_state_pub.publish(joints_ctrl_msg)

                msg = "send joint open command, all by 0.05 rad"
            if key == 'e':  # close the arm
                joints_ctrl_msg.header.stamp = rospy.Time.now()
                for i in {1, 3, 5}:
                    joints_ctrl_msg.position[i] += 0.05
                    if joints_ctrl_msg.position[i] > 1.57:
                        joints_ctrl_msg.position[i] = 1.57

                target_joint_state_pub.publish(joints_ctrl_msg)
                msg = "send joint close command, all by 0.05 rad"

            # ============= com offset control ==============
            if key == 'd':
                com_offset_pos = PoseStamped()
                com_offset_pos.header.stamp = rospy.Time.now()
                com_offset_pos.header.frame_id = "dragon/cog"

                com_offset_pos.pose.position.x = xy_vel * 1 / freq
                target_com_pos_pub.publish(com_offset_pos)
                msg = f"send +x com offset command {xy_vel * 1 / freq:.2f} m"
            if key == 'a':
                com_offset_pos = PoseStamped()
                com_offset_pos.header.stamp = rospy.Time.now()
                com_offset_pos.header.frame_id = "dragon/cog"

                com_offset_pos.pose.position.x = -xy_vel * 1 / freq
                target_com_pos_pub.publish(com_offset_pos)
                msg = f"send -x com offset command {-xy_vel * 1 / freq:.2f} m"
            if key == 'w':
                com_offset_pos = PoseStamped()
                com_offset_pos.header.stamp = rospy.Time.now()
                com_offset_pos.header.frame_id = "dragon/cog"

                com_offset_pos.pose.position.y = xy_vel * 1 / freq
                target_com_pos_pub.publish(com_offset_pos)
                msg = f"send +y com offset command {xy_vel * 1 / freq:.2f} m"
            if key == 's':
                com_offset_pos = PoseStamped()
                com_offset_pos.header.stamp = rospy.Time.now()
                com_offset_pos.header.frame_id = "dragon/cog"

                com_offset_pos.pose.position.y = -xy_vel * 1 / freq
                target_com_pos_pub.publish(com_offset_pos)
                msg = f"send -y com offset command {-xy_vel * 1 / freq:.2f} m"
            if key == '[':
                com_offset_pos = PoseStamped()
                com_offset_pos.header.stamp = rospy.Time.now()
                com_offset_pos.header.frame_id = "dragon/cog"

                com_offset_pos.pose.position.z = z_vel * 1 / freq
                target_com_pos_pub.publish(com_offset_pos)
                msg = f"send +z com offset command {z_vel * 1 / freq:.2f} m"
            if key == ']':
                com_offset_pos = PoseStamped()
                com_offset_pos.header.stamp = rospy.Time.now()
                com_offset_pos.header.frame_id = "dragon/cog"

                com_offset_pos.pose.position.z = -z_vel * 1 / freq
                target_com_pos_pub.publish(com_offset_pos)
                msg = f"send -z com offset command {-z_vel * 1 / freq:.2f} m"

            # ============= reset control ==============
            if key == 'm':
                gimbal_ctrl_msg = JointState()
                gimbal_ctrl_msg.header.stamp = rospy.Time.now()

                gimbal_ctrl_msg.position = [0.0] * 8  # Reset gimbal position
                gimbal_ctrl_pub.publish(gimbal_ctrl_msg)
                msg = "send reset gimbal state command"
            if key == 'n':
                joints_ctrl_msg = JointState()
                joints_ctrl_msg.header.stamp = rospy.Time.now()
                joints_ctrl_msg.position = [0.0, 1.571, 0.0, 1.571, 0.0, 1.571]  # Reset joint position
                joints_ctrl_pub.publish(joints_ctrl_msg)
                msg = "send reset joint state command"

            if key == '\x03':
                break

            printMsg(msg)
            rospy.sleep(1 / freq)

    except Exception as e:
        print(repr(e))
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
