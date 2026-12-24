"""Make Unitree's Go1 URDF ready for Isaac Lab training.

Unitree's go1.urdf (unitreerobotics/unitree_ros, robots/go1_description) describes the real robot
for Gazebo. For RL in Isaac Lab we change four things:

1. Drop the massless ``base`` link, so ``trunk`` becomes the root body (Isaac Lab's Go1 config
   refers to ``trunk``).
2. Drop the sensor links (5 cameras, 3 ultrasound sensors, 2 laser-scan frames, the IMU frame).
   They have ~0 mass and add bodies to every simulated robot.
3. Fold the 12 motor-rotor links (0.089 kg each, 1.07 kg in total) into the link they are bolted
   to, so the mass and inertia stay correct but the articulation has 12 fewer bodies.
4. Rewrite ``package://go1_description/meshes/...`` paths to ``../meshes_light/...`` (see decimate_go1_meshes.py) so no ROS package
   lookup is needed.

The fixed ``*_foot`` links are kept: the contact sensor and the feet-air-time reward use them.
Run the converter WITHOUT --merge_joints, otherwise the feet are merged away again.

Usage:
    python tools/clean_go1_urdf.py assets_src/robots/go1/urdf/go1_unitree_original.urdf \
        assets_src/robots/go1/urdf/go1.urdf
"""

import argparse
import re
import xml.etree.ElementTree as ET

import numpy as np

SENSOR_PREFIXES = ("camera_", "ultraSound_", "imu_link")


def rpy_to_matrix(rpy):
    r, p, y = rpy
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx  # URDF convention: R = Rz(yaw) Ry(pitch) Rx(roll)


def parse_origin(elem):
    origin = elem.find("origin") if elem is not None else None
    xyz = np.zeros(3)
    rpy = np.zeros(3)
    if origin is not None:
        xyz = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
        rpy = np.array([float(v) for v in origin.get("rpy", "0 0 0").split()])
    return xyz, rpy_to_matrix(rpy)


def read_inertial(link):
    """Return (mass, com, inertia about com) expressed in the link frame."""
    inertial = link.find("inertial")
    if inertial is None:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    mass = float(inertial.find("mass").get("value"))
    com, rot = parse_origin(inertial)
    a = inertial.find("inertia").attrib
    i_local = np.array(
        [
            [float(a["ixx"]), float(a["ixy"]), float(a["ixz"])],
            [float(a["ixy"]), float(a["iyy"]), float(a["iyz"])],
            [float(a["ixz"]), float(a["iyz"]), float(a["izz"])],
        ]
    )
    return mass, com, rot @ i_local @ rot.T


def combine(parts):
    """Combine (mass, com, inertia-about-com) parts given in one frame."""
    total = sum(m for m, _, _ in parts)
    com = sum(m * c for m, c, _ in parts) / total
    inertia = np.zeros((3, 3))
    for m, c, i in parts:
        d = c - com
        inertia += i + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))  # parallel-axis theorem
    return total, com, inertia


def write_inertial(link, mass, com, inertia):
    old = link.find("inertial")
    if old is not None:
        link.remove(old)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=" ".join(f"{v:.6g}" for v in com), rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=f"{mass:.6g}")
    ET.SubElement(
        inertial,
        "inertia",
        ixx=f"{inertia[0, 0]:.6e}",
        ixy=f"{inertia[0, 1]:.6e}",
        ixz=f"{inertia[0, 2]:.6e}",
        iyy=f"{inertia[1, 1]:.6e}",
        iyz=f"{inertia[1, 2]:.6e}",
        izz=f"{inertia[2, 2]:.6e}",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument(
        "--keep-package-paths",
        action="store_true",
        help="keep package:// mesh paths (then convert with --ros_package_path go1_description assets_src/robots/go1)",
    )
    args = parser.parse_args()

    tree = ET.parse(args.input)
    robot = tree.getroot()
    links = {link.get("name"): link for link in robot.findall("link")}
    joints = robot.findall("joint")

    def remove_link(name):
        robot.remove(links.pop(name))

    def remove_joint(joint):
        robot.remove(joint)

    # 1. base -> trunk becomes root
    for joint in list(joints):
        if joint.find("parent").get("link") == "base":
            remove_joint(joint)
    remove_link("base")

    # 2. sensor links and their joints
    for joint in list(robot.findall("joint")):
        child = joint.find("child").get("link")
        if child.startswith(SENSOR_PREFIXES):
            remove_joint(joint)
    for name in [n for n in links if n.startswith(SENSOR_PREFIXES)]:
        remove_link(name)

    # 3. fold rotor links into their parents (fixed joints)
    for joint in list(robot.findall("joint")):
        child = joint.find("child").get("link")
        if not child.endswith("_rotor"):
            continue
        assert joint.get("type") == "fixed", f"{joint.get('name')} is not fixed"
        parent = joint.find("parent").get("link")
        p_xyz, p_rot = parse_origin(joint)  # rotor frame in parent frame
        m_r, c_r, i_r = read_inertial(links[child])
        rotor_in_parent = (m_r, p_rot @ c_r + p_xyz, p_rot @ i_r @ p_rot.T)
        m_p, c_p, i_p = read_inertial(links[parent])
        write_inertial(links[parent], *combine([(m_p, c_p, i_p), rotor_in_parent]))
        remove_joint(joint)
        remove_link(child)

    # drop Gazebo-only tags
    for tag in ("gazebo", "transmission"):
        for elem in robot.findall(tag):
            robot.remove(elem)

    xml = ET.tostring(robot, encoding="unicode")
    if not args.keep_package_paths:
        # light copies made by tools/decimate_go1_meshes.py; the originals stay in ../meshes/
        xml = re.sub(r"package://go1_description/meshes/", "../meshes_light/", xml)
    with open(args.output, "w") as f:
        f.write('<?xml version="1.0" ?>\n')
        f.write("<!-- Generated by tools/clean_go1_urdf.py from Unitree's go1.urdf. Do not edit by hand. -->\n")
        f.write(xml)

    # summary
    out = ET.parse(args.output).getroot()
    masses = [float(l.find("inertial/mass").get("value")) for l in out.findall("link") if l.find("inertial") is not None]
    revolute = [j.get("name") for j in out.findall("joint") if j.get("type") == "revolute"]
    print(f"links: {len(out.findall('link'))}, revolute joints: {len(revolute)}, total mass: {sum(masses):.3f} kg")


if __name__ == "__main__":
    main()
