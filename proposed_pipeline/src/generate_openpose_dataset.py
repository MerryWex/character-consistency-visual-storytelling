from pathlib import Path
from PIL import Image, ImageDraw


OUT_DIR = Path("data/poses/mabel_openpose")
SIZE = 1024

LINE_WIDTH = 18
POINT_RADIUS = 14
BACKGROUND = (0, 0, 0)

LIMB_COLORS = [
    (255, 0, 0), (255, 120, 0), (255, 255, 0),
    (120, 255, 0), (0, 255, 0), (0, 255, 120),
    (0, 255, 255), (0, 120, 255), (0, 0, 255),
    (120, 0, 255), (255, 0, 255), (255, 0, 120),
]

POSES = {
    "pose_01_standing_front": "standing_front",
    "pose_02_standing_relaxed": "standing_relaxed",
    "pose_03_standing_left": "standing_left",
    "pose_04_standing_right": "standing_right",
    "pose_05_hand_up_left": "hand_up_left",
    "pose_06_hand_up_right": "hand_up_right",
    "pose_07_waving_left": "waving_left",
    "pose_08_waving_right": "waving_right",
    "pose_09_pointing_left": "pointing_left",
    "pose_10_pointing_right": "pointing_right",
    "pose_11_pointing_down_left": "pointing_down_left",
    "pose_12_pointing_down_right": "pointing_down_right",
    "pose_13_walking_left": "walking_left",
    "pose_14_walking_right": "walking_right",
    "pose_15_running_left": "running_left",
    "pose_16_running_right": "running_right",
    "pose_17_surprised": "surprised",
    "pose_18_bending_forward": "bending_forward",
    "pose_19_crouching": "crouching",
    "pose_20_peeking": "peeking",
    "pose_21_picking_object_left": "picking_object_left",
    "pose_22_picking_object_right": "picking_object_right",
    "pose_23_holding_object_two_hands": "holding_object_two_hands",
    "pose_24_holding_small_object_close": "holding_small_object_close",
    "pose_25_holding_key": "holding_key",
    "pose_26_reaching_left": "reaching_left",
    "pose_27_reaching_right": "reaching_right",
    "pose_28_pushing_door_left": "pushing_door_left",
    "pose_29_pushing_door_right": "pushing_door_right",
    "pose_30_looking_down": "looking_down",
}


LIMBS = [
    ("neck", "left_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),

    ("neck", "right_shoulder"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),

    ("neck", "mid_hip"),

    ("mid_hip", "left_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),

    ("mid_hip", "right_hip"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]


def mirror(points):
    return {k: (SIZE - x, y) for k, (x, y) in points.items()}


def base_pose():
    return {
        "neck": (512, 290),
        "mid_hip": (512, 560),

        "left_shoulder": (420, 320),
        "left_elbow": (390, 455),
        "left_wrist": (375, 590),

        "right_shoulder": (604, 320),
        "right_elbow": (634, 455),
        "right_wrist": (649, 590),

        "left_hip": (455, 575),
        "left_knee": (430, 730),
        "left_ankle": (405, 890),

        "right_hip": (569, 575),
        "right_knee": (594, 730),
        "right_ankle": (619, 890),
    }


def pose(kind):
    p = base_pose()

    if kind == "standing_front":
        pass

    elif kind == "standing_relaxed":
        p["left_wrist"] = (350, 620)
        p["right_wrist"] = (674, 620)

    elif kind == "standing_left":
        p.update({
            "neck": (470, 290), "mid_hip": (500, 560),
            "left_shoulder": (435, 320), "right_shoulder": (505, 320),
            "left_elbow": (425, 455), "left_wrist": (415, 590),
            "right_elbow": (525, 455), "right_wrist": (535, 590),
            "left_hip": (475, 575), "right_hip": (525, 575),
            "left_knee": (475, 730), "left_ankle": (460, 890),
            "right_knee": (525, 730), "right_ankle": (545, 890),
        })

    elif kind == "standing_right":
        return mirror(pose("standing_left"))

    elif kind == "hand_up_left":
        p["left_elbow"] = (400, 245)
        p["left_wrist"] = (365, 115)

    elif kind == "hand_up_right":
        return mirror(pose("hand_up_left"))

    elif kind == "waving_left":
        p["left_elbow"] = (395, 245)
        p["left_wrist"] = (310, 160)

    elif kind == "waving_right":
        return mirror(pose("waving_left"))

    elif kind == "pointing_left":
        p["left_elbow"] = (350, 360)
        p["left_wrist"] = (220, 360)

    elif kind == "pointing_right":
        return mirror(pose("pointing_left"))

    elif kind == "pointing_down_left":
        p["left_elbow"] = (365, 430)
        p["left_wrist"] = (295, 610)

    elif kind == "pointing_down_right":
        return mirror(pose("pointing_down_left"))

    elif kind == "walking_left":
        p.update({
            "neck": (475, 290), "mid_hip": (515, 560),
            "left_shoulder": (390, 320), "right_shoulder": (560, 320),
            "left_elbow": (360, 455), "left_wrist": (330, 590),
            "right_elbow": (610, 450), "right_wrist": (675, 550),
            "left_hip": (460, 575), "right_hip": (570, 575),
            "left_knee": (420, 735), "left_ankle": (340, 865),
            "right_knee": (610, 725), "right_ankle": (690, 860),
        })

    elif kind == "walking_right":
        return mirror(pose("walking_left"))

    elif kind == "running_left":
        p.update({
            "neck": (445, 290), "mid_hip": (525, 555),
            "left_shoulder": (360, 320), "right_shoulder": (530, 315),
            "left_elbow": (325, 430), "left_wrist": (275, 530),
            "right_elbow": (580, 380), "right_wrist": (675, 285),
            "left_hip": (470, 570), "right_hip": (580, 570),
            "left_knee": (395, 700), "left_ankle": (290, 800),
            "right_knee": (675, 690), "right_ankle": (790, 800),
        })

    elif kind == "running_right":
        return mirror(pose("running_left"))

    elif kind == "surprised":
        p["left_elbow"] = (380, 270)
        p["left_wrist"] = (310, 195)
        p["right_elbow"] = (644, 270)
        p["right_wrist"] = (714, 195)
        p["left_knee"] = (420, 720)
        p["left_ankle"] = (360, 840)
        p["right_knee"] = (610, 700)
        p["right_ankle"] = (700, 810)

    elif kind == "bending_forward":
        p.update({
            "neck": (570, 360), "mid_hip": (490, 560),
            "left_shoulder": (515, 390), "right_shoulder": (625, 390),
            "left_elbow": (455, 500), "left_wrist": (405, 650),
            "right_elbow": (640, 500), "right_wrist": (680, 650),
            "left_hip": (440, 575), "right_hip": (540, 575),
            "left_knee": (430, 735), "left_ankle": (405, 890),
            "right_knee": (555, 735), "right_ankle": (605, 890),
        })

    elif kind == "crouching":
        p.update({
            "neck": (525, 455), "mid_hip": (490, 640),
            "left_shoulder": (455, 470), "right_shoulder": (595, 470),
            "left_elbow": (405, 555), "left_wrist": (350, 680),
            "right_elbow": (610, 555), "right_wrist": (660, 680),
            "left_hip": (430, 650), "right_hip": (550, 650),
            "left_knee": (390, 740), "left_ankle": (310, 805),
            "right_knee": (595, 740), "right_ankle": (700, 805),
        })

    elif kind == "peeking":
        p.update({
            "neck": (595, 340), "mid_hip": (510, 565),
            "left_shoulder": (525, 365), "right_shoulder": (665, 365),
            "left_elbow": (455, 480), "left_wrist": (360, 580),
            "right_elbow": (700, 440), "right_wrist": (750, 520),
            "left_hip": (455, 585), "right_hip": (560, 585),
            "left_knee": (430, 735), "left_ankle": (405, 890),
            "right_knee": (570, 735), "right_ankle": (620, 890),
        })

    elif kind == "picking_object_left":
        p = pose("bending_forward")
        p["left_wrist"] = (305, 750)
        p["right_wrist"] = (500, 690)

    elif kind == "picking_object_right":
        return mirror(pose("picking_object_left"))

    elif kind == "holding_object_two_hands":
        p["left_elbow"] = (455, 420)
        p["left_wrist"] = (480, 500)
        p["right_elbow"] = (570, 420)
        p["right_wrist"] = (545, 500)

    elif kind == "holding_small_object_close":
        p["left_elbow"] = (455, 390)
        p["left_wrist"] = (490, 345)
        p["right_elbow"] = (570, 390)
        p["right_wrist"] = (535, 345)

    elif kind == "holding_key":
        p["left_elbow"] = (440, 385)
        p["left_wrist"] = (480, 330)
        p["right_elbow"] = (610, 440)
        p["right_wrist"] = (665, 560)

    elif kind == "reaching_left":
        p["left_elbow"] = (350, 380)
        p["left_wrist"] = (230, 420)

    elif kind == "reaching_right":
        return mirror(pose("reaching_left"))

    elif kind == "pushing_door_left":
        p["left_elbow"] = (350, 360)
        p["left_wrist"] = (215, 360)

    elif kind == "pushing_door_right":
        return mirror(pose("pushing_door_left"))

    elif kind == "looking_down":
        p["neck"] = (512, 330)

    return p


def draw_pose(points, out_path):
    img = Image.new("RGB", (SIZE, SIZE), BACKGROUND)
    draw = ImageDraw.Draw(img)

    for i, (a, b) in enumerate(LIMBS):
        draw.line(
            [points[a], points[b]],
            fill=LIMB_COLORS[i % len(LIMB_COLORS)],
            width=LINE_WIDTH,
            joint="curve",
        )

    for i, key in enumerate(points):
        x, y = points[key]
        color = LIMB_COLORS[i % len(LIMB_COLORS)]
        draw.ellipse(
            (x - POINT_RADIUS, y - POINT_RADIUS, x + POINT_RADIUS, y + POINT_RADIUS),
            fill=color,
        )

    img.save(out_path)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, kind in POSES.items():
        out_path = OUT_DIR / f"{name}.png"
        draw_pose(pose(kind), out_path)
        print(f"saved {out_path}")

    print(f"Done. Generated {len(POSES)} body-only OpenPose images in {OUT_DIR}")


if __name__ == "__main__":
    main()