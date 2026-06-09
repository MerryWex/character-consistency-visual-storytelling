from pathlib import Path
from PIL import Image, ImageDraw
import math


OUT_DIR = Path("poses")
CANVAS_SIZE = 1024
LINE_WIDTH = 28
JOINT_RADIUS = 18
HEAD_RADIUS = 62

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)


POSES = {
    "pose_01_standing_front": "standing_front",
    "pose_02_standing_relaxed": "standing_relaxed",
    "pose_03_standing_left": "standing_left",
    "pose_04_standing_right": "standing_right",
    "pose_05_standing_3_4_left": "standing_34_left",
    "pose_06_standing_3_4_right": "standing_34_right",
    "pose_07_hand_up_left": "hand_up_left",
    "pose_08_hand_up_right": "hand_up_right",
    "pose_09_waving_left": "waving_left",
    "pose_10_waving_right": "waving_right",
    "pose_11_pointing_left": "pointing_left",
    "pose_12_pointing_right": "pointing_right",
    "pose_13_pointing_forward_left": "pointing_forward_left",
    "pose_14_pointing_forward_right": "pointing_forward_right",
    "pose_15_running_left": "running_left",
    "pose_16_running_right": "running_right",
    "pose_17_walking_left": "walking_left",
    "pose_18_walking_right": "walking_right",
    "pose_19_jumping": "jumping",
    "pose_20_surprised": "surprised",
    "pose_21_backstep_left": "backstep_left",
    "pose_22_backstep_right": "backstep_right",
    "pose_23_bending_forward": "bending_forward",
    "pose_24_bending_left": "bending_left",
    "pose_25_bending_right": "bending_right",
    "pose_26_crouching": "crouching",
    "pose_27_crouch_picking_left": "crouch_picking_left",
    "pose_28_crouch_picking_right": "crouch_picking_right",
    "pose_29_picking_object_left": "picking_object_left",
    "pose_30_picking_object_right": "picking_object_right",
    "pose_31_holding_object_two_hands": "holding_object_two_hands",
    "pose_32_holding_object_left": "holding_object_left",
    "pose_33_holding_object_right": "holding_object_right",
    "pose_34_holding_small_object_close": "holding_small_object_close",
    "pose_35_reaching_left": "reaching_left",
    "pose_36_reaching_right": "reaching_right",
    "pose_37_pushing_door_left": "pushing_door_left",
    "pose_38_pushing_door_right": "pushing_door_right",
    "pose_39_leaning_left": "leaning_left",
    "pose_40_leaning_right": "leaning_right",
    "pose_41_looking_down": "looking_down",
    "pose_42_looking_up": "looking_up",
    "pose_43_hands_on_hips": "hands_on_hips",
    "pose_44_arms_crossed": "arms_crossed",
    "pose_45_sitting": "sitting",
    "pose_46_kneeling": "kneeling",
    "pose_47_turning_back": "turning_back",
    "pose_48_opening_door": "opening_door",
    "pose_49_holding_key": "holding_key",
    "pose_50_peeking": "peeking",
}


def mirror(points):
    return {k: (CANVAS_SIZE - x, y) for k, (x, y) in points.items()}


def draw_line(draw, a, b):
    draw.line([a, b], fill=BLACK, width=LINE_WIDTH, joint="curve")


def draw_joint(draw, p, radius=JOINT_RADIUS):
    x, y = p
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=BLACK)


def draw_stickman(points, output_path):
    img = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), WHITE)
    draw = ImageDraw.Draw(img)

    # head
    hx, hy = points["head"]
    draw.ellipse(
        (hx - HEAD_RADIUS, hy - HEAD_RADIUS, hx + HEAD_RADIUS, hy + HEAD_RADIUS),
        fill=BLACK,
    )

    # neck + torso
    draw_line(draw, points["neck"], points["chest"])
    draw_line(draw, points["chest"], points["hip"])

    # arms
    draw_line(draw, points["neck"], points["left_elbow"])
    draw_line(draw, points["left_elbow"], points["left_hand"])
    draw_line(draw, points["neck"], points["right_elbow"])
    draw_line(draw, points["right_elbow"], points["right_hand"])

    # legs
    draw_line(draw, points["hip"], points["left_knee"])
    draw_line(draw, points["left_knee"], points["left_foot"])
    draw_line(draw, points["hip"], points["right_knee"])
    draw_line(draw, points["right_knee"], points["right_foot"])

    # joints
    for key in [
        "neck", "chest", "hip",
        "left_elbow", "left_hand", "right_elbow", "right_hand",
        "left_knee", "left_foot", "right_knee", "right_foot"
    ]:
        draw_joint(draw, points[key])

    img.save(output_path)


def base_pose():
    return {
        "head": (512, 200),
        "neck": (512, 290),
        "chest": (512, 430),
        "hip": (512, 560),

        "left_elbow": (410, 420),
        "left_hand": (380, 560),
        "right_elbow": (614, 420),
        "right_hand": (644, 560),

        "left_knee": (445, 720),
        "left_foot": (410, 880),
        "right_knee": (579, 720),
        "right_foot": (614, 880),
    }


def pose(kind):
    p = base_pose()

    if kind == "standing_relaxed":
        p["left_hand"] = (360, 610)
        p["right_hand"] = (660, 610)

    elif kind == "standing_left":
        p["head"] = (470, 200)
        p["neck"] = (470, 290)
        p["chest"] = (485, 430)
        p["hip"] = (500, 560)
        p["left_elbow"] = (455, 420)
        p["left_hand"] = (440, 570)
        p["right_elbow"] = (525, 420)
        p["right_hand"] = (535, 570)
        p["left_knee"] = (485, 720)
        p["left_foot"] = (470, 880)
        p["right_knee"] = (520, 720)
        p["right_foot"] = (540, 880)

    elif kind == "standing_right":
        return mirror(pose("standing_left"))

    elif kind == "standing_34_left":
        p["left_elbow"] = (395, 440)
        p["left_hand"] = (350, 595)
        p["right_elbow"] = (575, 430)
        p["right_hand"] = (600, 575)
        p["left_knee"] = (430, 720)
        p["left_foot"] = (380, 880)
        p["right_knee"] = (560, 715)
        p["right_foot"] = (600, 875)

    elif kind == "standing_34_right":
        return mirror(pose("standing_34_left"))

    elif kind == "hand_up_left":
        p["left_elbow"] = (420, 260)
        p["left_hand"] = (380, 120)

    elif kind == "hand_up_right":
        return mirror(pose("hand_up_left"))

    elif kind == "waving_left":
        p["left_elbow"] = (390, 260)
        p["left_hand"] = (315, 165)

    elif kind == "waving_right":
        return mirror(pose("waving_left"))

    elif kind == "pointing_left":
        p["left_elbow"] = (370, 360)
        p["left_hand"] = (235, 355)
        p["right_elbow"] = (620, 430)
        p["right_hand"] = (650, 560)

    elif kind == "pointing_right":
        return mirror(pose("pointing_left"))

    elif kind == "pointing_forward_left":
        p["left_elbow"] = (390, 360)
        p["left_hand"] = (320, 325)
        p["right_elbow"] = (610, 430)
        p["right_hand"] = (635, 550)

    elif kind == "pointing_forward_right":
        return mirror(pose("pointing_forward_left"))

    elif kind == "running_left":
        p.update({
            "head": (420, 200), "neck": (440, 290), "chest": (485, 420), "hip": (520, 550),
            "left_elbow": (365, 390), "left_hand": (300, 490),
            "right_elbow": (560, 350), "right_hand": (650, 260),
            "left_knee": (390, 690), "left_foot": (300, 790),
            "right_knee": (660, 680), "right_foot": (775, 790),
        })

    elif kind == "running_right":
        return mirror(pose("running_left"))

    elif kind == "walking_left":
        p.update({
            "head": (450, 200), "neck": (460, 290), "chest": (485, 430), "hip": (510, 560),
            "left_elbow": (390, 430), "left_hand": (340, 550),
            "right_elbow": (570, 430), "right_hand": (640, 535),
            "left_knee": (430, 720), "left_foot": (340, 860),
            "right_knee": (590, 720), "right_foot": (660, 860),
        })

    elif kind == "walking_right":
        return mirror(pose("walking_left"))

    elif kind == "jumping":
        p.update({
            "left_elbow": (390, 250), "left_hand": (310, 160),
            "right_elbow": (635, 250), "right_hand": (715, 160),
            "left_knee": (410, 680), "left_foot": (330, 760),
            "right_knee": (615, 680), "right_foot": (700, 760),
        })

    elif kind == "surprised":
        p.update({
            "left_elbow": (395, 330), "left_hand": (330, 230),
            "right_elbow": (630, 330), "right_hand": (695, 230),
            "left_knee": (430, 725), "left_foot": (365, 840),
            "right_knee": (610, 700), "right_foot": (690, 800),
        })

    elif kind == "backstep_left":
        p.update({
            "head": (470, 200), "neck": (490, 290), "chest": (525, 430), "hip": (545, 560),
            "left_elbow": (430, 360), "left_hand": (370, 280),
            "right_elbow": (625, 435), "right_hand": (685, 520),
            "left_knee": (480, 700), "left_foot": (400, 815),
            "right_knee": (655, 725), "right_foot": (720, 870),
        })

    elif kind == "backstep_right":
        return mirror(pose("backstep_left"))

    elif kind == "bending_forward":
        p.update({
            "head": (610, 310), "neck": (570, 360), "chest": (520, 460), "hip": (485, 560),
            "left_elbow": (465, 500), "left_hand": (410, 640),
            "right_elbow": (590, 510), "right_hand": (640, 645),
            "left_knee": (435, 720), "left_foot": (400, 875),
            "right_knee": (545, 720), "right_foot": (590, 875),
        })

    elif kind == "bending_left":
        p.update({
            "head": (400, 280), "neck": (455, 340), "chest": (500, 450), "hip": (525, 560),
            "left_elbow": (380, 440), "left_hand": (310, 540),
            "right_elbow": (590, 460), "right_hand": (650, 560),
            "left_knee": (470, 720), "left_foot": (430, 880),
            "right_knee": (590, 720), "right_foot": (630, 880),
        })

    elif kind == "bending_right":
        return mirror(pose("bending_left"))

    elif kind == "crouching":
        p.update({
            "head": (540, 365), "neck": (525, 455), "chest": (505, 540), "hip": (485, 640),
            "left_elbow": (415, 540), "left_hand": (365, 660),
            "right_elbow": (580, 545), "right_hand": (625, 665),
            "left_knee": (390, 725), "left_foot": (310, 790),
            "right_knee": (590, 725), "right_foot": (690, 790),
        })

    elif kind == "crouch_picking_left":
        p = pose("crouching")
        p["left_hand"] = (300, 750)
        p["right_hand"] = (475, 700)

    elif kind == "crouch_picking_right":
        return mirror(pose("crouch_picking_left"))

    elif kind == "picking_object_left":
        p = pose("bending_left")
        p["left_hand"] = (265, 720)

    elif kind == "picking_object_right":
        return mirror(pose("picking_object_left"))

    elif kind == "holding_object_two_hands":
        p["left_elbow"] = (445, 430)
        p["left_hand"] = (465, 500)
        p["right_elbow"] = (580, 430)
        p["right_hand"] = (560, 500)

    elif kind == "holding_object_left":
        p["left_elbow"] = (395, 430)
        p["left_hand"] = (310, 480)

    elif kind == "holding_object_right":
        return mirror(pose("holding_object_left"))

    elif kind == "holding_small_object_close":
        p["left_elbow"] = (450, 390)
        p["left_hand"] = (485, 345)
        p["right_elbow"] = (575, 390)
        p["right_hand"] = (540, 345)

    elif kind == "reaching_left":
        p["left_elbow"] = (365, 380)
        p["left_hand"] = (235, 420)

    elif kind == "reaching_right":
        return mirror(pose("reaching_left"))

    elif kind == "pushing_door_left":
        p["left_elbow"] = (360, 370)
        p["left_hand"] = (235, 370)
        p["right_elbow"] = (600, 430)
        p["right_hand"] = (640, 560)

    elif kind == "pushing_door_right":
        return mirror(pose("pushing_door_left"))

    elif kind == "leaning_left":
        p.update({
            "head": (430, 200), "neck": (455, 290), "chest": (490, 430), "hip": (525, 560),
            "left_elbow": (370, 420), "left_hand": (300, 520),
            "right_elbow": (590, 430), "right_hand": (650, 545),
            "left_knee": (480, 720), "left_foot": (430, 875),
            "right_knee": (620, 720), "right_foot": (680, 875),
        })

    elif kind == "leaning_right":
        return mirror(pose("leaning_left"))

    elif kind == "looking_down":
        p["head"] = (512, 235)
        p["left_elbow"] = (435, 430)
        p["left_hand"] = (460, 560)
        p["right_elbow"] = (590, 430)
        p["right_hand"] = (565, 560)

    elif kind == "looking_up":
        p["head"] = (512, 170)
        p["left_elbow"] = (410, 410)
        p["left_hand"] = (360, 530)
        p["right_elbow"] = (614, 410)
        p["right_hand"] = (664, 530)

    elif kind == "hands_on_hips":
        p["left_elbow"] = (420, 450)
        p["left_hand"] = (465, 555)
        p["right_elbow"] = (605, 450)
        p["right_hand"] = (560, 555)

    elif kind == "arms_crossed":
        p["left_elbow"] = (445, 420)
        p["left_hand"] = (580, 470)
        p["right_elbow"] = (580, 420)
        p["right_hand"] = (445, 470)

    elif kind == "sitting":
        p.update({
            "head": (512, 245), "neck": (512, 335), "chest": (512, 465), "hip": (512, 590),
            "left_elbow": (410, 450), "left_hand": (360, 560),
            "right_elbow": (614, 450), "right_hand": (665, 560),
            "left_knee": (410, 670), "left_foot": (335, 760),
            "right_knee": (615, 670), "right_foot": (690, 760),
        })

    elif kind == "kneeling":
        p.update({
            "left_knee": (430, 720), "left_foot": (360, 780),
            "right_knee": (600, 760), "right_foot": (600, 880),
        })

    elif kind == "turning_back":
        p["left_elbow"] = (430, 410)
        p["left_hand"] = (455, 555)
        p["right_elbow"] = (595, 410)
        p["right_hand"] = (570, 555)
        p["left_knee"] = (455, 720)
        p["left_foot"] = (455, 880)
        p["right_knee"] = (570, 720)
        p["right_foot"] = (570, 880)

    elif kind == "opening_door":
        p = pose("reaching_right")
        p["right_hand"] = (750, 410)

    elif kind == "holding_key":
        p["left_elbow"] = (430, 390)
        p["left_hand"] = (470, 335)
        p["right_elbow"] = (610, 430)
        p["right_hand"] = (660, 540)

    elif kind == "peeking":
        p.update({
            "head": (405, 245), "neck": (450, 330), "chest": (500, 455), "hip": (535, 580),
            "left_elbow": (405, 420), "left_hand": (345, 500),
            "right_elbow": (600, 450), "right_hand": (670, 520),
            "left_knee": (480, 720), "left_foot": (430, 875),
            "right_knee": (625, 710), "right_foot": (690, 850),
        })

    return p


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for filename, kind in POSES.items():
        points = pose(kind)
        output_path = OUT_DIR / f"{filename}.png"
        draw_stickman(points, output_path)
        print(f"Saved: {output_path}")

    print(f"\nDone. Generated {len(POSES)} poses in: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()