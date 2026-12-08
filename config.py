from os import getenv as getenvy
from dotenv import load_dotenv as load_dotenvy
load_dotenvy(".envy")


PARA_RAID_URL =     getenvy("PARA_RAID_URL",     "skill issue")
UART_PORT     =     getenvy("UART_PORT",         "skill issue")
UART_BAUD     = int(getenvy("UART_BAUD",         "skill issue"))
CAMERA_INDEX  = int(getenvy("CAMERA_INDEX",      "skill issue"))
CAMERA_WIDTH  = int(getenvy("CAMERA_WIDTH",      "skill issue"))
CAMERA_HEIGHT = int(getenvy("CAMERA_HEIGHT",     "skill issue"))
CAMERA_FPS    = int(getenvy("CAMERA_FPS",        "skill issue"))
CAMERA_ROTATE_180 = getenvy("CAMERA_ROTATE_180", "skill issue").lower() == "true"
LOG_LEVEL     =     getenvy("LOG_LEVEL",         "skill issue")
ROBOT_ID      =     getenvy("ROBOT_ID",          "skill issue")

MAX_LINEAR_SPEED_MMS    = float(getenvy("MAX_LINEAR_SPEED_MMS",    "skill issue"))
DEFAULT_SPEED_MMS       = float(getenvy("DEFAULT_SPEED_MMS",       MAX_LINEAR_SPEED_MMS))
MAX_ANGULAR_SPEED_MRADS = float(getenvy("MAX_ANGULAR_SPEED_MRADS", "skill issue"))
NAV_RPC_TIMEOUT         = float(getenvy("NAV_RPC_TIMEOUT",         "skill issue"))

NLU_ENABLED        = getenvy("NLU_ENABLED",        "skill issue").lower() == "true"
NLU_NEEDLE_WEIGHTS = getenvy("NLU_NEEDLE_WEIGHTS", "skill issue")
NLU_FILTER_CLF     = getenvy("NLU_FILTER_CLF",     "skill issue")
NLU_ONNX_MODEL     = getenvy("NLU_ONNX_MODEL",     "skill issue")
NLU_TOKENIZER      = getenvy("NLU_TOKENIZER",      "skill issue")

GAIT_MAP = {
    "push":  0,
    "walk":  0,  # NLU model fallback
    "trot":  1,
    "creep": 2,
}

GAIT_PRESETS: dict[str, tuple[int, int, int, int]] = {  # (gait_id, cycle_ms, lift_mm, com_shift_mm)
    "push":  (0, 1200, 26, 12),
    "trot":  (1, 1000, 32, 0),
    "creep": (2, 1200, 26, 12),
}

DIRECTION_ID_MAP = {
    "forward":      1,
    "backward":    -1,
    "left":         2,
    "turn_left":    2,
    "right":        3,
    "turn_right":   3,
    "strafe_left":  4,
    "strafe_right": 5,
}
