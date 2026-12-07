import streamlit as st
import cv2
import numpy as np
from PIL import Image
import pandas as pd
import hashlib
import csv
from pathlib import Path
from datetime import datetime

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Maluz Signal Engine V3",
    layout="wide"
)

# ============================================================
# PASSWORD PROTECTION
# ============================================================

# Password used for the current protected version.
# Change this value before deploying if you want a different password.
PASSWORD_HASH = "73e5f1c0605c49650e419c6486a26c31721235175b285331b8ea32bf12cd6677"

def check_password(password):
    """Check the entered password against the stored SHA-256 hash."""
    entered_hash = hashlib.sha256(
        password.encode("utf-8")
    ).hexdigest()

    return entered_hash == PASSWORD_HASH

def require_password():

    # Already authenticated during this browser session
    if st.session_state.get("authenticated", False):
        return True

    st.title("🔒 Maluz Signal Engine")
    st.caption(
        "This application is protected. "
        "Enter the password to continue."
    )

    password = st.text_input(
        "Password",
        type="password",
        key="login_password"
    )

    if st.button(
        "🔓 Unlock",
        type="primary"
    ):

        if check_password(password):

            st.session_state["authenticated"] = True
            st.rerun()

        else:

            st.error(
                "Incorrect password."
            )

    return False


if not require_password():
    st.stop()


# ------------------------------------------------------------
# LOGOUT
# ------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🔐 Access")
    if st.button("Log out"):
        st.session_state["authenticated"] = False
        st.session_state.pop("login_password", None)
        st.rerun()

st.title("🔹 Maluz Signal Engine V3")
st.caption(
    "Vision Diagnostic • Candle Geometry • OHLC Reconstruction "
    "• Structural Validation • Hybrid Market Intelligence"
)

# ============================================================
# TOP TRADE SETUP / SIGNAL DISPLAY
# ============================================================
# The diagnostic is calculated later, after the chart and
# structure engine have run, but rendered here so it appears
# at the top of the application.
trade_setup_placeholder = st.empty()


# ============================================================
# CONFIGURATION
# ============================================================

MIN_COMPONENT_AREA = 8
MIN_COMPONENT_WIDTH = 1
MIN_COMPONENT_HEIGHT = 4

MIN_CANDLE_WIDTH = 2
MAX_CANDLE_WIDTH = 35
MIN_CANDLE_HEIGHT = 7

# Detection stage should be permissive.
MIN_CONFIDENCE_ACCEPT = 35

# ============================================================
# MISSING-CANDLE DETECTION
# ============================================================

# Gaps below this are considered normal.
SUSPICIOUS_GAP_RATIO = 1.35

# A candidate must be reasonably close to TWO normal
# candle intervals to represent one missing candle.
MISSING_TARGET_RATIO = 2.00

# Allowed deviation around the 2x target.
MISSING_RATIO_TOLERANCE = 0.22

# Maximum ratio we will still consider for ONE missing candle.
MAX_MISSING_RATIO = 2.35

# Neighboring spacing must remain close to the local baseline.
LOCAL_SPACING_TOLERANCE = 0.20

# Candle widths on both sides of a suspected gap should
# be reasonably similar.
MISSING_WIDTH_TOLERANCE = 0.35

# Minimum final confidence required before drawing
# a yellow missing-candle marker.
MIN_MISSING_CONFIDENCE = 78.0

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    return np.array(image)


def crop_chart(image, left, right, top, bottom):

    h, w = image.shape[:2]

    left = max(0, min(left, w - 1))
    right = max(left + 1, min(right, w))

    top = max(0, min(top, h - 1))
    bottom = max(top + 1, min(bottom, h))

    return image[top:bottom, left:right]


def clamp_score(value):
    return max(0.0, min(100.0, float(value)))


def score_from_distance(value, target, tolerance):

    if target <= 0:
        return 100.0

    deviation = abs(value - target) / target

    score = 100.0 - (
        deviation / max(tolerance, 0.01) * 100.0
    )

    return clamp_score(score)


# ============================================================
# COLOR MASKS
# ============================================================

def create_color_masks(image):

    """
    Detect strong Pocket Option style candle colours.

    HSV is used because it separates hue from brightness
    better than raw RGB.
    """

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    )

    # --------------------------------------------------------
    # GREEN
    # --------------------------------------------------------

    green_lower = np.array(
        [35, 80, 50]
    )

    green_upper = np.array(
        [95, 255, 255]
    )

    green_mask = cv2.inRange(
        hsv,
        green_lower,
        green_upper
    )

    # --------------------------------------------------------
    # RED
    # --------------------------------------------------------

    red_lower1 = np.array(
        [0, 80, 50]
    )

    red_upper1 = np.array(
        [12, 255, 255]
    )

    red_lower2 = np.array(
        [165, 80, 50]
    )

    red_upper2 = np.array(
        [180, 255, 255]
    )

    red_mask1 = cv2.inRange(
        hsv,
        red_lower1,
        red_upper1
    )

    red_mask2 = cv2.inRange(
        hsv,
        red_lower2,
        red_upper2
    )

    red_mask = cv2.bitwise_or(
        red_mask1,
        red_mask2
    )

    # ------------------------------------------------------------
    # CLEAN / RECONNECT CANDLE COLOUR STRUCTURES
    # ------------------------------------------------------------
    
    kernel = np.ones((2, 2), np.uint8)
    
    # IMPORTANT:
    # Do NOT use MORPH_OPEN here.
    # Opening can destroy thin candle wicks and narrow bodies.
    
    green_mask = cv2.morphologyEx(
        green_mask,
        cv2.MORPH_CLOSE,
        kernel
    )
    
    red_mask = cv2.morphologyEx(
        red_mask,
        cv2.MORPH_CLOSE,
        kernel
    )
    
    # Small dilation helps reconnect anti-aliased candle edges
    # without aggressively expanding the candles.
    small_kernel = np.ones((2, 1), np.uint8)
    
    green_mask = cv2.dilate(
        green_mask,
        small_kernel,
        iterations=1
    )
    
    red_mask = cv2.dilate(
        red_mask,
        small_kernel,
        iterations=1
    )
    
    return green_mask, red_mask


# ============================================================
# COMPONENT DETECTION
# ============================================================

def find_components(mask, color_name):

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    components = []

    for i in range(1, num_labels):

        x = int(
            stats[i, cv2.CC_STAT_LEFT]
        )

        y = int(
            stats[i, cv2.CC_STAT_TOP]
        )

        w = int(
            stats[i, cv2.CC_STAT_WIDTH]
        )

        h = int(
            stats[i, cv2.CC_STAT_HEIGHT]
        )

        area = int(
            stats[i, cv2.CC_STAT_AREA]
        )

        if area < MIN_COMPONENT_AREA:
            continue

        if w < MIN_COMPONENT_WIDTH:
            continue

        if h < MIN_COMPONENT_HEIGHT:
            continue

        components.append({
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "area": area,
            "color": color_name
        })

    return components

# ============================================================
# COMPONENT GROUPING
# ============================================================

def group_components(components, x_tolerance=7):
    """
    Group colour components that belong to the same candle.

    Components are grouped primarily by X-centre.
    The grouping is deliberately permissive because a candle
    may have separate body and wick components.
    """

    if not components:
        return []

    components = sorted(
        components,
        key=lambda c: c["x"] + c["width"] / 2
    )

    groups = []

    for component in components:

        center_x = (
            component["x"]
            + component["width"] / 2
        )

        best_group = None
        best_distance = float("inf")

        for group in groups:

            group_center = np.mean([
                c["x"] + c["width"] / 2
                for c in group
            ])

            distance = abs(
                center_x - group_center
            )

            if distance <= x_tolerance and distance < best_distance:
                best_group = group
                best_distance = distance

        if best_group is not None:

            best_group.append(component)

        else:

            groups.append([component])

    return groups

# ============================================================
# BASIC CANDLE RECONSTRUCTION
# ============================================================

def reconstruct_candle(group):

    if not group:
        return None

    # --------------------------------------------------------
    # Overall bounding geometry
    # --------------------------------------------------------

    left = min(
        c["x"]
        for c in group
    )

    right = max(
        c["x"] + c["width"]
        for c in group
    )

    top = min(
        c["y"]
        for c in group
    )

    bottom = max(
        c["y"] + c["height"]
        for c in group
    )

    width = right - left
    height = bottom - top

    if width <= 0 or height <= 0:
        return None

    # --------------------------------------------------------
    # Dominant colour
    # --------------------------------------------------------

    green_area = sum(
        c["area"]
        for c in group
        if c["color"] == "GREEN"
    )

    red_area = sum(
        c["area"]
        for c in group
        if c["color"] == "RED"
    )

    total_color_area = (
        green_area + red_area
    )

    if green_area >= red_area:
        color = "GREEN"
        dominant_area = green_area
    else:
        color = "RED"
        dominant_area = red_area

    # --------------------------------------------------------
    # Colour purity
    # --------------------------------------------------------

    if total_color_area > 0:

        color_purity = (
            dominant_area
            / total_color_area
        )

    else:

        color_purity = 0.0

    color_score = clamp_score(
        color_purity * 100
    )

    # --------------------------------------------------------
    # Likely candle body
    # --------------------------------------------------------

    body_candidates = sorted(
        group,
        key=lambda c: c["area"],
        reverse=True
    )

    body = body_candidates[0]

    body_top = body["y"]

    body_bottom = (
        body["y"]
        + body["height"]
    )

    body_height = max(
        1,
        body_bottom - body_top
    )

    # --------------------------------------------------------
    # Wick estimation
    # --------------------------------------------------------

    upper_wick = max(
        0,
        body_top - top
    )

    lower_wick = max(
        0,
        bottom - body_bottom
    )

    # --------------------------------------------------------
    # OHLC in PIXEL coordinates
    #
    # IMPORTANT:
    # These are NOT actual market prices.
    # --------------------------------------------------------

    high = top
    low = bottom

    if color == "GREEN":

        open_price = body_bottom
        close_price = body_top

    else:

        open_price = body_top
        close_price = body_bottom

    # --------------------------------------------------------
    # Geometry ratios
    # --------------------------------------------------------

    body_ratio = (
        body_height
        / max(height, 1)
    )

    aspect_ratio = (
        height
        / max(width, 1)
    )

    wick_ratio = (
        (upper_wick + lower_wick)
        / max(height, 1)
    )

    # --------------------------------------------------------
    # Initial geometry score
    # --------------------------------------------------------

    geometry_score = 100.0

    # Width
    if width < 3:

        geometry_score -= 35

    elif width > 20:

        geometry_score -= min(
            35,
            (width - 20) * 3
        )

    # Height
    if height < 10:

        geometry_score -= 35

    elif height < 14:

        geometry_score -= 10

    # Aspect ratio
    if aspect_ratio < 1.2:

        geometry_score -= 30

    elif aspect_ratio < 1.8:

        geometry_score -= 10

    # Body ratio
    if body_ratio < 0.03:

        geometry_score -= 25

    elif body_ratio < 0.06:

        geometry_score -= 10

    # Extremely dominant wick structure
    if wick_ratio > 0.90:

        geometry_score -= 15

    geometry_score = clamp_score(
        geometry_score
    )

    # --------------------------------------------------------
    # Group support score
    # --------------------------------------------------------

    component_count = len(group)

    if component_count >= 3:

        detection_score = 100.0

    elif component_count == 2:

        detection_score = 92.0

    else:

        detection_score = 82.0

    # --------------------------------------------------------
    # Return reconstructed candle
    # --------------------------------------------------------

    return {

        "x": left,
        "y": top,

        "width": width,
        "height": height,

        "color": color,

        "open": open_price,
        "high": high,
        "low": low,
        "close": close_price,

        "body_height": body_height,

        "upper_wick": upper_wick,
        "lower_wick": lower_wick,

        "body_ratio": round(
            body_ratio,
            3
        ),

        "wick_ratio": round(
            wick_ratio,
            3
        ),

        "aspect_ratio": round(
            aspect_ratio,
            3
        ),

        "color_confidence": round(
            color_score,
            1
        ),

        "geometry_score": round(
            geometry_score,
            1
        ),

        "detection_score": round(
            detection_score,
            1
        ),

        "structure_score": 0.0,

        "confidence": 0.0,

        "validation": "Pending"
    }


# ============================================================
# STRUCTURAL SCORING
# ============================================================

def apply_structural_scores(candles):

    """
    Compare each candle against its neighbours.

    This is deliberately relative rather than using a single
    fixed candle size, because screenshots can be scaled.
    """

    if not candles:
        return candles

    widths = np.array([
        c["width"]
        for c in candles
    ], dtype=float)

    heights = np.array([
        c["height"]
        for c in candles
    ], dtype=float)

    # Robust medians
    median_width = np.median(
        widths
    )

    median_height = np.median(
        heights
    )

    for i, candle in enumerate(
        candles
    ):

        width_score = score_from_distance(
            candle["width"],
            median_width,
            0.75
        )

        height_score = score_from_distance(
            candle["height"],
            median_height,
            1.00
        )

        # ----------------------------------------------------
        # Neighbour spacing score
        # ----------------------------------------------------

        spacing_values = []

        if i > 0:

            previous_center = (
                candles[i - 1]["x"]
                + candles[i - 1]["width"] / 2
            )

            current_center = (
                candle["x"]
                + candle["width"] / 2
            )

            spacing_values.append(
                current_center
                - previous_center
            )

        if i < len(candles) - 1:

            current_center = (
                candle["x"]
                + candle["width"] / 2
            )

            next_center = (
                candles[i + 1]["x"]
                + candles[i + 1]["width"] / 2
            )

            spacing_values.append(
                next_center
                - current_center
            )

        if spacing_values:

            local_spacing = np.median(
                spacing_values
            )

            all_centers = np.array([
                c["x"] + c["width"] / 2
                for c in candles
            ])

            all_spacing = np.diff(
                all_centers
            )

            global_spacing = np.median(
                all_spacing
            )

            spacing_score = score_from_distance(
                local_spacing,
                global_spacing,
                0.75
            )

        else:

            spacing_score = 80.0

        # ----------------------------------------------------
        # Combine structure
        # ----------------------------------------------------

        structure_score = (
            width_score * 0.35
            + height_score * 0.35
            + spacing_score * 0.30
        )

        candle["structure_score"] = round(
            clamp_score(structure_score),
            1
        )

        # ----------------------------------------------------
        # Final weighted confidence
        #
        # Geometry  = 40%
        # Colour    = 25%
        # Structure = 25%
        # Detection = 10%
        # ----------------------------------------------------

        final_confidence = (
            candle["geometry_score"] * 0.40
            + candle["color_confidence"] * 0.25
            + candle["structure_score"] * 0.25
            + candle["detection_score"] * 0.10
        )

        candle["confidence"] = round(
            clamp_score(final_confidence),
            1
        )

    return candles


# ============================================================
# VALIDATION
# ============================================================

def validate_candle(candle):

    if candle is None:
        return False

    if candle["width"] < MIN_CANDLE_WIDTH:
        return False

    if candle["height"] < MIN_CANDLE_HEIGHT:
        return False

    if candle["width"] > MAX_CANDLE_WIDTH:
        return False

    if candle["confidence"] < MIN_CONFIDENCE_ACCEPT:
        return False

    return True

# ============================================================
# DETECT CANDLES
# ============================================================

def detect_candles(image):

    green_mask, red_mask = create_color_masks(image)

    green_components = find_components(
        green_mask,
        "GREEN"
    )

    red_components = find_components(
        red_mask,
        "RED"
    )

    all_components = (
        green_components +
        red_components
    )

    groups = group_components(
        all_components,
        x_tolerance=7
    )

    candidates = []

    for group in groups:

        candle = reconstruct_candle(group)

        if candle is None:
            continue

        candidates.append(candle)

    # --------------------------------------------------------
    # SORT BY X POSITION
    # --------------------------------------------------------

    candidates = sorted(
        candidates,
        key=lambda c: c["x"]
    )

    # --------------------------------------------------------
    # STRUCTURAL SCORING
    # --------------------------------------------------------

    candidates = apply_structural_scores(
        candidates
    )

    # --------------------------------------------------------
    # DO NOT DELETE WEAK CANDIDATES
    # --------------------------------------------------------

    accepted = []

    for candle in candidates:

        if validate_candle(candle):

            candle["validation"] = "Accepted"

        else:

            candle["validation"] = "Review"

        accepted.append(candle)

    return (
        accepted,
        green_mask,
        red_mask,
        all_components,
        candidates
    )

# ============================================================
# ROBUST MISSING-CANDLE ANALYSIS
# ============================================================

def analyze_spacing(candles):

    if len(candles) < 3:

        return {
            "median": None,
            "minimum": None,
            "maximum": None,
            "rows": [],
            "possible_missing": []
        }

    # --------------------------------------------------------
    # Candle centres
    # --------------------------------------------------------

    centers = np.array([
        c["x"] + c["width"] / 2
        for c in candles
    ], dtype=float)

    spacing = np.diff(centers)

    # --------------------------------------------------------
    # Robust global baseline
    #
    # Median is resistant to a few abnormal gaps.
    # --------------------------------------------------------

    baseline = float(np.median(spacing))

    minimum = float(np.min(spacing))
    maximum = float(np.max(spacing))

    rows = []
    possible_missing = []

    # --------------------------------------------------------
    # Analyse every gap
    # --------------------------------------------------------

    for i, gap in enumerate(spacing):

        if baseline <= 0:
            continue

        ratio = float(gap / baseline)

        status = "Normal"
        status_score = 100.0

        # ====================================================
        # NORMAL GAP
        # ====================================================

        if ratio < SUSPICIOUS_GAP_RATIO:

            status = "Normal"
            status_score = 100.0

        # ====================================================
        # SUSPICIOUS BUT NOT MISSING
        # ====================================================

        elif ratio < MISSING_TARGET_RATIO - MISSING_RATIO_TOLERANCE:

            status = "Suspicious Gap"
            status_score = 55.0

        # ====================================================
        # POSSIBLE MISSING CANDLE
        # ====================================================

        else:

            # ------------------------------------------------
            # We need a candle on both sides.
            #
            # This prevents the first/last candle from
            # generating unreliable missing-candle claims.
            # ------------------------------------------------

            has_left = i > 0
            has_right = i < len(spacing) - 1

            if not (has_left and has_right):

                status = "Edge Gap"
                status_score = 40.0

            else:

                previous_gap = float(spacing[i - 1])
                next_gap = float(spacing[i + 1])

                # ------------------------------------------------
                # Local baseline
                #
                # Rather than trusting the entire chart,
                # estimate normal spacing from the immediate
                # neighbors.
                # ------------------------------------------------

                local_baseline = float(
                    np.median([
                        previous_gap,
                        next_gap
                    ])
                )

                if local_baseline <= 0:

                    status = "Unreliable Gap"
                    status_score = 40.0

                else:

                    previous_ratio = (
                        previous_gap / local_baseline
                    )

                    next_ratio = (
                        next_gap / local_baseline
                    )

                    # ------------------------------------------------
                    # Neighbor spacing scores
                    # ------------------------------------------------

                    left_spacing_score = clamp_score(
                        100.0
                        - (
                            abs(previous_ratio - 1.0)
                            / LOCAL_SPACING_TOLERANCE
                            * 100.0
                        )
                    )

                    right_spacing_score = clamp_score(
                        100.0
                        - (
                            abs(next_ratio - 1.0)
                            / LOCAL_SPACING_TOLERANCE
                            * 100.0
                        )
                    )

                    neighbor_score = (
                        left_spacing_score
                        + right_spacing_score
                    ) / 2.0

                    # ------------------------------------------------
                    # Gap-to-2x score
                    #
                    # Perfect missing candle:
                    #
                    # normal gap
                    #      +
                    # missing candle interval
                    #
                    # therefore approximately 2x.
                    # ------------------------------------------------

                    gap_deviation = abs(
                        ratio - MISSING_TARGET_RATIO
                    )

                    gap_score = clamp_score(
                        100.0
                        - (
                            gap_deviation
                            / MISSING_RATIO_TOLERANCE
                            * 100.0
                        )
                    )

                    # ------------------------------------------------
                    # Width consistency
                    # ------------------------------------------------

                    left_candle = candles[i]
                    right_candle = candles[i + 1]

                    left_width = float(
                        left_candle["width"]
                    )

                    right_width = float(
                        right_candle["width"]
                    )

                    average_width = (
                        left_width + right_width
                    ) / 2.0

                    if average_width > 0:

                        width_difference = (
                            abs(
                                left_width
                                - right_width
                            )
                            / average_width
                        )

                        width_score = clamp_score(
                            100.0
                            - (
                                width_difference
                                / MISSING_WIDTH_TOLERANCE
                                * 100.0
                            )
                        )

                    else:

                        width_score = 0.0

                    # ------------------------------------------------
                    # Final missing-candle confidence
                    #
                    # Gap alignment       = 45%
                    # Neighbor spacing    = 35%
                    # Width consistency   = 20%
                    # ------------------------------------------------

                    missing_confidence = (
                        gap_score * 0.45
                        + neighbor_score * 0.35
                        + width_score * 0.20
                    )

                    missing_confidence = round(
                        clamp_score(
                            missing_confidence
                        ),
                        1
                    )

                    # ------------------------------------------------
                    # Decision
                    # ------------------------------------------------

                    if (
                        MISSING_TARGET_RATIO
                        - MISSING_RATIO_TOLERANCE
                        <= ratio
                        <=
                        MISSING_TARGET_RATIO
                        + MISSING_RATIO_TOLERANCE
                        and
                        missing_confidence
                        >= MIN_MISSING_CONFIDENCE
                    ):

                        status = (
                            "Possible Missing Candle"
                        )

                        status_score = (
                            missing_confidence
                        )

                        # --------------------------------------------
                        # Estimated position of missing candle
                        # --------------------------------------------

                        estimated_x = (
                            centers[i]
                            + local_baseline
                        )

                        possible_missing.append({

                            "from": i + 1,

                            "to": i + 2,

                            "spacing": round(
                                float(gap),
                                2
                            ),

                            "baseline": round(
                                float(local_baseline),
                                2
                            ),

                            "ratio": round(
                                float(ratio),
                                2
                            ),

                            "gap_score": round(
                                float(gap_score),
                                1
                            ),

                            "neighbor_score": round(
                                float(neighbor_score),
                                1
                            ),

                            "width_score": round(
                                float(width_score),
                                1
                            ),

                            "confidence": round(
                                float(missing_confidence),
                                1
                            ),

                            "estimated_x": round(
                                float(estimated_x),
                                1
                            )
                        })

                    else:

                        # --------------------------------------------
                        # It may be a large gap, but not enough
                        # evidence to call it missing.
                        # --------------------------------------------

                        if ratio <= MAX_MISSING_RATIO:

                            status = (
                                "Suspicious Gap"
                            )

                        else:

                            status = (
                                "Large / Unreliable Gap"
                            )

                        status_score = round(
                            missing_confidence,
                            1
                        )

        # ----------------------------------------------------
        # Store every gap in the diagnostic table
        # ----------------------------------------------------

        rows.append({

            "From Candle": i + 1,

            "To Candle": i + 2,

            "Spacing (px)": round(
                float(gap),
                2
            ),

            "Baseline (px)": round(
                float(baseline),
                2
            ),

            "Ratio": round(
                float(ratio),
                2
            ),

            "Status": status,

            "Gap Score": round(
                float(status_score),
                1
            )
        })

    return {

        "median": baseline,

        "minimum": minimum,

        "maximum": maximum,

        "rows": rows,

        "possible_missing": possible_missing
    }

# ============================================================
# SEQUENCE VALIDATION / MARKET STRUCTURE
# ============================================================

def analyze_candle_sequence(candles):

    # --------------------------------------------------------
    # EMPTY DATA
    # --------------------------------------------------------

    if not candles:
        return {
            "count": 0,
            "sequence_integrity": 0.0,
            "ohlc_validity": 0.0,
            "duplicate_centers": 0,
            "spacing_consistency": 0.0,

            "higher_highs": 0,
            "higher_lows": 0,
            "lower_highs": 0,
            "lower_lows": 0,

            "trend": "UNKNOWN",
            "current_structure": "INSUFFICIENT DATA",

            "swing_highs": [],
            "swing_lows": [],

            "bos_choch_bias": "UNKNOWN",
            "transition_bias": "NONE",
            "last_bos_choch": None,
            "structural_bias": "UNKNOWN",
            "structural_sequence": "NO COMPLETE NEW SEQUENCE",
            "structural_sequence_index": None,

            "current_direction": "UNKNOWN",
            "body_percentage": 0.0,
            "upper_wick_percentage": 0.0,
            "lower_wick_percentage": 0.0,
            "current_confidence": 0.0
        }

    # --------------------------------------------------------
    # BASIC COUNT
    # --------------------------------------------------------

    count = len(candles)

    # ========================================================
    # SWING STRUCTURE
    # ========================================================
    
    swing_analysis = detect_swings(
        candles,
        lookback=2
    )
    
    swing_highs = swing_analysis["swing_highs"]
    swing_lows = swing_analysis["swing_lows"]
    
    swing_high_count = len(swing_highs)
    swing_low_count = len(swing_lows)
    
    
    # ========================================================
    # CLASSIFY SWING STRUCTURE
    # ========================================================
    
    swing_structure = classify_swing_structure(
        swing_highs,
        swing_lows
    )
    
    
    # ========================================================
    # GET CLASSIFIED SWING DATA
    # ========================================================
    
    swing_highs = swing_structure["swing_highs"]
    swing_lows = swing_structure["swing_lows"]
    
    swing_high_count = len(swing_highs)
    swing_low_count = len(swing_lows)
    
    
    # ========================================================
    # BOS / CHoCH DETECTION
    # ========================================================
    
    bos_choch_analysis = detect_bos_choch(
        candles,
        swing_highs,
        swing_lows,
        lookback=2
    )
    
    bos_choch_events = (
        bos_choch_analysis["events"]
    )
    
    bos_choch_bias = (
        bos_choch_analysis["current_bias"]
    )
    
    last_bos_choch = (
        bos_choch_analysis["last_event"]
    )

    # ========================================================
    # CURRENT STRUCTURAL BIAS
    # ========================================================

    current_structure_analysis = derive_current_structural_bias(
        swing_highs,
        swing_lows,
        bos_choch_bias,
        last_bos_choch
    )

    structural_bias = current_structure_analysis["bias"]
    structural_sequence = current_structure_analysis["sequence"]
    structural_sequence_index = current_structure_analysis["sequence_index"]

    print("\n")
    print("=" * 70)
    print("CURRENT STRUCTURAL BIAS")
    print("=" * 70)
    print("Confirmed BOS bias:", bos_choch_bias)
    print(
        "Transition bias:",
        bos_choch_analysis.get("transition_bias", "NONE")
    )
    print("Last event:", last_bos_choch)
    print("Current sequence:", structural_sequence)
    print("Sequence index:", structural_sequence_index)
    print("Final current structural bias:", structural_bias)
    print("=" * 70)
    print("\n")

    # ========================================================
    # STEP 9 — STRUCTURE VALIDATION
    # ========================================================
    
    structure_validation = validate_structure(
        candles,
        swing_highs,
        swing_lows,
        bos_choch_events,
        bos_choch_bias
    )
    # --------------------------------------------------------
    # GET STRUCTURE COUNTS
    # --------------------------------------------------------

    higher_highs = (
        swing_structure["higher_highs"]
    )

    higher_lows = (
        swing_structure["higher_lows"]
    )

    lower_highs = (
        swing_structure["lower_highs"]
    )

    lower_lows = (
        swing_structure["lower_lows"]
    )

    # --------------------------------------------------------
    # GET TREND / STRUCTURE
    # --------------------------------------------------------

    swing_trend = (
        swing_structure["trend"]
    )

    swing_current_structure = (
        swing_structure["current_structure"]
    )

    # --------------------------------------------------------
    # STRUCTURE DEBUG
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("SWING STRUCTURE")
    print("=" * 70)

    print(
        "Swing highs:",
        swing_high_count
    )

    print(
        "Swing lows:",
        swing_low_count
    )

    print(
        "Higher highs:",
        higher_highs
    )

    print(
        "Higher lows:",
        higher_lows
    )

    print(
        "Lower highs:",
        lower_highs
    )

    print(
        "Lower lows:",
        lower_lows
    )

    print(
        "Trend:",
        swing_trend
    )

    print(
        "Current structure:",
        swing_current_structure
    )

    print("=" * 70)
    print("\n")
    
    # --------------------------------------------------------
    # TERMINAL DEBUG
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("SWING ANALYSIS")
    print("=" * 70)

    print("Total candles:", count)
    print("Swing highs:", swing_high_count)
    print("Swing lows:", swing_low_count)

    print("-" * 70)
    print("SWING HIGH DATA")

    for swing in swing_highs:
        print(swing)

    print("-" * 70)
    print("SWING LOW DATA")

    for swing in swing_lows:
        print(swing)

    print("=" * 70)
    print("\n")

    # ========================================================
    # CENTRES
    # ========================================================

    centers = np.array(
        [
            c["x"] + c["width"] / 2
            for c in candles
        ],
        dtype=float
    )

    # ========================================================
    # DUPLICATE CENTRES
    # ========================================================

    duplicate_centers = 0

    if len(centers) > 1:

        for i in range(
            1,
            len(centers)
        ):

            if abs(
                centers[i] -
                centers[i - 1]
            ) < 1.0:

                duplicate_centers += 1

    # ========================================================
    # OHLC VALIDATION
    #
    # IMPORTANT:
    # These are PIXEL coordinates.
    #
    # Smaller Y = higher price
    # Larger Y = lower price
    # ========================================================

    valid_ohlc = 0

    for candle in candles:

        high = candle["high"]
        low = candle["low"]

        open_price = candle["open"]
        close_price = candle["close"]

        valid = (
            high <= open_price
            and
            high <= close_price
            and
            low >= open_price
            and
            low >= close_price
            and
            high <= low
        )

        if valid:
            valid_ohlc += 1

    ohlc_validity = (
        valid_ohlc / count * 100
        if count > 0
        else 0
    )

    # ========================================================
    # SPACING CONSISTENCY
    # ========================================================

    spacing_consistency = 0.0

    if len(centers) >= 3:

        spacing = np.diff(centers)

        median_spacing = np.median(
            spacing
        )

        if median_spacing > 0:

            deviations = (
                np.abs(
                    spacing -
                    median_spacing
                )
                /
                median_spacing
            )

            average_deviation = np.mean(
                deviations
            )

            spacing_consistency = clamp_score(
                100 -
                (
                    average_deviation *
                    100
                )
            )

    elif len(centers) == 2:

        spacing_consistency = 100.0

    # ========================================================
    # MARKET STRUCTURE
    #
    # Use the detected candle sequence to determine
    # higher highs / higher lows / lower highs / lower lows.
    # ========================================================

    higher_highs = 0
    higher_lows = 0
    lower_highs = 0
    lower_lows = 0

    # --------------------------------------------------------
    # Compare consecutive candle highs/lows
    # --------------------------------------------------------

    for i in range(1, count):

        previous = candles[i - 1]
        current = candles[i]

        # Smaller Y = higher price
        if current["high"] < previous["high"]:
            higher_highs += 1

        elif current["high"] > previous["high"]:
            lower_highs += 1

        # Larger Y = lower price
        if current["low"] < previous["low"]:
            higher_lows += 1

        elif current["low"] > previous["low"]:
            lower_lows += 1

    # ========================================================
    # RECENT STRUCTURE
    # ========================================================

    recent_window = min(
        10,
        count
    )

    recent_candles = candles[
        -recent_window:
    ]

    recent_hh = 0
    recent_hl = 0
    recent_lh = 0
    recent_ll = 0

    for i in range(
        1,
        len(recent_candles)
    ):

        previous = recent_candles[
            i - 1
        ]

        current = recent_candles[i]

        # Higher high
        if current["high"] < previous["high"]:
            recent_hh += 1

        # Lower high
        elif current["high"] > previous["high"]:
            recent_lh += 1

        # Higher low
        if current["low"] < previous["low"]:
            recent_hl += 1

        # Lower low
        elif current["low"] > previous["low"]:
            recent_ll += 1

    # ========================================================
    # TREND
    # ========================================================

    bullish_score = (
        recent_hh +
        recent_hl
    )

    bearish_score = (
        recent_lh +
        recent_ll
    )

    if bullish_score >= bearish_score + 2:

        trend = "BULLISH"

    elif bearish_score >= bullish_score + 2:

        trend = "BEARISH"

    else:

        trend = "SIDEWAYS / MIXED"

    # ========================================================
    # CURRENT CANDLE
    # ========================================================

    current = candles[-1]

    if current["color"] == "GREEN":

        direction = "GREEN"

    else:

        direction = "RED"

    # ========================================================
    # BODY / WICK ANALYSIS
    # ========================================================

    body_height = float(
        current["body_height"]
    )

    total_height = max(
        float(current["height"]),
        1.0
    )

    body_percentage = (
        body_height /
        total_height *
        100
    )

    upper_wick_percentage = (
        current["upper_wick"] /
        total_height *
        100
    )

    lower_wick_percentage = (
        current["lower_wick"] /
        total_height *
        100
    )

    # ========================================================
    # CURRENT STRUCTURE DESCRIPTION
    # ========================================================

    if (
        recent_hh >= 2
        and
        recent_hl >= 2
    ):

        current_structure = (
            "HIGHER HIGH + HIGHER LOW"
        )

    elif (
        recent_lh >= 2
        and
        recent_ll >= 2
    ):

        current_structure = (
            "LOWER HIGH + LOWER LOW"
        )

    elif (
        recent_hh > recent_lh
        and
        recent_hl > recent_ll
    ):

        current_structure = (
            "BULLISH STRUCTURE DEVELOPING"
        )

    elif (
        recent_lh > recent_hh
        and
        recent_ll > recent_hl
    ):

        current_structure = (
            "BEARISH STRUCTURE DEVELOPING"
        )

    else:

        current_structure = (
            "CONSOLIDATION / MIXED"
        )

    # ========================================================
    # SEQUENCE INTEGRITY
    # ========================================================

    integrity_components = []

    duplicate_score = (
        100.0
        if duplicate_centers == 0
        else clamp_score(
            100 -
            duplicate_centers /
            count *
            100
        )
    )

    integrity_components.append(
        duplicate_score
    )

    integrity_components.append(
        ohlc_validity
    )

    integrity_components.append(
        spacing_consistency
    )

    sequence_integrity = round(
        np.mean(
            integrity_components
        ),
        1
    )

    # ========================================================
    # FINAL RETURN
    # ========================================================

    return {

        "count": count,

        "sequence_integrity":
            sequence_integrity,

        "ohlc_validity":
            round(
                ohlc_validity,
                1
            ),

        "duplicate_centers":
            duplicate_centers,

        "spacing_consistency":
            round(
                spacing_consistency,
                1
            ),

        "higher_highs":
            higher_highs,

        "higher_lows":
            higher_lows,

        "lower_highs":
            lower_highs,

        "lower_lows":
            lower_lows,

        "trend":
            trend,

        "current_structure":
            current_structure,

        "swing_current_structure":
            swing_current_structure,

        "swing_highs":
            swing_highs,

        "swing_lows":
            swing_lows,

        # ====================================================
        # BOS / CHoCH
        # ====================================================

        "bos_choch_events":
            bos_choch_events,

        "bos_choch_bias":
            bos_choch_bias,

        "transition_bias":
            bos_choch_analysis.get(
                "transition_bias",
                "NONE"
            ),

        "last_bos_choch":
            last_bos_choch,

        # Current structural state is based on the most recent
        # completed HH->HL / LL->LH sequence, not a lifetime
        # count of all historical swings.
        "structural_bias":
            structural_bias,

        "structural_sequence":
            structural_sequence,

        "structural_sequence_index":
            structural_sequence_index,

        # ====================================================
        # CURRENT CANDLE
        # ====================================================

        "current_direction":
            direction,

        "body_percentage":
            round(
                body_percentage,
                1
            ),

        "upper_wick_percentage":
            round(
                upper_wick_percentage,
                1
            ),

        "lower_wick_percentage":
            round(
                lower_wick_percentage,
                1
            ),

        "current_confidence":
            round(
                current["confidence"],
                1
            ),
        "structure_validation":
            structure_validation
    }

# ============================================================
# SWING STRUCTURE DETECTION
# ============================================================

def detect_swings(candles, lookback=2):

    """
    Detect confirmed swing highs and swing lows.

    Candle coordinates are PIXEL coordinates.

    Smaller Y = higher market price.
    Larger Y = lower market price.

    Swing High:
        Current HIGH is at or above the surrounding highs.

    Swing Low:
        Current LOW is at or below the surrounding lows.

    Equal pixel values are allowed because screenshot
    reconstruction can produce flat coordinates.
    """

    # --------------------------------------------------------
    # NOT ENOUGH DATA
    # --------------------------------------------------------

    minimum_candles = (
        lookback * 2 + 1
    )

    if len(candles) < minimum_candles:

        return {
            "swing_highs": [],
            "swing_lows": []
        }

    swing_highs = []
    swing_lows = []

    # ========================================================
    # TEST EACH POSSIBLE SWING
    # ========================================================

    for i in range(
        lookback,
        len(candles) - lookback
    ):

        current = candles[i]

        # ====================================================
        # SURROUNDING HIGHS
        # ====================================================

        current_high = float(
            current["high"]
        )

        left_highs = [
            float(
                candles[j]["high"]
            )
            for j in range(
                i - lookback,
                i
            )
        ]

        right_highs = [
            float(
                candles[j]["high"]
            )
            for j in range(
                i + 1,
                i + lookback + 1
            )
        ]

        # ====================================================
        # SWING HIGH
        #
        # Smaller Y = higher price.
        #
        # Therefore current high must be <= the surrounding
        # high coordinates.
        #
        # We also require that at least one neighbouring
        # value is strictly lower in market height
        # (larger Y), otherwise a completely flat area
        # would generate multiple swing highs.
        # ====================================================

        is_swing_high = (

            current_high <=
            min(left_highs)

            and

            current_high <=
            min(right_highs)

            and

            (
                current_high <
                max(left_highs)

                or

                current_high <
                max(right_highs)
            )
        )

        if is_swing_high:

            swing_highs.append({

                "index":
                    i,

                "price":
                    current_high,

                "x":
                    (
                        current["x"]
                        +
                        current["width"] / 2
                    ),

                "type":
                    "SWING HIGH"
            })

        # ====================================================
        # SURROUNDING LOWS
        # ====================================================

        current_low = float(
            current["low"]
        )

        left_lows = [
            float(
                candles[j]["low"]
            )
            for j in range(
                i - lookback,
                i
            )
        ]

        right_lows = [
            float(
                candles[j]["low"]
            )
            for j in range(
                i + 1,
                i + lookback + 1
            )
        ]

        # ====================================================
        # SWING LOW
        #
        # Larger Y = lower price.
        #
        # Therefore current low must be >= the surrounding
        # low coordinates.
        # ====================================================

        is_swing_low = (

            current_low >=
            max(left_lows)

            and

            current_low >=
            max(right_lows)

            and

            (
                current_low >
                min(left_lows)

                or

                current_low >
                min(right_lows)
            )
        )

        if is_swing_low:

            swing_lows.append({

                "index":
                    i,

                "price":
                    current_low,

                "x":
                    (
                        current["x"]
                        +
                        current["width"] / 2
                    ),

                "type":
                    "SWING LOW"
            })

    # ========================================================
    # DEBUG
    # ========================================================

    print("\n")
    print("=" * 70)
    print("FINAL SWING DETECTION RESULT")
    print("=" * 70)

    print(
        "Total candles:",
        len(candles)
    )

    print(
        "Swing highs found:",
        len(swing_highs)
    )

    print(
        "Swing lows found:",
        len(swing_lows)
    )

    print("-" * 70)

    print("SWING HIGH DATA")

    for swing in swing_highs:
        print(swing)

    print("-" * 70)

    print("SWING LOW DATA")

    for swing in swing_lows:
        print(swing)

    print("=" * 70)
    print("\n")

    # ========================================================
    # RETURN
    # ========================================================

    return {
        "swing_highs":
            swing_highs,

        "swing_lows":
            swing_lows
        
    }

# ============================================================
# SWING STRUCTURE CLASSIFICATION
# ============================================================

# Minimum pixel movement required before two swing points
# are considered structurally different.
#
# IMPORTANT:
# These are screenshot pixel coordinates.
# Smaller Y = higher market price.
# Larger Y = lower market price.
#
# A difference smaller than this is treated as essentially
# equal so screenshot noise does not create fake HH/LH/HL/LL.
#
STRUCTURE_MIN_DISTANCE = 5.0


def classify_swing_structure(
    swing_highs,
    swing_lows
):

    """
    Classify detected swing points as:

        HH = Higher High
        LH = Lower High
        HL = Higher Low
        LL = Lower Low
        EQUAL HIGH
        EQUAL LOW

    Pixel coordinates:

        Smaller Y = higher market price
        Larger Y = lower market price

    IMPORTANT:

    A small pixel difference is NOT automatically treated
    as meaningful market structure.

    Example:

        Previous high = 504
        Latest high   = 503

        Difference = 1 pixel

    With STRUCTURE_MIN_DISTANCE = 5:

        Result = EQUAL HIGH

    But:

        Previous high = 504
        Latest high   = 457

        Difference = 47 pixels

        Result = HH
    """

    # ========================================================
    # COPY ORIGINAL SWING DATA
    # ========================================================

    classified_highs = []

    classified_lows = []

    # ========================================================
    # CLASSIFY SWING HIGHS
    # ========================================================

    for i, swing in enumerate(
        swing_highs
    ):

        item = swing.copy()

        # ----------------------------------------------------
        # FIRST SWING HIGH
        # ----------------------------------------------------

        if i == 0:

            item["structure"] = (
                "INITIAL HIGH"
            )

        else:

            previous = swing_highs[
                i - 1
            ]

            current_price = float(
                swing["price"]
            )

            previous_price = float(
                previous["price"]
            )

            difference = (
                current_price
                - previous_price
            )

            # ------------------------------------------------
            # Smaller Y = higher market price
            #
            # Therefore:
            #
            # current 503
            # previous 504
            #
            # means price moved HIGHER.
            #
            # ------------------------------------------------

            if (
                difference < 0
                and
                abs(difference)
                >= STRUCTURE_MIN_DISTANCE
            ):

                item["structure"] = "HH"

            elif (
                difference > 0
                and
                abs(difference)
                >= STRUCTURE_MIN_DISTANCE
            ):

                item["structure"] = "LH"

            else:

                item["structure"] = (
                    "EQUAL HIGH"
                )

            # Store the actual pixel difference
            item["structure_distance"] = round(
                abs(difference),
                1
            )

        classified_highs.append(
            item
        )

    # ========================================================
    # CLASSIFY SWING LOWS
    # ========================================================

    for i, swing in enumerate(
        swing_lows
    ):

        item = swing.copy()

        # ----------------------------------------------------
        # FIRST SWING LOW
        # ----------------------------------------------------

        if i == 0:

            item["structure"] = (
                "INITIAL LOW"
            )

        else:

            previous = swing_lows[
                i - 1
            ]

            current_price = float(
                swing["price"]
            )

            previous_price = float(
                previous["price"]
            )

            difference = (
                current_price
                - previous_price
            )

            # ------------------------------------------------
            # Larger Y = lower market price
            #
            # Therefore:
            #
            # current 527
            # previous 654
            #
            # means price moved HIGHER.
            #
            # ------------------------------------------------

            if (
                difference < 0
                and
                abs(difference)
                >= STRUCTURE_MIN_DISTANCE
            ):

                item["structure"] = "HL"

            elif (
                difference > 0
                and
                abs(difference)
                >= STRUCTURE_MIN_DISTANCE
            ):

                item["structure"] = "LL"

            else:

                item["structure"] = (
                    "EQUAL LOW"
                )

            # Store the actual pixel difference
            item["structure_distance"] = round(
                abs(difference),
                1
            )

        classified_lows.append(
            item
        )

    # ========================================================
    # COUNT STRUCTURE
    # ========================================================

    higher_highs = sum(
        1
        for swing in classified_highs
        if swing["structure"] == "HH"
    )

    lower_highs = sum(
        1
        for swing in classified_highs
        if swing["structure"] == "LH"
    )

    higher_lows = sum(
        1
        for swing in classified_lows
        if swing["structure"] == "HL"
    )

    lower_lows = sum(
        1
        for swing in classified_lows
        if swing["structure"] == "LL"
    )

    # ========================================================
    # DETERMINE STRUCTURAL BIAS
    # ========================================================

    bullish_score = (
        higher_highs
        + higher_lows
    )

    bearish_score = (
        lower_highs
        + lower_lows
    )

    if bullish_score > bearish_score:

        trend = "BULLISH"

    elif bearish_score > bullish_score:

        trend = "BEARISH"

    else:

        trend = "NEUTRAL"

    # ========================================================
    # CURRENT STRUCTURE
    # ========================================================

    if (
        higher_highs > 0
        and
        higher_lows > 0
        and
        higher_highs >= lower_highs
        and
        higher_lows >= lower_lows
    ):

        current_structure = (
            "HIGHER HIGH + HIGHER LOW"
        )

    elif (
        lower_highs > 0
        and
        lower_lows > 0
        and
        lower_highs >= higher_highs
        and
        lower_lows >= higher_lows
    ):

        current_structure = (
            "LOWER HIGH + LOWER LOW"
        )

    elif bullish_score > bearish_score:

        current_structure = (
            "BULLISH STRUCTURE"
        )

    elif bearish_score > bullish_score:

        current_structure = (
            "BEARISH STRUCTURE"
        )

    else:

        current_structure = (
            "MIXED STRUCTURE"
        )

    # ========================================================
    # MOST RECENT SWINGS
    # ========================================================

    if len(classified_highs) >= 2:

        previous_high = (
            classified_highs[-2]
        )

        latest_high = (
            classified_highs[-1]
        )

    else:

        previous_high = None
        latest_high = None

    if len(classified_lows) >= 2:

        previous_low = (
            classified_lows[-2]
        )

        latest_low = (
            classified_lows[-1]
        )

    else:

        previous_low = None
        latest_low = None

    # ========================================================
    # RETURN EVERYTHING
    # ========================================================

    return {

        "swing_highs":
            classified_highs,

        "swing_lows":
            classified_lows,

        "higher_highs":
            higher_highs,

        "higher_lows":
            higher_lows,

        "lower_highs":
            lower_highs,

        "lower_lows":
            lower_lows,

        "trend":
            trend,

        "current_structure":
            current_structure,

        "previous_high":
            previous_high,

        "latest_high":
            latest_high,

        "previous_low":
            previous_low,

        "latest_low":
            latest_low,

        "high_structure": (
            latest_high["structure"]
            if latest_high is not None
            else "INSUFFICIENT DATA"
        ),

        "low_structure": (
            latest_low["structure"]
            if latest_low is not None
            else "INSUFFICIENT DATA"
        )
    }

# ============================================================
# CURRENT STRUCTURAL BIAS
# ============================================================

def derive_current_structural_bias(
    swing_highs,
    swing_lows,
    bos_choch_bias="UNKNOWN",
    last_event=None
):
    """
    Derive the CURRENT market-structure bias from the most
    recent completed swing sequence.

    IMPORTANT:
        Do not determine the current bias by counting every
        HH/HL/LH/LL in the entire chart. Older structure must
        not outweigh the most recent confirmed sequence.

    A bullish sequence requires:
        HH -> HL

    A bearish sequence requires:
        LL -> LH

    If both exist, the sequence that completed most recently
    wins. A later completed swing sequence can therefore update
    a stale BOS/CHoCH state without allowing a single candle
    to flip the bias.
    """

    candidates = []

    highs = [
        s for s in swing_highs
        if s.get("structure") in ("HH", "LH")
    ]

    lows = [
        s for s in swing_lows
        if s.get("structure") in ("HL", "LL")
    ]

    # --------------------------------------------------------
    # Bullish completed sequence: HH followed by HL
    # --------------------------------------------------------

    for high in highs:

        if high.get("structure") != "HH":
            continue

        later_lows = [
            low for low in lows
            if low["index"] > high["index"]
        ]

        if later_lows:

            # Pair the HH with the FIRST confirmed low that
            # follows it. Do not skip over later swings.
            low = later_lows[0]

            if low.get("structure") == "HL":

                candidates.append({
                    "bias": "BULLISH",
                    "index": int(low["index"]),
                    "reference_index": int(high["index"]),
                    "sequence": "HH -> HL"
                })

    # --------------------------------------------------------
    # Bearish completed sequence: LL followed by LH
    # --------------------------------------------------------

    for low in lows:

        if low.get("structure") != "LL":
            continue

        later_highs = [
            high for high in highs
            if high["index"] > low["index"]
        ]

        if later_highs:

            # Pair the LL with the FIRST confirmed high that
            # follows it. Do not skip over later swings.
            high = later_highs[0]

            if high.get("structure") == "LH":

                candidates.append({
                    "bias": "BEARISH",
                    "index": int(high["index"]),
                    "reference_index": int(low["index"]),
                    "sequence": "LL -> LH"
                })

    # --------------------------------------------------------
    # No complete sequence
    # --------------------------------------------------------

    if not candidates:

        return {
            "bias": str(bos_choch_bias).upper(),
            "sequence": "NO COMPLETE NEW SEQUENCE",
            "sequence_index": None
        }

    # --------------------------------------------------------
    # MOST RECENT COMPLETED SEQUENCE WINS
    # --------------------------------------------------------

    latest = max(
        candidates,
        key=lambda item: item["index"]
    )

    sequence_index = latest["index"]

    # A completed swing sequence that formed after the last
    # BOS/CHoCH event represents newer structural information.
    if last_event is not None:

        event_index = int(
            last_event.get("candle_index", -1)
        )

        if sequence_index > event_index:

            return {
                "bias": latest["bias"],
                "sequence": latest["sequence"],
                "sequence_index": sequence_index
            }

    # Otherwise retain the event engine's confirmed bias when
    # it already has one.
    if str(bos_choch_bias).upper() in (
        "BULLISH",
        "BEARISH"
    ):

        return {
            "bias": str(bos_choch_bias).upper(),
            "sequence": latest["sequence"],
            "sequence_index": sequence_index
        }

    return {
        "bias": latest["bias"],
        "sequence": latest["sequence"],
        "sequence_index": sequence_index
    }


# ============================================================
# BOS / CHoCH DETECTION
# ============================================================

def detect_bos_choch(
    candles,
    swing_highs,
    swing_lows,
    lookback=2
):
    """
    BOS / CHoCH STRUCTURAL ENGINE - VERSION 6

    Pixel coordinates:
        Smaller Y = higher market price
        Larger Y = lower market price

    CORE STRUCTURAL MODEL
    ---------------------

    BULLISH STRUCTURE

        HH
         ↓
        HL
         ↓
    close above HH
         ↓
    BULLISH BOS

    close below protected HL
         ↓
    BEARISH CHoCH


    BEARISH STRUCTURE

        LL
         ↓
        LH
         ↓
    close below LL
         ↓
    BEARISH BOS

    close above protected LH
         ↓
    BULLISH CHoCH


    VERSION 6 IMPROVEMENTS
    ----------------------

    1. HH/LL alone never creates BOS.

    2. BOS requires a completed retracement:
           HH -> HL -> break HH
           LL -> LH -> break LL

    3. CHoCH requires breaking the currently
       protected opposite-side swing.

    4. HL only becomes protected when it occurs
       AFTER a bullish HH reference.

    5. LH only becomes protected when it occurs
       AFTER a bearish LL reference.

    6. Equal highs/lows are ignored.

    7. A structural level can trigger only once.

    8. The current candle is allowed to trigger
       a BOS/CHoCH.

    9. Events contain the actual broken level
       and break distance.

    10. Structural state is processed strictly
        from left to right.
    """

    # ========================================================
    # RESULT
    # ========================================================

    events = []

    # ========================================================
    # BUILD COMBINED SWING LIST
    # ========================================================

    all_swings = []

    for swing in swing_highs:

        structure = swing.get(
            "structure",
            "UNKNOWN"
        )

        # Ignore unreliable classifications
        if structure in (
            "EQUAL HIGH",
            "UNKNOWN"
        ):
            continue

        all_swings.append({
            "index": int(
                swing["index"]
            ),
            "price": float(
                swing["price"]
            ),
            "x": swing.get("x"),
            "type": "HIGH",
            "structure": structure
        })

    for swing in swing_lows:

        structure = swing.get(
            "structure",
            "UNKNOWN"
        )

        # Ignore unreliable classifications
        if structure in (
            "EQUAL LOW",
            "UNKNOWN"
        ):
            continue

        all_swings.append({
            "index": int(
                swing["index"]
            ),
            "price": float(
                swing["price"]
            ),
            "x": swing.get("x"),
            "type": "LOW",
            "structure": structure
        })

    # ========================================================
    # CHRONOLOGICAL ORDER
    # ========================================================

    all_swings.sort(
        key=lambda s: s["index"]
    )

    # ========================================================
    # NOT ENOUGH DATA
    # ========================================================

    if (
        len(candles) < 3
        or
        len(all_swings) < 3
    ):
        return {
            "events": [],
            "current_bias": "UNKNOWN",
            "last_event": None
        }

    # ========================================================
    # DETERMINE INITIAL STRUCTURAL BIAS
    #
    # We look for an actual structural sequence.
    #
    # Bullish:
    #     HH -> HL
    #
    # Bearish:
    #     LL -> LH
    #
    # We do NOT simply use the first HH or LL.
    # ========================================================

    bias = "UNKNOWN"

    first_hh = None
    first_ll = None

    for swing in all_swings:

        structure = swing["structure"]

        # ----------------------------------------------------
        # Bullish structure
        # ----------------------------------------------------

        if structure == "HH":

            first_hh = swing

        elif (
            structure == "HL"
            and
            first_hh is not None
            and
            swing["index"] > first_hh["index"]
        ):

            bias = "BULLISH"
            break

        # ----------------------------------------------------
        # Bearish structure
        # ----------------------------------------------------

        if structure == "LL":

            first_ll = swing

        elif (
            structure == "LH"
            and
            first_ll is not None
            and
            swing["index"] > first_ll["index"]
        ):

            bias = "BEARISH"
            break

    # ========================================================
    # FALLBACK
    #
    # Used only when a complete HH+HL or LL+LH sequence
    # cannot be found.
    # ========================================================

    if bias == "UNKNOWN":

        hh_count = sum(
            1
            for swing in swing_highs
            if swing.get("structure") == "HH"
        )

        hl_count = sum(
            1
            for swing in swing_lows
            if swing.get("structure") == "HL"
        )

        lh_count = sum(
            1
            for swing in swing_highs
            if swing.get("structure") == "LH"
        )

        ll_count = sum(
            1
            for swing in swing_lows
            if swing.get("structure") == "LL"
        )

        bullish_score = (
            hh_count + hl_count
        )

        bearish_score = (
            lh_count + ll_count
        )

        if bullish_score > bearish_score:
            bias = "BULLISH"

        elif bearish_score > bullish_score:
            bias = "BEARISH"

    # Preserve the initial confirmed structural direction.
    # The working "bias" variable may later flip internally
    # after a CHoCH, but that flip is only a transition until
    # a BOS confirms the new direction.
    initial_confirmed_bias = bias

    # ========================================================
    # STRUCTURAL STATE
    # ========================================================

    bullish_reference_high = None
    bullish_retracement_low = None

    bearish_reference_low = None
    bearish_retracement_high = None

    protected_high = None
    protected_low = None

    # ========================================================
    # PREVENT REPEATED BREAKS
    # ========================================================

    broken_highs = set()
    broken_lows = set()

    # ========================================================
    # EVENT CREATOR
    # ========================================================

    def add_event(
        candle_index,
        price,
        event,
        direction,
        swing_type,
        level_type,
        level_index,
        level_price
    ):

        events.append({

            "candle_index":
                int(candle_index),

            "price":
                float(price),

            "event":
                event,

            "direction":
                direction,

            "swing_type":
                swing_type,

            "level_type":
                level_type,

            "level_index":
                int(level_index),

            "level_price":
                float(level_price),

            "break_distance":
                round(
                    abs(
                        float(price)
                        -
                        float(level_price)
                    ),
                    1
                )
        })

    # ========================================================
    # PROCESS CANDLES LEFT -> RIGHT
    # ========================================================

    swing_pointer = 0

    for candle_index in range(
        len(candles)
    ):

        candle = candles[
            candle_index
        ]

        close_price = float(
            candle["close"]
        )

        # ====================================================
        # REGISTER ONLY CONFIRMED SWINGS
        #
        # A swing on the current candle cannot be used to
        # create an event on that same candle.
        # ====================================================

        while (
            swing_pointer
            <
            len(all_swings)
            and
            all_swings[
                swing_pointer
            ]["index"]
            <
            candle_index
        ):

            swing = all_swings[
                swing_pointer
            ]

            swing_type = swing[
                "type"
            ]

            structure = swing[
                "structure"
            ]

            # =================================================
            # HIGH SWINGS
            # =================================================

            if swing_type == "HIGH":

                # ---------------------------------------------
                # BULLISH REFERENCE HIGH
                # ---------------------------------------------

                if structure == "HH":

                    bullish_reference_high = (
                        swing
                    )

                    # A new HH starts a new bullish
                    # continuation attempt.
                    bullish_retracement_low = None

                # ---------------------------------------------
                # BEARISH RETRACEMENT HIGH
                # ---------------------------------------------

                elif structure == "LH":

                    # LH can only become a bearish
                    # retracement after a LL.
                    if (
                        bearish_reference_low
                        is not None
                        and
                        swing["index"]
                        >
                        bearish_reference_low["index"]
                    ):

                        bearish_retracement_high = (
                            swing
                        )

                        # During bearish structure this
                        # becomes the protected high.
                        if bias == "BEARISH":

                            protected_high = (
                                swing
                            )

            # =================================================
            # LOW SWINGS
            # =================================================

            elif swing_type == "LOW":

                # ---------------------------------------------
                # BEARISH REFERENCE LOW
                # ---------------------------------------------

                if structure == "LL":

                    bearish_reference_low = (
                        swing
                    )

                    # A new LL starts a new bearish
                    # continuation attempt.
                    bearish_retracement_high = None

                # ---------------------------------------------
                # BULLISH RETRACEMENT LOW
                # ---------------------------------------------

                elif structure == "HL":

                    # HL can only become a bullish
                    # retracement after an HH.
                    if (
                        bullish_reference_high
                        is not None
                        and
                        swing["index"]
                        >
                        bullish_reference_high["index"]
                    ):

                        bullish_retracement_low = (
                            swing
                        )

                        # During bullish structure this
                        # becomes the protected low.
                        if bias == "BULLISH":

                            protected_low = (
                                swing
                            )

            swing_pointer += 1

        # ====================================================
        # BULLISH STRUCTURE
        # ====================================================

        if bias == "BULLISH":

            # =================================================
            # 1. BEARISH CHoCH
            #
            # Price closes below protected HL.
            #
            # Pixel rule:
            # larger Y = lower market price
            # =================================================

            if protected_low is not None:

                level_index = int(
                    protected_low["index"]
                )

                level_price = float(
                    protected_low["price"]
                )

                broke_protected_low = (
                    close_price
                    >
                    level_price
                )

                if (
                    broke_protected_low
                    and
                    level_index
                    not in broken_lows
                ):

                    add_event(
                        candle_index,
                        close_price,
                        "BEARISH CHoCH",
                        "BEARISH",
                        "HL",
                        "PROTECTED LOW",
                        level_index,
                        level_price
                    )

                    broken_lows.add(
                        level_index
                    )

                    # -----------------------------------------
                    # STRUCTURAL REVERSAL
                    # -----------------------------------------

                    bias = "BEARISH"

                    protected_low = None

                    bullish_reference_high = None
                    bullish_retracement_low = None

                    # Do NOT manufacture a bearish BOS.
                    # We now wait for a genuine:
                    #
                    # LL -> LH -> break LL
                    #
                    continue

            # =================================================
            # 2. BULLISH BOS
            #
            # REQUIRE:
            #
            # HH
            # ↓
            # HL
            # ↓
            # CLOSE ABOVE HH
            #
            # Pixel:
            # smaller Y = higher market price
            # =================================================

            if (
                bullish_reference_high
                is not None
                and
                bullish_retracement_low
                is not None
                and
                bullish_retracement_low["index"]
                >
                bullish_reference_high["index"]
            ):

                level_index = int(
                    bullish_reference_high["index"]
                )

                level_price = float(
                    bullish_reference_high["price"]
                )

                broke_reference_high = (
                    close_price
                    <
                    level_price
                )

                if (
                    broke_reference_high
                    and
                    level_index
                    not in broken_highs
                ):

                    add_event(
                        candle_index,
                        close_price,
                        "BULLISH BOS",
                        "BULLISH",
                        "HH",
                        "SWING HIGH",
                        level_index,
                        level_price
                    )

                    broken_highs.add(
                        level_index
                    )

                    # -----------------------------------------
                    # HH consumed.
                    #
                    # HL remains the protected low.
                    # -----------------------------------------

                    bullish_reference_high = None

                    protected_low = (
                        bullish_retracement_low
                    )

                    continue

        # ====================================================
        # BEARISH STRUCTURE
        # ====================================================

        elif bias == "BEARISH":

            # =================================================
            # 1. BULLISH CHoCH
            #
            # Price closes above protected LH.
            #
            # Pixel rule:
            # smaller Y = higher market price
            # =================================================

            if protected_high is not None:

                level_index = int(
                    protected_high["index"]
                )

                level_price = float(
                    protected_high["price"]
                )

                broke_protected_high = (
                    close_price
                    <
                    level_price
                )

                if (
                    broke_protected_high
                    and
                    level_index
                    not in broken_highs
                ):

                    add_event(
                        candle_index,
                        close_price,
                        "BULLISH CHoCH",
                        "BULLISH",
                        "LH",
                        "PROTECTED HIGH",
                        level_index,
                        level_price
                    )

                    broken_highs.add(
                        level_index
                    )

                    # -----------------------------------------
                    # STRUCTURAL REVERSAL
                    # -----------------------------------------

                    bias = "BULLISH"

                    protected_high = None

                    bearish_reference_low = None
                    bearish_retracement_high = None

                    # Do NOT manufacture a bullish BOS.
                    #
                    # We now wait for:
                    #
                    # HH -> HL -> break HH
                    #
                    continue

            # =================================================
            # 2. BEARISH BOS
            #
            # REQUIRE:
            #
            # LL
            # ↓
            # LH
            # ↓
            # CLOSE BELOW LL
            #
            # Pixel:
            # larger Y = lower market price
            # =================================================

            if (
                bearish_reference_low
                is not None
                and
                bearish_retracement_high
                is not None
                and
                bearish_retracement_high["index"]
                >
                bearish_reference_low["index"]
            ):

                level_index = int(
                    bearish_reference_low["index"]
                )

                level_price = float(
                    bearish_reference_low["price"]
                )

                broke_reference_low = (
                    close_price
                    >
                    level_price
                )

                if (
                    broke_reference_low
                    and
                    level_index
                    not in broken_lows
                ):

                    add_event(
                        candle_index,
                        close_price,
                        "BEARISH BOS",
                        "BEARISH",
                        "LL",
                        "SWING LOW",
                        level_index,
                        level_price
                    )

                    broken_lows.add(
                        level_index
                    )

                    # -----------------------------------------
                    # LL consumed.
                    #
                    # LH becomes the protected high.
                    # -----------------------------------------

                    bearish_reference_low = None

                    protected_high = (
                        bearish_retracement_high
                    )

                    continue

    # ========================================================
    # SORT EVENTS
    # ========================================================

    events.sort(
        key=lambda event:
        event["candle_index"]
    )

    # ========================================================
    # LAST EVENT
    # ========================================================

    last_event = (
        events[-1]
        if events
        else None
    )

    # ========================================================
    # FINAL BIAS
    # ========================================================

    if last_event is not None:

        bias = last_event[
            "direction"
        ]

    # ========================================================
    # DEBUG OUTPUT
    # ========================================================

    print("\n")
    print("=" * 70)
    print("BOS / CHoCH STRUCTURAL ANALYSIS V6")
    print("=" * 70)

    print(
        "Final bias:",
        bias
    )

    print(
        "Total events:",
        len(events)
    )

    print("-" * 70)

    for event in events:

        print(
            f"Candle {event['candle_index']} | "
            f"{event['event']} | "
            f"Level {event['level_index']} | "
            f"Level price {event['level_price']} | "
            f"Break distance {event['break_distance']}"
        )

    print("=" * 70)
    print("\n")

    # ========================================================
    # RETURN
    # ========================================================

    return {
        "events":
            events,

        "current_bias":
            bias,

        "last_event":
            last_event
    }

# ============================================================
# STEP 9 — STRUCTURE VALIDATION
# ============================================================

def validate_structure(
    candles,
    swing_highs,
    swing_lows,
    bos_events,
    bos_bias
):
    """
    STRUCTURE VALIDATION ENGINE - STEP 9

    Purpose:
        Validate the structure produced by the swing
        and BOS / CHoCH engines.

    IMPORTANT:
        Candle/swing coordinates are PIXEL coordinates.

        Smaller Y = higher market price
        Larger Y = lower market price

    This function does NOT create new structure.
    It only checks whether the existing structure
    is internally consistent.
    """

    checks = []
    score_components = []

    # ========================================================
    # BASIC DATA CHECK
    # ========================================================

    if not candles:

        return {
            "validation_score": 0.0,
            "status": "NO DATA",
            "checks": [],
            "swing_high_validity": 0.0,
            "swing_low_validity": 0.0,
            "event_validity": 0.0,
            "protected_level_validity": 0.0,
            "bias_consistency": 0.0,
            "ready_for_next_step": False
        }

    # ========================================================
    # HELPER
    # ========================================================

    def add_check(
        name,
        passed,
        detail
    ):

        checks.append({
            "check": name,
            "status": "PASS" if passed else "FAIL",
            "detail": detail
        })

        score_components.append(
            100.0 if passed else 0.0
        )

    # ========================================================
    # 1. SWING HIGH VALIDATION
    # ========================================================

    high_checks = []

    previous_high = None

    for swing in swing_highs:

        structure = swing.get(
            "structure",
            "UNKNOWN"
        )

        if previous_high is None:

            previous_high = swing
            continue

        current_y = float(
            swing["price"]
        )

        previous_y = float(
            previous_high["price"]
        )

        valid = True

        # ----------------------------------------------------
        # HIGH STRUCTURE
        # ----------------------------------------------------

        if structure == "HH":

            # Smaller Y = higher price
            valid = current_y < previous_y

        elif structure == "LH":

            # Larger Y = lower price
            valid = current_y > previous_y

        elif structure == "EQUAL HIGH":

            valid = abs(
                current_y - previous_y
            ) <= 3.0

        # UNKNOWN is not automatically a failure
        elif structure == "UNKNOWN":

            valid = True

        high_checks.append(valid)

        previous_high = swing

    if high_checks:

        high_validity = (
            sum(high_checks)
            / len(high_checks)
            * 100
        )

    else:

        high_validity = 100.0

    add_check(
        "Swing High Classification",
        high_validity >= 90,
        f"{high_validity:.1f}% of classified "
        "swing highs are geometrically consistent."
    )

    # ========================================================
    # 2. SWING LOW VALIDATION
    # ========================================================

    low_checks = []

    previous_low = None

    for swing in swing_lows:

        structure = swing.get(
            "structure",
            "UNKNOWN"
        )

        if previous_low is None:

            previous_low = swing
            continue

        current_y = float(
            swing["price"]
        )

        previous_y = float(
            previous_low["price"]
        )

        valid = True

        # ----------------------------------------------------
        # LOW STRUCTURE
        # ----------------------------------------------------

        if structure == "HL":

            # Smaller Y = higher price
            valid = current_y < previous_y

        elif structure == "LL":

            # Larger Y = lower price
            valid = current_y > previous_y

        elif structure == "EQUAL LOW":

            valid = abs(
                current_y - previous_y
            ) <= 3.0

        elif structure == "UNKNOWN":

            valid = True

        low_checks.append(valid)

        previous_low = swing

    if low_checks:

        low_validity = (
            sum(low_checks)
            / len(low_checks)
            * 100
        )

    else:

        low_validity = 100.0

    add_check(
        "Swing Low Classification",
        low_validity >= 90,
        f"{low_validity:.1f}% of classified "
        "swing lows are geometrically consistent."
    )

    # ========================================================
    # 3. BOS / CHoCH EVENT VALIDATION
    # ========================================================

    event_checks = []

    protected_checks = []

    used_levels = set()

    for event in bos_events:

        event_type = event.get(
            "event",
            ""
        )

        direction = event.get(
            "direction",
            ""
        )

        event_price = float(
            event.get(
                "price",
                0
            )
        )

        level_price = float(
            event.get(
                "level_price",
                event_price
            )
        )

        level_index = event.get(
            "level_index"
        )

        level_type = event.get(
            "level_type",
            ""
        )

        break_distance = float(
            event.get(
                "break_distance",
                0
            )
        )

        valid_break = True

        # ----------------------------------------------------
        # BULLISH BREAK
        #
        # Price must move UP through level.
        # Pixel Y therefore becomes smaller.
        # ----------------------------------------------------

        if direction == "BULLISH":

            valid_break = (
                event_price < level_price
                and
                break_distance > 0
            )

        # ----------------------------------------------------
        # BEARISH BREAK
        #
        # Price must move DOWN through level.
        # Pixel Y therefore becomes larger.
        # ----------------------------------------------------

        elif direction == "BEARISH":

            valid_break = (
                event_price > level_price
                and
                break_distance > 0
            )

        event_checks.append(
            valid_break
        )

        # ----------------------------------------------------
        # PROTECTED LEVEL VALIDATION
        # ----------------------------------------------------

        if "CHoCH" in event_type:

            protected_valid = (
                "PROTECTED"
                in level_type.upper()
            )

            protected_checks.append(
                protected_valid
            )

        # ----------------------------------------------------
        # DUPLICATE LEVEL CHECK
        # ----------------------------------------------------

        if level_index is not None:

            if level_index in used_levels:

                valid_break = False

            used_levels.add(
                level_index
            )

    # ========================================================
    # EVENT SCORE
    # ========================================================

    if event_checks:

        event_validity = (
            sum(event_checks)
            / len(event_checks)
            * 100
        )

    else:

        event_validity = 100.0

    add_check(
        "BOS / CHoCH Break Direction",
        event_validity >= 90,
        f"{event_validity:.1f}% of structural "
        "breaks move through their level correctly."
    )

    # ========================================================
    # PROTECTED LEVEL SCORE
    # ========================================================

    if protected_checks:

        protected_validity = (
            sum(protected_checks)
            / len(protected_checks)
            * 100
        )

    else:

        protected_validity = 100.0

    add_check(
        "Protected Level Usage",
        protected_validity >= 90,
        f"{protected_validity:.1f}% of CHoCH "
        "events use a protected structural level."
    )

    # ========================================================
    # 4. BIAS CONSISTENCY
    # ========================================================

    bias_checks = []

    if bos_events:

        for event in bos_events:

            direction = event.get(
                "direction",
                "UNKNOWN"
            )

            event_type = event.get(
                "event",
                ""
            )

            # ------------------------------------------------
            # EVENT TYPE / DIRECTION MUST AGREE
            # ------------------------------------------------

            if "BULLISH" in event_type:

                bias_checks.append(
                    direction == "BULLISH"
                )

            elif "BEARISH" in event_type:

                bias_checks.append(
                    direction == "BEARISH"
                )

    if bias_checks:

        bias_consistency = (
            sum(bias_checks)
            / len(bias_checks)
            * 100
        )

    else:

        bias_consistency = 100.0

    add_check(
        "Bias / Event Consistency",
        bias_consistency >= 90,
        f"{bias_consistency:.1f}% of events "
        "agree with their stated direction."
    )

    # ========================================================
    # 5. LATEST EVENT CONSISTENCY
    # ========================================================

    latest_event_valid = True

    if bos_events:

        latest = bos_events[-1]

        latest_direction = latest.get(
            "direction",
            "UNKNOWN"
        )

        latest_event_valid = (
            latest_direction == bos_bias
        )

    add_check(
        "Latest Event / Bias",
        latest_event_valid,
        "Latest structural event agrees with "
        "the current structural bias."
        if latest_event_valid
        else
        "Latest structural event conflicts with "
        "the current structural bias."
    )

    # ========================================================
    # FINAL SCORE
    # ========================================================

    if score_components:

        validation_score = round(
            float(
                np.mean(
                    score_components
                )
            ),
            1
        )

    else:

        validation_score = 0.0

    # ========================================================
    # FINAL STATUS
    # ========================================================

    if validation_score >= 95:

        status = "STRONG"

    elif validation_score >= 85:

        status = "USABLE"

    elif validation_score >= 70:

        status = "QUESTIONABLE"

    else:

        status = "FAILED"

    # ========================================================
    # NEXT-STEP GATE
    # ========================================================

    ready_for_next_step = (
        validation_score >= 90
        and
        high_validity >= 90
        and
        low_validity >= 90
        and
        event_validity >= 90
        and
        protected_validity >= 90
    )

    return {
        "validation_score":
            validation_score,

        "status":
            status,

        "checks":
            checks,

        "swing_high_validity":
            round(
                high_validity,
                1
            ),

        "swing_low_validity":
            round(
                low_validity,
                1
            ),

        "event_validity":
            round(
                event_validity,
                1
            ),

        "protected_level_validity":
            round(
                protected_validity,
                1
            ),

        "bias_consistency":
            round(
                bias_consistency,
                1
            ),

        "ready_for_next_step":
            ready_for_next_step
    }

# ============================================================
# STRUCTURAL CHART ANNOTATION
# ============================================================

def annotate_candles(
    image,
    candles,
    spacing_analysis=None,
    sequence_analysis=None
):

    annotated = image.copy()

    # ========================================================
    # 1. CANDLE ANNOTATIONS
    # ========================================================

    for index, candle in enumerate(
        candles,
        start=1
    ):

        x = int(candle["x"])
        y = int(candle["y"])
        w = int(candle["width"])
        h = int(candle["height"])

        # ----------------------------------------------------
        # Candle colour
        # ----------------------------------------------------

        if candle["color"] == "GREEN":

            color = (
                0,
                255,
                0
            )

        else:

            color = (
                255,
                60,
                60
            )

        # ----------------------------------------------------
        # Candle bounding box
        # ----------------------------------------------------

        cv2.rectangle(
            annotated,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        # ----------------------------------------------------
        # Candle number
        # ----------------------------------------------------

        cv2.putText(
            annotated,
            str(index),
            (
                x,
                max(
                    15,
                    y - 5
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA
        )

        # ----------------------------------------------------
        # Confidence
        # ----------------------------------------------------

        confidence_text = (
            f"{candle['confidence']:.0f}%"
        )

        cv2.putText(
            annotated,
            confidence_text,
            (
                x,
                min(
                    image.shape[0] - 5,
                    y + h + 14
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA
        )

    # ========================================================
    # 2. SWING STRUCTURE
    # ========================================================

    if sequence_analysis:

        swing_highs = sequence_analysis.get(
            "swing_highs",
            []
        )

        swing_lows = sequence_analysis.get(
            "swing_lows",
            []
        )

        # ----------------------------------------------------
        # SWING HIGHS
        # ----------------------------------------------------

        for swing in swing_highs:

            swing_index = int(
                swing["index"]
            )

            if swing_index >= len(candles):
                continue

            candle = candles[
                swing_index
            ]

            x = int(
                candle["x"]
                + candle["width"] / 2
            )

            y = int(
                swing["price"]
            )

            structure = swing.get(
                "structure",
                "UNKNOWN"
            )

            # Ignore unreliable classifications
            if structure in (
                "UNKNOWN",
                "EQUAL HIGH"
            ):
                continue

            # Structure label
            cv2.putText(
                annotated,
                structure,
                (
                    max(5, x - 12),
                    max(18, y - 12)
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            # Small marker
            cv2.circle(
                annotated,
                (x, y),
                4,
                (255, 255, 255),
                -1
            )

        # ----------------------------------------------------
        # SWING LOWS
        # ----------------------------------------------------

        for swing in swing_lows:

            swing_index = int(
                swing["index"]
            )

            if swing_index >= len(candles):
                continue

            candle = candles[
                swing_index
            ]

            x = int(
                candle["x"]
                + candle["width"] / 2
            )

            y = int(
                swing["price"]
            )

            structure = swing.get(
                "structure",
                "UNKNOWN"
            )

            # Ignore unreliable classifications
            if structure in (
                "UNKNOWN",
                "EQUAL LOW"
            ):
                continue

            # Structure label
            cv2.putText(
                annotated,
                structure,
                (
                    max(5, x - 12),
                    min(
                        image.shape[0] - 10,
                        y + 22
                    )
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            # Small marker
            cv2.circle(
                annotated,
                (x, y),
                4,
                (255, 255, 255),
                -1
            )

    # ========================================================
    # 3. BOS / CHoCH LEVELS
    # ========================================================

    if sequence_analysis:

        bos_events = sequence_analysis.get(
            "bos_choch_events",
            []
        )

        for event in bos_events:

            candle_index = int(
                event["candle_index"]
            )

            level_index = int(
                event["level_index"]
            )

            level_price = int(
                event["level_price"]
            )

            event_name = event.get(
                "event",
                "STRUCTURE"
            )

            # ------------------------------------------------
            # Safety checks
            # ------------------------------------------------

            if candle_index >= len(candles):
                continue

            if level_index >= len(candles):
                continue

            # ------------------------------------------------
            # X positions
            # ------------------------------------------------

            event_candle = candles[
                candle_index
            ]

            level_candle = candles[
                level_index
            ]

            event_x = int(
                event_candle["x"]
                + event_candle["width"] / 2
            )

            level_x = int(
                level_candle["x"]
                + level_candle["width"] / 2
            )

            # ------------------------------------------------
            # Event colour
            # ------------------------------------------------

            if event["direction"] == "BULLISH":

                event_color = (
                    0,
                    255,
                    0
                )

            else:

                event_color = (
                    255,
                    80,
                    80
                )

            # ------------------------------------------------
            # Structural level line
            #
            # Draw from the originating swing to the
            # candle that broke the level.
            # ------------------------------------------------

            cv2.line(
                annotated,
                (
                    level_x,
                    level_price
                ),
                (
                    event_x,
                    level_price
                ),
                event_color,
                2
            )

            # ------------------------------------------------
            # Vertical marker at breaking candle
            # ------------------------------------------------

            cv2.line(
                annotated,
                (
                    event_x,
                    max(
                        0,
                        level_price - 15
                    )
                ),
                (
                    event_x,
                    min(
                        image.shape[0] - 1,
                        level_price + 15
                    )
                ),
                event_color,
                2
            )

            # ------------------------------------------------
            # Event label
            # ------------------------------------------------

            label = (
                f"{event_name}"
            )

            label_y = (
                level_price - 20
                if event["direction"] == "BULLISH"
                else
                level_price + 35
            )

            label_y = max(
                18,
                min(
                    image.shape[0] - 8,
                    label_y
                )
            )

            cv2.putText(
                annotated,
                label,
                (
                    max(
                        5,
                        event_x - 45
                    ),
                    label_y
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                event_color,
                2,
                cv2.LINE_AA
            )

            # ------------------------------------------------
            # Level information
            # ------------------------------------------------

            level_label = (
                f"L{level_index} "
                f"{level_price:.0f}"
            )

            cv2.putText(
                annotated,
                level_label,
                (
                    max(
                        5,
                        level_x
                    ),
                    max(
                        18,
                        level_price - 5
                    )
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                event_color,
                1,
                cv2.LINE_AA
            )

    # ========================================================
    # 4. POSSIBLE MISSING CANDLES
    # ========================================================

    if spacing_analysis:

        for candidate in spacing_analysis.get(
            "possible_missing",
            []
        ):

            estimated_x = int(
                candidate["estimated_x"]
            )

            confidence = candidate[
                "confidence"
            ]

            marker_color = (
                255,
                255,
                0
            )

            # Vertical marker
            cv2.line(
                annotated,
                (
                    estimated_x,
                    0
                ),
                (
                    estimated_x,
                    image.shape[0]
                ),
                marker_color,
                1
            )

            label = (
                "POSSIBLE MISSING "
                f"{confidence:.0f}%"
            )

            cv2.putText(
                annotated,
                label,
                (
                    max(
                        5,
                        estimated_x - 80
                    ),
                    18
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                marker_color,
                1,
                cv2.LINE_AA
            )

    return annotated
# ============================================================
# SIGNAL / UPLOAD LAYOUT
# ============================================================

top_signal_col, top_upload_col = st.columns(
    [1, 1],
    gap="large"
)

with top_signal_col:

    st.header(
        "1️⃣3️⃣ Trade Setup / Confluence Diagnostic"
    )

    st.subheader("🎯 Signal")

    signal_placeholder = st.empty()
    signal_details_placeholder = st.empty()

    # --------------------------------------------------------
    # INITIAL STATE — BEFORE CANDLE DETECTION
    # --------------------------------------------------------

    with signal_placeholder.container():

        st.info(
            "⏳ Waiting for candle detection..."
        )

    with signal_details_placeholder.container():

        st.caption(
            "Signal analysis will appear after "
            "candle detection is completed."
        )

with top_upload_col:

    st.header(
        "1️⃣ Upload Chart"
    )

    uploaded = st.file_uploader(
        "Upload your Pocket Option chart",
        type=[
            "png",
            "jpg",
            "jpeg"
        ]
    )


if uploaded is None:

    st.info(
        "Upload a screenshot to begin."
    )

    st.stop()

image = load_image(
    uploaded
)

h, w = image.shape[:2]

st.write(
    f"**Image size:** {w} × {h} px"
)

# ============================================================
# CROP
# ============================================================

st.header("2️⃣ Chart Region")

st.caption(
    "Manually crop out trading controls and indicators "
    "that are not part of the candle chart."
)

with st.expander(
    "⚙️ Adjust chart crop",
    expanded=False
):

    left = st.slider(
        "Left",
        0,
        w - 1,
        min(
            34,
            w - 1
        )
    )

    right = st.slider(
        "Right",
        1,
        w,
        min(
            1164,
            w
        )
    )

    top = st.slider(
        "Top",
        0,
        h - 1,
        min(
            122,
            h - 1
        )
    )

    bottom = st.slider(
        "Bottom",
        1,
        h,
        min(
            734,
            h
        )
    )

chart = crop_chart(
    image,
    left,
    right,
    top,
    bottom
)

st.image(
    chart,
    caption="Chart region used by detector",
    use_container_width=True
)

# ============================================================
# DETECTION
# ============================================================

st.header(
    "3️⃣ Vision Diagnostic"
)

if st.button(
    "👁️ Detect & Reconstruct Candles",
    type="primary"
):

    (
        candles,
        green_mask,
        red_mask,
        components,
        all_candles
    ) = detect_candles(
        chart
    )

    spacing_analysis = (
        analyze_spacing(candles)
    )

    # ========================================================
    # V2.4 SEQUENCE VALIDATION
    # ========================================================

    sequence_analysis = (
        analyze_candle_sequence(candles)
    )

    # ========================================================
    # STORE RESULTS
    # ========================================================

    st.session_state["candles"] = candles

    st.session_state["all_candles"] = all_candles

    st.session_state["green_mask"] = green_mask

    st.session_state["red_mask"] = red_mask

    st.session_state["components"] = components

    st.session_state["spacing_analysis"] = (
        spacing_analysis
    )

    st.session_state["sequence_analysis"] = (
        sequence_analysis
    )

# ============================================================
# RESULTS
# ============================================================

if "candles" in st.session_state:

    candles = st.session_state[
        "candles"
    ]

    all_candles = st.session_state[
        "all_candles"
    ]

    green_mask = st.session_state[
        "green_mask"
    ]

    red_mask = st.session_state[
        "red_mask"
    ]

    components = st.session_state[
        "components"
    ]

    spacing_analysis = st.session_state[
        "spacing_analysis"
    ]


    sequence_analysis = st.session_state[
        "sequence_analysis"
    ]
    
    # ========================================================
    # DETECTION RESULT
    # ========================================================

    st.header(
        "4️⃣ Detection Result"
    )

    green_count = sum(
        c["color"] == "GREEN"
        for c in candles
    )

    red_count = sum(
        c["color"] == "RED"
        for c in candles
    )

    rejected_count = sum(
        c["validation"] == "Rejected"
        for c in all_candles
    )

    possible_missing_count = len(
        spacing_analysis[
            "possible_missing"
        ]
    )

    col1, col2, col3, col4, col5 = (
        st.columns(5)
    )

    col1.metric(
        "Confirmed Candles",
        len(candles)
    )

    col2.metric(
        "Green",
        green_count
    )

    col3.metric(
        "Red",
        red_count
    )

    col4.metric(
        "Rejected",
        rejected_count
    )

    col5.metric(
        "Possible Missing",
        possible_missing_count
    )

    # ========================================================
    # ANNOTATED IMAGE
    # ========================================================

    st.header(
        "5️⃣ What the Computer Thinks Are Candles"
    )

    annotated = annotate_candles(
        chart,
        candles,
        spacing_analysis,
        sequence_analysis
    )

    st.image(
        annotated,
        use_container_width=True
    )

    st.caption(
        "Green/red boxes are detected candles. "
        "Confidence is shown below each candle. "
        "Yellow lines indicate high-confidence possible "
        "missing candles based on gap periodicity, "
        "neighbor spacing, and candle-width consistency."
    )

    # ========================================================
    # MASKS
    # ========================================================

    st.header(
        "6️⃣ Color Segmentation"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            green_mask,
            caption="Green mask",
            use_container_width=True
        )

    with col2:

        st.image(
            red_mask,
            caption="Red mask",
            use_container_width=True
        )


    # ========================================================
    # CANDLE DATA
    # ========================================================

    st.header(
        "7️⃣ Reconstructed Candle Data"
    )

    if candles:

        df = pd.DataFrame(
            candles
        )

        df.insert(
            0,
            "Candle",
            range(
                1,
                len(df) + 1
            )
        )

        # Round numerical values
        for column in [
            "body_ratio",
            "wick_ratio",
            "aspect_ratio",
            "color_confidence",
            "geometry_score",
            "detection_score",
            "structure_score",
            "confidence"
        ]:

            if column in df.columns:

                df[column] = df[
                    column
                ].round(2)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "OHLC values are currently PIXEL coordinates, "
            "not actual market prices."
        )

    else:

        st.warning(
            "No candles survived the validation filters."
        )

    # ========================================================
    # SPACING ANALYSIS
    # ========================================================

    st.header(
        "8️⃣ Candle Spacing"
    )

    if spacing_analysis[
        "median"
    ] is not None:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Median Spacing",
            f"{spacing_analysis['median']:.2f} px"
        )

        col2.metric(
            "Minimum Spacing",
            f"{spacing_analysis['minimum']:.2f} px"
        )

        col3.metric(
            "Maximum Spacing",
            f"{spacing_analysis['maximum']:.2f} px"
        )

        spacing_df = pd.DataFrame(
            spacing_analysis[
                "rows"
            ]
        )

        st.dataframe(
            spacing_df,
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # Missing candidates
        # ----------------------------------------------------

        if spacing_analysis[
            "possible_missing"
        ]:

            st.warning(
                "Strong spacing anomalies detected. "
                "These are possible missing candles, "
                "not confirmed missing candles."
            )

            missing_df = pd.DataFrame(
                spacing_analysis[
                    "possible_missing"
                ]
            )

            st.dataframe(
                missing_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.success(
                "No strong evidence of missing candles "
                "was found in the detected sequence."
            )

    else:

        st.info(
            "At least three candles are required "
            "for spacing analysis."
        )


    # ========================================================
    # QUALITY SUMMARY
    # ========================================================

    st.header(
        "9️⃣ Detection Quality"
    )

    if candles:

        confidence = np.array([
            c["confidence"]
            for c in candles
        ])

        geometry = np.array([
            c["geometry_score"]
            for c in candles
        ])

        color_scores = np.array([
            c["color_confidence"]
            for c in candles
        ])

        structure = np.array([
            c["structure_score"]
            for c in candles
        ])

        average_confidence = np.mean(
            confidence
        )

        average_geometry = np.mean(
            geometry
        )

        average_color = np.mean(
            color_scores
        )

        average_structure = np.mean(
            structure
        )

        high_confidence = np.sum(
            confidence >= 80
        )

        review_count = np.sum(
            (confidence >= 60)
            & (confidence < 80)
        )

        low_confidence = np.sum(
            confidence < 60
        )

        col1, col2, col3, col4 = (
            st.columns(4)
        )

        col1.metric(
            "Average Confidence",
            f"{average_confidence:.1f}%"
        )

        col2.metric(
            "Average Geometry",
            f"{average_geometry:.1f}%"
        )

        col3.metric(
            "Average Structure",
            f"{average_structure:.1f}%"
        )

        col4.metric(
            "High Confidence",
            int(high_confidence)
        )

        st.write(
            f"**Average colour confidence:** "
            f"{average_color:.1f}%"
        )

        st.write(
            f"**Review candidates:** "
            f"{int(review_count)}"
        )

        st.write(
            f"**Low-confidence candidates:** "
            f"{int(low_confidence)}"
        )

        if average_confidence >= 85:

            st.success(
                "Detection quality is strong. "
                "Continue validating against additional screenshots."
            )

        elif average_confidence >= 70:

            st.warning(
                "Detection is usable for diagnostics, "
                "but still requires validation."
            )

        else:

            st.error(
                "Detection quality is weak. "
                "Do NOT proceed to signal generation."
            )

    else:

        st.error(
            "No accepted candles are available "
            "for quality analysis."
        )

    # ============================================================
    # SEQUENCE VALIDATION
    # ============================================================
    
    st.header(
        "1️⃣1️⃣ Candle Sequence Validation"
    )
    
    if "sequence_analysis" in st.session_state:
    
        sequence = st.session_state[
            "sequence_analysis"
        ]
    
        # --------------------------------------------------------
        # TOP METRICS
        # --------------------------------------------------------
    
        col1, col2, col3, col4 = st.columns(4)
    
        col1.metric(
            "Sequence Integrity",
            f"{sequence['sequence_integrity']:.1f}%"
        )
    
        col2.metric(
            "OHLC Validity",
            f"{sequence['ohlc_validity']:.1f}%"
        )
    
        col3.metric(
            "Spacing Consistency",
            f"{sequence['spacing_consistency']:.1f}%"
        )
    
        col4.metric(
            "Duplicate Centres",
            sequence["duplicate_centers"]
        )
    
        st.divider()
    
        # --------------------------------------------------------
        # STRUCTURE
        # --------------------------------------------------------
    
        st.subheader(
            "Market Structure Diagnostic"
        )
    
        col1, col2, col3, col4 = st.columns(4)
    
        col1.metric(
            "Higher Highs",
            sequence["higher_highs"]
        )
    
        col2.metric(
            "Higher Lows",
            sequence["higher_lows"]
        )
    
        col3.metric(
            "Lower Highs",
            sequence["lower_highs"]
        )
    
        col4.metric(
            "Lower Lows",
            sequence["lower_lows"]
        )
    
        st.write(
            f"**Current Trend:** "
            f"`{sequence['trend']}`"
        )
    
        st.write(
            f"**Current Structure:** "
            f"`{sequence['current_structure']}`"
        )

        st.subheader("Swing Structure Diagnostic")

        swing_highs = sequence_analysis.get(
            "swing_highs",
            []
        )
        
        swing_lows = sequence_analysis.get(
            "swing_lows",
            []
        )
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                "Swing Highs",
                len(swing_highs)
            )
        
        with col2:
            st.metric(
                "Swing Lows",
                len(swing_lows)
            )
        
        if swing_highs:
            swing_high_df = pd.DataFrame(
                swing_highs
            )
        
            st.write("Detected Swing Highs")
            st.dataframe(
                swing_high_df,
                use_container_width=True,
                hide_index=True
            )
        
        if swing_lows:
            swing_low_df = pd.DataFrame(
                swing_lows
            )
        
            st.write("Detected Swing Lows")
            st.dataframe(
                swing_low_df,
                use_container_width=True,
                hide_index=True
            )
        
                # ========================================================
        # BOS / CHoCH DIAGNOSTIC
        # ========================================================

        st.subheader(
            "BOS / CHoCH Diagnostic"
        )

        bos_events = sequence.get(
            "bos_choch_events",
            []
        )

        bos_bias = sequence.get(
            "bos_choch_bias",
            "UNKNOWN"
        )

        last_event = sequence.get(
            "last_bos_choch",
            None
        )

        # --------------------------------------------------------
        # CURRENT STRUCTURAL BIAS
        # --------------------------------------------------------

        st.write(
            f"**Structural Bias:** `{bos_bias}`"
        )

        # --------------------------------------------------------
        # LAST EVENT
        # --------------------------------------------------------

        if last_event:

            st.write(
                f"**Latest Event:** "
                f"`{last_event['event']}`"
            )

            st.write(
                f"**Candle Index:** "
                f"`{last_event['candle_index']}`"
            )

            st.write(
                f"**Price Coordinate:** "
                f"`{last_event['price']}`"
            )

        else:

            st.info(
                "No BOS or CHoCH detected yet."
            )

        # --------------------------------------------------------
        # EVENT TABLE
        # --------------------------------------------------------

        if bos_events:

            bos_df = pd.DataFrame(
                bos_events
            )

            st.write(
                "Detected BOS / CHoCH Events"
            )

            st.dataframe(
                bos_df,
                use_container_width=True,
                hide_index=True
            )

        # ========================================================
        # STEP 9 — STRUCTURE VALIDATION
        # ========================================================
        
        st.subheader(
            "9️⃣ Structure Validation"
        )
        
        structure_validation = sequence.get(
            "structure_validation",
            None
        )
        
        if structure_validation:
        
            # ----------------------------------------------------
            # TOP METRICS
            # ----------------------------------------------------
        
            col1, col2, col3, col4 = st.columns(4)
        
            col1.metric(
                "Structure Quality",
                f"{structure_validation['validation_score']:.1f}%"
            )
        
            col2.metric(
                "Swing High Validity",
                f"{structure_validation['swing_high_validity']:.1f}%"
            )
        
            col3.metric(
                "Swing Low Validity",
                f"{structure_validation['swing_low_validity']:.1f}%"
            )
        
            col4.metric(
                "BOS / CHoCH Validity",
                f"{structure_validation['event_validity']:.1f}%"
            )
        
            # ----------------------------------------------------
            # SECOND ROW
            # ----------------------------------------------------
        
            col1, col2, col3 = st.columns(3)
        
            col1.metric(
                "Protected Levels",
                f"{structure_validation['protected_level_validity']:.1f}%"
            )
        
            col2.metric(
                "Bias Consistency",
                f"{structure_validation['bias_consistency']:.1f}%"
            )
        
            col3.metric(
                "Status",
                structure_validation["status"]
            )
        
            st.divider()
        
            # ----------------------------------------------------
            # VALIDATION CHECKS
            # ----------------------------------------------------
        
            st.write(
                "**Validation Checks**"
            )
        
            validation_df = pd.DataFrame(
                structure_validation["checks"]
            )
        
            st.dataframe(
                validation_df,
                use_container_width=True,
                hide_index=True
            )
        
            # ----------------------------------------------------
            # FINAL INTERPRETATION
            # ----------------------------------------------------
        
            if structure_validation[
                "ready_for_next_step"
            ]:
        
                st.success(
                    "Structure validation passed. "
                    "The current swing and BOS / CHoCH "
                    "structure is internally consistent "
                    "enough to proceed to the next diagnostic stage."
                )
        
            elif structure_validation[
                "validation_score"
            ] >= 85:
        
                st.warning(
                    "Structure is usable for diagnostics, "
                    "but some structural inconsistencies "
                    "remain. Do not generate trading signals yet."
                )
        
            else:
        
                st.error(
                    "Structure validation failed. "
                    "Do NOT proceed to signal generation."
                )
        
        else:
        
            st.info(
                "Structure validation is not available."
            )
        # --------------------------------------------------------
        # CURRENT CANDLE
        # --------------------------------------------------------
    
        st.subheader(
            "Current Candle"
        )
    
        col1, col2, col3, col4 = st.columns(4)
    
        col1.metric(
            "Direction",
            sequence["current_direction"]
        )
    
        col2.metric(
            "Body",
            f"{sequence['body_percentage']:.1f}%"
        )
    
        col3.metric(
            "Upper Wick",
            f"{sequence['upper_wick_percentage']:.1f}%"
        )
    
        col4.metric(
            "Lower Wick",
            f"{sequence['lower_wick_percentage']:.1f}%"
        )
    
        st.write(
            f"**Detection confidence:** "
            f"{sequence['current_confidence']:.1f}%"
        )

        # --------------------------------------------------------
        # INTERPRETATION
        # --------------------------------------------------------
    
        if sequence["sequence_integrity"] >= 95:
    
            st.success(
                "The reconstructed candle sequence "
                "is internally consistent."
            )
    
        elif sequence["sequence_integrity"] >= 85:
    
            st.warning(
                "The sequence is usable, but some "
                "structural inconsistencies remain."
            )
    
        else:
    
            st.error(
                "The sequence is not reliable enough "
                "for predictive analysis."
            )

    # ============================================================
    # 11️⃣ MARKET STATE DIAGNOSTIC
    # ============================================================
    
    st.header(
        "Step 11 — Market State Diagnostic"
    )
    
    if "sequence_analysis" in st.session_state:
    
        sequence = st.session_state[
            "sequence_analysis"
        ]
    
        # --------------------------------------------------------
        # EXTRACT STRUCTURAL INFORMATION
        # --------------------------------------------------------
    
        structural_bias = sequence.get(
            "structural_bias",
            sequence.get("bos_choch_bias", "UNKNOWN")
        )
    
        current_structure = sequence.get(
            "swing_current_structure",
            sequence.get("current_structure", "UNKNOWN")
        )
    
        current_direction = sequence.get(
            "current_direction",
            "UNKNOWN"
        )
    
        last_event = sequence.get(
            "last_bos_choch",
            None
        )
    
        swing_highs = sequence.get(
            "swing_highs",
            []
        )
    
        swing_lows = sequence.get(
            "swing_lows",
            []
        )
    
        # --------------------------------------------------------
        # DETERMINE LATEST STRUCTURAL EVENT
        # --------------------------------------------------------
    
        if last_event:
    
            latest_event = last_event.get(
                "event",
                "NONE"
            )
    
            latest_event_index = last_event.get(
                "candle_index",
                None
            )
    
        else:
    
            latest_event = "NONE"
            latest_event_index = None
    
        # --------------------------------------------------------
        # STRUCTURE DECISION TRACE
        # --------------------------------------------------------

        st.subheader("Structure Decision Trace")

        latest_high = swing_highs[-1] if swing_highs else None
        latest_low = swing_lows[-1] if swing_lows else None

        trace_col1, trace_col2, trace_col3 = st.columns(3)

        trace_col1.write(
            f"**Latest Swing High:** `{latest_high.get('structure', 'NONE') if latest_high else 'NONE'}`"
        )

        trace_col2.write(
            f"**Latest Swing Low:** `{latest_low.get('structure', 'NONE') if latest_low else 'NONE'}`"
        )

        trace_col3.write(
            f"**Current Swing Sequence:** `{sequence.get('structural_sequence', 'UNKNOWN')}`"
        )

        st.write(
            f"**Confirmed BOS Bias:** `{sequence.get('bos_choch_bias', 'UNKNOWN')}`"
        )

        st.write(
            f"**Latest Event:** `{latest_event}`"
        )

        st.write(
            f"**Transition Bias:** `{sequence.get('transition_bias', 'NONE')}`"
        )

        st.write(
            f"**Current Structural Bias:** `{sequence.get('structural_bias', 'UNKNOWN')}`"
        )

        # --------------------------------------------------------
        # STRUCTURAL STATE
        # --------------------------------------------------------
    
        if structural_bias == "BULLISH":
    
            if latest_event == "BULLISH BOS":
    
                market_state = (
                    "BULLISH CONTINUATION"
                )
    
            elif latest_event == "BULLISH CHoCH":
    
                market_state = (
                    "BULLISH STRUCTURAL SHIFT"
                )
    
            else:
    
                market_state = (
                    "BULLISH STRUCTURE"
                )
    
        elif structural_bias == "BEARISH":
    
            if latest_event == "BEARISH BOS":
    
                market_state = (
                    "BEARISH CONTINUATION"
                )
    
            elif latest_event == "BEARISH CHoCH":
    
                market_state = (
                    "BEARISH STRUCTURAL SHIFT"
                )
    
            else:
    
                market_state = (
                    "BEARISH STRUCTURE"
                )
    
        else:
    
            market_state = (
                "UNDEFINED / MIXED"
            )
    
        # --------------------------------------------------------
        # STRUCTURAL CONFIRMATION
        # --------------------------------------------------------
    
        # IMPORTANT: confirmation must use the MOST RECENT
        # swing structure, not lifetime HH/HL/LH/LL counts.
        # Historical bullish swings must not confirm a bearish
        # current bias (and vice versa).
        latest_high_structure = (
            swing_highs[-1].get("structure", "")
            if swing_highs
            else ""
        )

        latest_low_structure = (
            swing_lows[-1].get("structure", "")
            if swing_lows
            else ""
        )

        bullish_structure = (
            latest_high_structure == "HH"
            and
            latest_low_structure == "HL"
        )

        bearish_structure = (
            latest_high_structure == "LH"
            and
            latest_low_structure == "LL"
        )
    
        if (
            structural_bias == "BULLISH"
            and bullish_structure
        ):
    
            structure_confirmation = (
                "CONFIRMED BULLISH"
            )
    
        elif (
            structural_bias == "BEARISH"
            and bearish_structure
        ):
    
            structure_confirmation = (
                "CONFIRMED BEARISH"
            )
    
        elif structural_bias == "UNKNOWN":
    
            structure_confirmation = (
                "INSUFFICIENT STRUCTURE"
            )
    
        else:
    
            structure_confirmation = (
                "STRUCTURAL CONFLICT"
            )
    
        # --------------------------------------------------------
        # CURRENT CANDLE RELATIONSHIP
        # --------------------------------------------------------
    
        if (
            structural_bias == "BULLISH"
            and
            current_direction == "GREEN"
        ):
    
            candle_alignment = (
                "ALIGNED WITH BIAS"
            )
    
        elif (
            structural_bias == "BEARISH"
            and
            current_direction == "RED"
        ):
    
            candle_alignment = (
                "ALIGNED WITH BIAS"
            )
    
        elif (
            structural_bias in (
                "BULLISH",
                "BEARISH"
            )
        ):
    
            candle_alignment = (
                "COUNTER-DIRECTION CANDLE"
            )
    
        else:
    
            candle_alignment = (
                "NO CLEAR ALIGNMENT"
            )
    
        # --------------------------------------------------------
        # DISPLAY
        # --------------------------------------------------------
    
        col1, col2, col3, col4 = st.columns(4)
    
        col1.metric(
            "Market State",
            market_state
        )
    
        col2.metric(
            "Structural Bias",
            structural_bias
        )
    
        col3.metric(
            "Structure",
            structure_confirmation
        )
    
        col4.metric(
            "Candle Alignment",
            candle_alignment
        )
    
        st.divider()
    
        # --------------------------------------------------------
        # STRUCTURAL DETAILS
        # --------------------------------------------------------
    
        st.subheader(
            "Structural Interpretation"
        )
    
        st.write(
            f"**Current Structure:** "
            f"`{current_structure}`"
        )
    
        st.write(
            f"**Latest Structural Event:** "
            f"`{latest_event}`"
        )
    
        if latest_event_index is not None:
    
            st.write(
                f"**Event Candle:** "
                f"`{latest_event_index}`"
            )
    
        st.write(
            f"**Current Candle:** "
            f"`{current_direction}`"
        )
    
        # --------------------------------------------------------
        # STRUCTURE QUALITY
        # --------------------------------------------------------
    
        structure_quality = (
            sequence.get(
                "sequence_integrity",
                0.0
            )
        )
    
        st.write(
            f"**Structure Quality:** "
            f"`{structure_quality:.1f}%`"
        )
    
        # --------------------------------------------------------
        # FINAL DIAGNOSTIC MESSAGE
        # --------------------------------------------------------
    
        if (
            structure_quality >= 95
            and
            structure_confirmation
            in (
                "CONFIRMED BULLISH",
                "CONFIRMED BEARISH"
            )
            and
            candle_alignment
            == "ALIGNED WITH BIAS"
        ):
    
            st.success(
                "The current market structure, "
                "structural bias, and current candle "
                "are aligned."
            )
    
        elif structure_quality >= 95:
    
            st.warning(
                "Structure is well reconstructed, "
                "but the current candle is not fully "
                "aligned with the prevailing structural bias."
            )
    
        else:
    
            st.error(
                "Structure quality is not strong enough "
                "for higher-level interpretation."
            )
    
    else:
    
        st.info(
            "Market state cannot be evaluated until "
            "sequence analysis is available."
        )
    
    # ============================================================
    # 1️⃣2️⃣ CURRENT CANDLE CONTEXT
    # ============================================================
    
    st.header("Step 12 — Current Candle Context")
    
    if "sequence_analysis" in st.session_state:
    
        sequence = st.session_state["sequence_analysis"]
    
        # --------------------------------------------------------
        # CURRENT CANDLE DATA
        # --------------------------------------------------------
    
        current_direction = sequence.get(
            "current_direction",
            "UNKNOWN"
        )
    
        body_percentage = sequence.get(
            "body_percentage",
            0.0
        )
    
        upper_wick_percentage = sequence.get(
            "upper_wick_percentage",
            0.0
        )
    
        lower_wick_percentage = sequence.get(
            "lower_wick_percentage",
            0.0
        )
    
        current_confidence = sequence.get(
            "current_confidence",
            0.0
        )
    
        structural_bias = sequence.get(
            "structural_bias",
            sequence.get("bos_choch_bias", "UNKNOWN")
        )
    
        # --------------------------------------------------------
        # CURRENT CANDLE STRENGTH
        # --------------------------------------------------------
    
        if body_percentage >= 70:
    
            candle_strength = "STRONG"
    
        elif body_percentage >= 40:
    
            candle_strength = "MODERATE"
    
        elif body_percentage >= 20:
    
            candle_strength = "WEAK"
    
        else:
    
            candle_strength = "VERY WEAK"
    
        # --------------------------------------------------------
        # WICK CHARACTER
        # --------------------------------------------------------
    
        if (
            upper_wick_percentage >= 40
            and
            upper_wick_percentage > lower_wick_percentage
        ):
    
            wick_character = "UPPER-WICK REJECTION"
    
        elif (
            lower_wick_percentage >= 40
            and
            lower_wick_percentage > upper_wick_percentage
        ):
    
            wick_character = "LOWER-WICK REJECTION"
    
        elif (
            upper_wick_percentage >= 30
            and
            lower_wick_percentage >= 30
        ):
    
            wick_character = "TWO-SIDED REJECTION"
    
        else:
    
            wick_character = "NO MAJOR REJECTION"
    
        # --------------------------------------------------------
        # CANDLE / STRUCTURE RELATIONSHIP
        # --------------------------------------------------------
    
        if (
            structural_bias == "BULLISH"
            and
            current_direction == "GREEN"
        ):
    
            structural_relationship = (
                "CANDLE SUPPORTS BULLISH STRUCTURE"
            )
    
        elif (
            structural_bias == "BEARISH"
            and
            current_direction == "RED"
        ):
    
            structural_relationship = (
                "CANDLE SUPPORTS BEARISH STRUCTURE"
            )
    
        elif (
            structural_bias == "BULLISH"
            and
            current_direction == "RED"
        ):
    
            structural_relationship = (
                "BEARISH CANDLE AGAINST BULLISH STRUCTURE"
            )
    
        elif (
            structural_bias == "BEARISH"
            and
            current_direction == "GREEN"
        ):
    
            structural_relationship = (
                "BULLISH CANDLE AGAINST BEARISH STRUCTURE"
            )
    
        else:
    
            structural_relationship = (
                "STRUCTURAL RELATIONSHIP UNDEFINED"
            )
    
        # --------------------------------------------------------
        # MOMENTUM INTERPRETATION
        # --------------------------------------------------------
    
        if (
            candle_strength == "STRONG"
            and
            wick_character == "NO MAJOR REJECTION"
        ):
    
            momentum_state = "STRONG DIRECTIONAL MOMENTUM"
    
        elif candle_strength == "STRONG":
    
            momentum_state = "STRONG MOVE WITH REJECTION"
    
        elif candle_strength == "MODERATE":
    
            momentum_state = "MODERATE MOMENTUM"
    
        elif candle_strength in (
            "WEAK",
            "VERY WEAK"
        ):
    
            momentum_state = "LOW MOMENTUM"
    
        else:
    
            momentum_state = "UNDEFINED"
    
        # --------------------------------------------------------
        # DISPLAY PRIMARY METRICS
        # --------------------------------------------------------
    
        col1, col2, col3, col4 = st.columns(4)
    
        col1.metric(
            "Direction",
            current_direction
        )
    
        col2.metric(
            "Candle Strength",
            candle_strength
        )
    
        col3.metric(
            "Wick Character",
            wick_character
        )
    
        col4.metric(
            "Detection Confidence",
            f"{current_confidence:.1f}%"
        )
    
        st.divider()
    
        # --------------------------------------------------------
        # CANDLE PROPORTIONS
        # --------------------------------------------------------
    
        st.subheader("Candle Composition")
    
        col1, col2, col3 = st.columns(3)
    
        col1.metric(
            "Body",
            f"{body_percentage:.1f}%"
        )
    
        col2.metric(
            "Upper Wick",
            f"{upper_wick_percentage:.1f}%"
        )
    
        col3.metric(
            "Lower Wick",
            f"{lower_wick_percentage:.1f}%"
        )
    
        st.divider()
    
        # --------------------------------------------------------
        # INTERPRETATION
        # --------------------------------------------------------
    
        st.subheader("Candle Interpretation")
    
        st.write(
            f"**Momentum:** `{momentum_state}`"
        )
    
        st.write(
            f"**Structural Relationship:** "
            f"`{structural_relationship}`"
        )
    
        # --------------------------------------------------------
        # CONTEXT WARNING / CONFIRMATION
        # --------------------------------------------------------
    
        if (
            structural_bias == "BULLISH"
            and
            current_direction == "RED"
        ):
    
            st.warning(
                "The current candle is bearish, "
                "but the validated structural bias remains "
                "bullish. The candle alone does not invalidate "
                "the bullish structure."
            )
    
        elif (
            structural_bias == "BEARISH"
            and
            current_direction == "GREEN"
        ):
    
            st.warning(
                "The current candle is bullish, "
                "but the validated structural bias remains "
                "bearish. The candle alone does not invalidate "
                "the bearish structure."
            )
    
        elif (
            structural_bias == "BULLISH"
            and
            current_direction == "GREEN"
        ):
    
            st.success(
                "The current candle is aligned with "
                "the validated bullish structure."
            )
    
        elif (
            structural_bias == "BEARISH"
            and
            current_direction == "RED"
        ):
    
            st.success(
                "The current candle is aligned with "
                "the validated bearish structure."
            )
    
        else:
    
            st.info(
                "There is not enough information to establish "
                "a candle-to-structure relationship."
            )
    
    else:
    
        st.info(
            "Current candle context cannot be evaluated "
            "until sequence analysis is available."
        )
    

# ============================================================
# PRICE LOCATION ENGINE
# ============================================================
#
# PURPOSE
# -------
# Determine where current price is located relative to:
#
# 1. Confirmed structural swing levels
# 2. Recent local reaction levels
# 3. Current candle interaction with those levels
#
# IMPORTANT
# ---------
# Candle coordinates are IMAGE Y-COORDINATES.
#
# Smaller Y = higher price
# Larger Y   = lower price
#
# Therefore:
#
# Resistance = smaller Y than current price
# Support    = larger Y than current price
#
# This function DOES NOT generate BUY / SELL.
# It only determines PRICE LOCATION.
# ============================================================
    
def analyze_price_location(
    candles,
    swing_highs,
    swing_lows
):
    
    # ========================================================
    # SAFE INPUTS
    # ========================================================

    candles = candles or []
    swing_highs = swing_highs or []
    swing_lows = swing_lows or []

    if len(candles) < 3:

        return {
            "status": "UNAVAILABLE",
            "location": "UNKNOWN",
            "current_price_y": None,
            "current_high_y": None,
            "current_low_y": None,
            "median_candle_range": None,
            "nearest_resistance": None,
            "nearest_support": None,
            "active_resistance": None,
            "active_support": None,
            "structural_resistance": None,
            "structural_support": None,
            "resistance_type": None,
            "support_type": None,
            "distance_to_resistance": None,
            "distance_to_support": None,
            "location_quality": 0.0,
            "current_candle_touches_support": False,
            "current_candle_touches_resistance": False,
            "reasons": [
                "INSUFFICIENT CANDLE DATA"
            ]
        }

    # ========================================================
    # CURRENT CANDLE
    # ========================================================

    current_candle = candles[-1]

    try:

        current_close_y = float(
            current_candle["close"]
        )

        current_high_y = float(
            current_candle["high"]
        )

        current_low_y = float(
            current_candle["low"]
        )

    except Exception:

        return {
            "status": "UNAVAILABLE",
            "location": "UNKNOWN",
            "current_price_y": None,
            "current_high_y": None,
            "current_low_y": None,
            "median_candle_range": None,
            "nearest_resistance": None,
            "nearest_support": None,
            "active_resistance": None,
            "active_support": None,
            "structural_resistance": None,
            "structural_support": None,
            "resistance_type": None,
            "support_type": None,
            "distance_to_resistance": None,
            "distance_to_support": None,
            "location_quality": 0.0,
            "current_candle_touches_support": False,
            "current_candle_touches_resistance": False,
            "reasons": [
                "CURRENT CANDLE COORDINATES UNAVAILABLE"
            ]
        }

    # ========================================================
    # RECENT CANDLE RANGE
    # ========================================================
    #
    # Use completed candles only.
    #
    # This gives us an adaptive measure of normal candle size.
    # ========================================================

    historical_candles = candles[-11:-1]

    ranges = []

    for candle in historical_candles:

        try:

            high_y = float(
                candle["high"]
            )

            low_y = float(
                candle["low"]
            )

            candle_range = abs(
                low_y - high_y
            )

            if candle_range > 0:

                ranges.append(
                    candle_range
                )

        except Exception:

            continue

    if ranges:

        median_range = float(
            np.median(ranges)
        )

    else:

        median_range = 8.0

    median_range = max(
        median_range,
        2.0
    )

    # ========================================================
    # PROXIMITY THRESHOLDS
    # ========================================================
    #
    # These are deliberately conservative.
    #
    # AT    = genuinely close to level
    # NEAR  = approaching level
    # ACTIVE = maximum distance at which a recent level
    #          can still be considered relevant
    # ========================================================

    at_threshold = max(
        median_range * 0.75,
        4.0
    )

    near_threshold = max(
        median_range * 2.0,
        10.0
    )

    active_threshold = max(
        median_range * 3.0,
        15.0
    )

    break_threshold = max(
        median_range * 0.75,
        4.0
    )

    # ========================================================
    # HELPER — CLEAN STRUCTURAL LEVELS
    # ========================================================

    def clean_structural_levels(
        levels,
        level_type
    ):

        cleaned = []

        for level in levels:

            try:

                level_y = float(
                    level.get("price")
                )

                index = level.get(
                    "index",
                    None
                )

                if not np.isfinite(
                    level_y
                ):

                    continue

                cleaned.append({

                    "y":
                        level_y,

                    "index":
                        index,

                    "source":
                        "STRUCTURAL",

                    "level_type":
                        level_type,

                    "strength":
                        3

                })

            except Exception:

                continue

        return cleaned

    # ========================================================
    # STRUCTURAL LEVELS
    # ========================================================

    structural_highs = (
        clean_structural_levels(
            swing_highs,
            "RESISTANCE"
        )
    )

    structural_lows = (
        clean_structural_levels(
            swing_lows,
            "SUPPORT"
        )
    )

    # ========================================================
    # STRUCTURAL RESISTANCE
    # ========================================================

    structural_resistance = []

    for level in structural_highs:

        distance = (
            current_close_y -
            level["y"]
        )

        if distance >= 0:

            level_copy = level.copy()

            level_copy["distance"] = (
                distance
            )

            structural_resistance.append(
                level_copy
            )

    # ========================================================
    # STRUCTURAL SUPPORT
    # ========================================================

    structural_support = []

    for level in structural_lows:

        distance = (
            level["y"] -
            current_close_y
        )

        if distance >= 0:

            level_copy = level.copy()

            level_copy["distance"] = (
                distance
            )

            structural_support.append(
                level_copy
            )

    # ========================================================
    # RECENT LOCAL LEVEL DETECTION
    # ========================================================
    #
    # Detect recent reaction areas rather than requiring a
    # perfect one-candle pivot.
    #
    # A valid recent level requires:
    #
    #   1. A local turning point
    #   2. Nearby candles supporting that turning point
    #   3. Meaningful movement away from the level
    #
    # The reaction is measured over several candles instead
    # of only the candle immediately following the pivot.
    # ========================================================
    
    recent_count = min(
        16,
        len(candles) - 1
    )
    
    recent_candles = candles[
        -recent_count - 1:-1
    ]
    
    active_highs = []
    active_lows = []
    
    if len(recent_candles) >= 5:
    
        for i in range(
            2,
            len(recent_candles) - 2
        ):
    
            try:
    
                # ------------------------------------------------
                # FIVE-CANDLE LOCAL WINDOW
                # ------------------------------------------------
    
                left_2 = recent_candles[i - 2]
                left_1 = recent_candles[i - 1]
                current_bar = recent_candles[i]
                right_1 = recent_candles[i + 1]
                right_2 = recent_candles[i + 2]
    
                left_2_high = float(left_2["high"])
                left_1_high = float(left_1["high"])
                current_high = float(current_bar["high"])
                right_1_high = float(right_1["high"])
                right_2_high = float(right_2["high"])
    
                left_2_low = float(left_2["low"])
                left_1_low = float(left_1["low"])
                current_low = float(current_bar["low"])
                right_1_low = float(right_1["low"])
                right_2_low = float(right_2["low"])
    
            except Exception:
    
                continue
    
            # ====================================================
            # LOCAL HIGH
            # ====================================================
            #
            # Remember:
            # Chart Y increases downward.
            #
            # Therefore a HIGH has a smaller Y coordinate.
            # ====================================================
    
            is_local_high = (
                current_high <= left_1_high
                and
                current_high <= left_2_high
                and
                current_high <= right_1_high
                and
                current_high <= right_2_high
            )
    
            if is_local_high:
    
                # ------------------------------------------------
                # Measure the strongest downward reaction within
                # the next two candles.
                # ------------------------------------------------
    
                reaction_low = max(
                    right_1_high,
                    right_2_high
                )
    
                reaction_move = (
                    reaction_low -
                    current_high
                )
    
                minimum_reaction = max(
                    median_range * 0.50,
                    3.0
                )
    
                if reaction_move >= minimum_reaction:
    
                    active_highs.append({
    
                        "y":
                            current_high,
    
                        "index":
                            i,
    
                        "source":
                            "RECENT LOCAL HIGH",
    
                        "level_type":
                            "RESISTANCE",
    
                        "strength":
                            1,
    
                        "reaction":
                            float(
                                reaction_move
                            )
    
                    })
    
            # ====================================================
            # LOCAL LOW
            # ====================================================
            #
            # A LOW has a larger Y coordinate.
            # ====================================================
    
            is_local_low = (
                current_low >= left_1_low
                and
                current_low >= left_2_low
                and
                current_low >= right_1_low
                and
                current_low >= right_2_low
            )
    
            if is_local_low:
    
                # ------------------------------------------------
                # Measure the strongest upward reaction within
                # the next two candles.
                # ------------------------------------------------
    
                reaction_high = min(
                    right_1_low,
                    right_2_low
                )
    
                reaction_move = (
                    current_low -
                    reaction_high
                )
    
                minimum_reaction = max(
                    median_range * 0.50,
                    3.0
                )
    
                if reaction_move >= minimum_reaction:
    
                    active_lows.append({
    
                        "y":
                            current_low,
    
                        "index":
                            i,
    
                        "source":
                            "RECENT LOCAL LOW",
    
                        "level_type":
                            "SUPPORT",
    
                        "strength":
                            1,
    
                        "reaction":
                            float(
                                reaction_move
                            )
    
                    })

    # ========================================================
    # REMOVE LEVELS TOO CLOSE TO CURRENT CANDLE EXTREMES
    # ========================================================
    #
    # We do NOT want the current candle itself becoming its
    # own support/resistance.
    # ========================================================

    filtered_highs = []

    for level in active_highs:

        distance = abs(
            current_close_y -
            level["y"]
        )

        if distance <= active_threshold:

            filtered_highs.append(
                level
            )

    filtered_lows = []

    for level in active_lows:

        distance = abs(
            current_close_y -
            level["y"]
        )

        if distance <= active_threshold:

            filtered_lows.append(
                level
            )

    active_highs = filtered_highs

    active_lows = filtered_lows

    # ========================================================
    # LEVEL CLUSTERING
    # ========================================================
    #
    # Multiple nearby candles often produce several detections
    # around the same price area.
    #
    # We combine those into one level.
    # ========================================================

    def cluster_levels(
        levels
    ):

        if not levels:

            return []

        tolerance = max(
            median_range * 0.50,
            3.0
        )

        sorted_levels = sorted(
            levels,
            key=lambda x: x["y"]
        )

        clusters = []

        for level in sorted_levels:

            if not clusters:

                clusters.append(
                    [level]
                )

                continue

            last_cluster = (
                clusters[-1]
            )

            cluster_reference = (
                float(
                    np.mean([
                        item["y"]
                        for item in last_cluster
                    ])
                )
            )

            if abs(
                level["y"] -
                cluster_reference
            ) <= tolerance:

                last_cluster.append(
                    level
                )

            else:

                clusters.append(
                    [level]
                )

        result = []

        for cluster in clusters:

            representative = min(
                cluster,
                key=lambda x: abs(
                    x["y"] -
                    np.mean([
                        item["y"]
                        for item in cluster
                    ])
                )
            )

            level = representative.copy()

            level["y"] = float(
                np.mean([
                    item["y"]
                    for item in cluster
                ])
            )

            level["touch_count"] = (
                len(cluster)
            )

            # More repeated detections = stronger level
            level["strength"] = min(
                3,
                len(cluster)
            )

            result.append(
                level
            )

        return result

    active_highs = cluster_levels(
        active_highs
    )

    active_lows = cluster_levels(
        active_lows
    )

    # ========================================================
    # DEVELOPING RESISTANCE FROM CURRENT CANDLE
    # ========================================================
    #
    # The current candle cannot yet be a confirmed swing
    # because it does not have two candles to its right.
    #
    # However, if the current candle has made a meaningful
    # high and price has pulled back from that high, we can
    # treat the high as a DEVELOPING resistance level.
    #
    # This is NOT classified as a confirmed structural level.
    # ========================================================

    developing_resistance = None

    try:

        current_high_distance = (
            current_close_y -
            current_high_y
        )

        if (
            current_high_y <
            current_close_y
            and
            current_high_distance >=
            max(
                median_range * 0.50,
                3.0
            )
            and
            current_high_distance <=
            near_threshold
        ):

            developing_resistance = {

                "y":
                    float(
                        current_high_y
                    ),

                "index":
                    len(candles) - 1,

                "source":
                    "DEVELOPING RESISTANCE",

                "level_type":
                    "RESISTANCE",

                "strength":
                    1,

                "touch_count":
                    1,

                "reaction":
                    float(
                        current_high_distance
                    )
            }

    except Exception:

        developing_resistance = None
    
    # ========================================================
    # ROBUST PRICE LOCATION ENGINE
    # ========================================================
    #
    # IMPORTANT:
    #
    # Smaller Y = higher market price
    # Larger Y  = lower market price
    #
    # Therefore:
    #
    # Resistance = swing high
    # Support    = swing low
    #
    # The engine must NOT assume that a level becomes
    # irrelevant merely because price has crossed it.
    #
    # It must first identify the nearest structural/local
    # levels, then determine whether price is:
    #
    #   AT
    #   NEAR / APPROACHING
    #   BREAKING
    #   ABOVE
    #   BELOW
    #   MID-RANGE
    # ========================================================


    # ========================================================
    # CURRENT / PREVIOUS PRICE
    # ========================================================

    previous_close_y = None

    try:

        if len(candles) >= 2:

            previous_close_y = float(
                candles[-2]["close"]
            )

    except Exception:

        previous_close_y = None


    # --------------------------------------------------------
    # PRICE MOVEMENT
    # --------------------------------------------------------
    #
    # Negative Y movement = price moved UP
    # Positive Y movement = price moved DOWN
    # --------------------------------------------------------

    price_move_y = 0.0

    if previous_close_y is not None:

        price_move_y = (
            current_close_y -
            previous_close_y
        )

    movement_threshold = max(
        median_range * 0.25,
        2.0
    )

    moving_up = (
        price_move_y <
        -movement_threshold
    )

    moving_down = (
        price_move_y >
        movement_threshold
    )


    # ========================================================
    # BUILD ALL RESISTANCE CANDIDATES
    # ========================================================
    #
    # DO NOT FILTER by whether the current price is above
    # or below the level.
    #
    # A broken resistance is still a valid resistance level.
    # ========================================================

    resistance_candidates = []


    # --------------------------------------------------------
    # STRUCTURAL RESISTANCE
    # --------------------------------------------------------

    for level in structural_highs:

        try:

            level_copy = level.copy()

            level_copy["distance"] = abs(
                current_close_y -
                level_copy["y"]
            )

            resistance_candidates.append(
                level_copy
            )

        except Exception:

            continue


    # --------------------------------------------------------
    # RECENT / ACTIVE RESISTANCE
    # --------------------------------------------------------
    
    for level in active_highs:

        try:
    
            level_copy = level.copy()
    
            level_y = float(
                level_copy["y"]
            )
    
            # ------------------------------------------------
            # IMPORTANT:
            #
            # DO NOT discard a recent resistance merely
            # because price has crossed it.
            #
            # Smaller Y = higher price.
            #
            # A crossed resistance is still important because
            # it may represent a fresh breakout level.
            # ------------------------------------------------
    
            level_copy["distance"] = abs(
                current_close_y -
                level_y
            )
    
            # Keep recent resistance when it is reasonably
            # close to current price.
    
            if (
                level_copy["distance"]
                <= active_threshold
            ):
    
                resistance_candidates.append(
                    level_copy
                )
    
        except Exception:
    
            continue

    # --------------------------------------------------------
    # DEVELOPING RESISTANCE
    # --------------------------------------------------------

    if developing_resistance:

        developing_resistance["distance"] = (
            current_close_y -
            developing_resistance["y"]
        )

        resistance_candidates.append(
            developing_resistance
        )
    # ========================================================
    # BUILD ALL SUPPORT CANDIDATES
    # ========================================================

    support_candidates = []


    # --------------------------------------------------------
    # STRUCTURAL SUPPORT
    # --------------------------------------------------------

    for level in structural_lows:

        try:

            level_copy = level.copy()

            level_copy["distance"] = abs(
                current_close_y -
                level_copy["y"]
            )

            support_candidates.append(
                level_copy
            )

        except Exception:

            continue


    # --------------------------------------------------------
    # RECENT / ACTIVE SUPPORT
    # --------------------------------------------------------
    
    for level in active_lows:

        try:
    
            level_copy = level.copy()
    
            level_y = float(
                level_copy["y"]
            )
    
            # ------------------------------------------------
            # IMPORTANT:
            #
            # DO NOT discard a recent support merely because
            # price has crossed it.
            #
            # A crossed support may become the reference level
            # for a fresh bearish breakdown.
            # ------------------------------------------------
    
            level_copy["distance"] = abs(
                current_close_y -
                level_y
            )
    
            # Keep recent support when it is reasonably
            # close to current price.
    
            if (
                level_copy["distance"]
                <= active_threshold
            ):
    
                support_candidates.append(
                    level_copy
                )
    
        except Exception:
    
            continue

    # ========================================================
    # SELECT NEAREST RESISTANCE
    # ========================================================
    #
    # Resistance must be ABOVE current price.
    # In chart coordinates:
    #
    # Smaller Y = higher price
    #
    # Therefore:
    #
    # resistance_y < current_close_y
    #
    # ========================================================
    
    nearest_resistance = None

    if resistance_candidates:
    
        nearest_resistance = min(
            resistance_candidates,
            key=lambda x: (
                abs(
                    current_close_y -
                    float(x["y"])
                ),
    
                # Prefer structural levels when distances
                # are essentially equal.
                0
                if x.get("source") ==
                "STRUCTURAL"
                else 1
            )
        )

    # ========================================================
    # SELECT NEAREST SUPPORT
    # ========================================================
    #
    # Support must be BELOW current price.
    # In chart coordinates:
    #
    # Larger Y = lower price
    #
    # Therefore:
    #
    # support_y > current_close_y
    #
    # ========================================================
    
    nearest_support = None

    if support_candidates:
    
        nearest_support = min(
            support_candidates,
            key=lambda x: (
                abs(
                    current_close_y -
                    float(x["y"])
                ),
    
                # Prefer structural levels when distances
                # are essentially equal.
                0
                if x.get("source") ==
                "STRUCTURAL"
                else 1
            )
        )

    # ========================================================
    # DISTANCES
    # ========================================================

    resistance_distance = (
        nearest_resistance["distance"]
        if nearest_resistance
        else None
    )

    support_distance = (
        nearest_support["distance"]
        if nearest_support
        else None
    )


    # ========================================================
    # CURRENT LEVEL RELATIONSHIP
    # ========================================================

    resistance_gap = None
    support_gap = None


    if nearest_resistance:

        resistance_y = float(
            nearest_resistance["y"]
        )

        # Positive = price is below resistance
        # Zero      = price is at resistance
        # Negative = price is above resistance

        resistance_gap = (
            current_close_y -
            resistance_y
        )


    if nearest_support:

        support_y = float(
            nearest_support["y"]
        )

        # Positive = price is above support
        # Zero      = price is at support
        # Negative = price is below support

        support_gap = (
            support_y -
            current_close_y
        )


    # ========================================================
    # CURRENT CANDLE INTERACTION
    # ========================================================
    #
    # A candle interacts with a level only when the level
    # actually falls within the candle's high/low range,
    # allowing a small tolerance.
    #
    # This prevents a candle from being reported as touching
    # a level merely because it is somewhere on that side.
    # ========================================================

    current_candle_touches_support = False

    current_candle_touches_resistance = False


    # --------------------------------------------------------
    # SUPPORT INTERACTION
    # --------------------------------------------------------

    if nearest_support:

        support_y = float(
            nearest_support["y"]
        )

        candle_reaches_support = (
            current_high_y
            <=
            support_y +
            at_threshold
            and
            current_low_y
            >=
            support_y -
            at_threshold
        )

        if candle_reaches_support:

            current_candle_touches_support = True


    # --------------------------------------------------------
    # RESISTANCE INTERACTION
    # --------------------------------------------------------

    if nearest_resistance:

        resistance_y = float(
            nearest_resistance["y"]
        )

        candle_reaches_resistance = (
            current_high_y
            <=
            resistance_y +
            at_threshold
            and
            current_low_y
            >=
            resistance_y -
            at_threshold
        )

        if candle_reaches_resistance:

            current_candle_touches_resistance = True

    # ========================================================
    # PRICE LOCATION — CORRECTED
    # ========================================================
    #
    # IMPORTANT:
    #
    # Chart coordinates:
    #
    # Smaller Y = HIGHER price
    # Larger Y  = LOWER price
    #
    # Therefore:
    #
    # Resistance should normally be ABOVE current price
    # Support should normally be BELOW current price
    #
    # But once price crosses a level, that level must NOT
    # disappear from the engine.
    # ========================================================

    location = "MID-RANGE"

    reasons = []

    # ========================================================
    # CURRENT CANDLE — STRICT LEVEL INTERACTION
    # ========================================================
    #
    # A candle has reached a level only when the actual
    # candle wick range crosses that level.
    #
    # We do NOT use proximity alone to claim interaction.
    #
    # Chart coordinates:
    # Smaller Y = higher price
    # Larger Y  = lower price
    # ========================================================

    current_candle_touches_support = False
    current_candle_touches_resistance = False


    # ========================================================
    # STRICT SUPPORT TOUCH
    # ========================================================

    if nearest_support:

        support_y = float(
            nearest_support["y"]
        )

        # The support level must actually fall inside
        # the candle's high/low range.
        #
        # A small tolerance is allowed only at the
        # boundary of the wick.

        support_inside_candle = (
            current_high_y <=
            support_y
            <=
            current_low_y
        )

        support_near_wick = (
            abs(
                current_high_y -
                support_y
            ) <= at_threshold
            or
            abs(
                current_low_y -
                support_y
            ) <= at_threshold
        )

        if (
            support_inside_candle
            or
            support_near_wick
        ):

            current_candle_touches_support = True


    # ========================================================
    # STRICT RESISTANCE TOUCH
    # ========================================================

    if nearest_resistance:

        resistance_y = float(
            nearest_resistance["y"]
        )

        # The resistance level must actually fall inside
        # the candle's high/low range.
        resistance_inside_candle = (
            current_high_y <=
            resistance_y
            <=
            current_low_y
        )

        resistance_near_wick = (
            abs(
                current_high_y -
                resistance_y
            ) <= at_threshold
            or
            abs(
                current_low_y -
                resistance_y
            ) <= at_threshold
        )

        if (
            resistance_inside_candle
            or
            resistance_near_wick
        ):

            current_candle_touches_resistance = True

    # ========================================================
    # PRICE RELATIONSHIP TO LEVELS
    # ========================================================

    resistance_position = "NONE"
    support_position = "NONE"


    # --------------------------------------------------------
    # RESISTANCE RELATIONSHIP
    # --------------------------------------------------------

    if nearest_resistance:

        resistance_y = float(
            nearest_resistance["y"]
        )

        # Price is ABOVE resistance
        if (
            current_close_y <
            resistance_y -
            break_threshold
        ):

            resistance_position = "ABOVE"

        # Price is AT resistance
        elif abs(
            current_close_y -
            resistance_y
        ) <= at_threshold:

            resistance_position = "AT"

        # Price is BELOW resistance
        else:

            resistance_position = "BELOW"


    # --------------------------------------------------------
    # SUPPORT RELATIONSHIP
    # --------------------------------------------------------

    if nearest_support:

        support_y = float(
            nearest_support["y"]
        )

        # Price is BELOW support
        if (
            current_close_y >
            support_y +
            break_threshold
        ):

            support_position = "BELOW"

        # Price is AT support
        elif abs(
            current_close_y -
            support_y
        ) <= at_threshold:

            support_position = "AT"

        # Price is ABOVE support
        else:

            support_position = "ABOVE"


    # ========================================================
    # FRESH BREAK DETECTION
    # ========================================================

    broke_resistance = False
    broke_support = False

    # --------------------------------------------------------
    # RESISTANCE BREAK
    # --------------------------------------------------------
    #
    # Price was at/below resistance on the previous candle
    # and is now clearly above it.
    #
    # Smaller Y = higher price.
    # --------------------------------------------------------

    if (
        nearest_resistance
        and
        previous_close_y is not None
    ):

        resistance_y = float(
            nearest_resistance["y"]
        )

        if (
            previous_close_y >=
            resistance_y
            and
            current_close_y <
            resistance_y -
            break_threshold
        ):

            broke_resistance = True


    # --------------------------------------------------------
    # SUPPORT BREAK
    # --------------------------------------------------------
    #
    # Price was at/above support on the previous candle
    # and is now clearly below it.
    # --------------------------------------------------------

    if (
        nearest_support
        and
        previous_close_y is not None
    ):

        support_y = float(
            nearest_support["y"]
        )

        if (
            previous_close_y <=
            support_y
            and
            current_close_y >
            support_y +
            break_threshold
        ):

            broke_support = True
    # ========================================================
    # DETERMINE FINAL LOCATION
    # ========================================================

    # --------------------------------------------------------
    # BREAKING RESISTANCE
    # --------------------------------------------------------

    if broke_resistance:

        location = "BREAKING RESISTANCE"

        reasons.append(
            "CURRENT PRICE HAS BROKEN ABOVE "
            "THE NEAREST RESISTANCE LEVEL"
        )

        reasons.append(
            "CURRENT PRICE IS ABOVE "
            "THE NEAREST RESISTANCE LEVEL"
        )


    # --------------------------------------------------------
    # BREAKING SUPPORT
    # --------------------------------------------------------

    elif broke_support:

        location = "BREAKING SUPPORT"

        reasons.append(
            "CURRENT PRICE HAS BROKEN BELOW "
            "THE NEAREST SUPPORT LEVEL"
        )

        reasons.append(
            "CURRENT PRICE IS BELOW "
            "THE NEAREST SUPPORT LEVEL"
        )


    # --------------------------------------------------------
    # AT RESISTANCE
    # --------------------------------------------------------

    elif (
        nearest_resistance
        and
        resistance_position == "AT"
        and
        (
            not nearest_support
            or
            support_distance is None
            or
            resistance_distance <=
            support_distance
        )
    ):

        location = "AT RESISTANCE"

        reasons.append(
            "CURRENT PRICE IS TESTING "
            "THE NEAREST RESISTANCE LEVEL"
        )


    # --------------------------------------------------------
    # AT SUPPORT
    # --------------------------------------------------------

    elif (
        nearest_support
        and
        support_position == "AT"
        and
        (
            not nearest_resistance
            or
            resistance_distance is None
            or
            support_distance <
            resistance_distance
        )
    ):

        location = "AT SUPPORT"

        reasons.append(
            "CURRENT PRICE IS TESTING "
            "THE NEAREST SUPPORT LEVEL"
        )


    # ========================================================
    # APPROACHING RESISTANCE
    # ========================================================
    #
    # Price must be BELOW resistance and moving UP.
    # ========================================================

    elif (
        nearest_resistance
        and
        resistance_position == "BELOW"
        and
        resistance_distance <=
        near_threshold
    ):

        location = "NEAR RESISTANCE"

        reasons.append(
            "CURRENT PRICE IS BELOW "
            "AND APPROACHING THE "
            "NEAREST RESISTANCE LEVEL"
        )


    # ========================================================
    # APPROACHING SUPPORT
    # ========================================================
    #
    # Price must be ABOVE support and moving DOWN.
    # ========================================================

    elif (
        nearest_support
        and
        support_position == "ABOVE"
        and
        support_distance <=
        near_threshold
    ):

        location = "NEAR SUPPORT"

        reasons.append(
            "CURRENT PRICE IS ABOVE "
            "AND APPROACHING THE "
            "NEAREST SUPPORT LEVEL"
        )


    # ========================================================
    # MID RANGE
    # ========================================================

    else:

        location = "MID-RANGE"

        reasons.append(
            "CURRENT PRICE IS NOT CURRENTLY "
            "TESTING OR APPROACHING A MAJOR LEVEL"
        )

    # ========================================================
    # RELEVANT CURRENT PRICE INTERACTION
    # ========================================================
    #
    # A candle may span multiple historical levels.
    # That does NOT mean price is currently interacting
    # with all of them.
    #
    # For the price-location diagnostic, only report the
    # level that is relevant to the CURRENT PRICE LOCATION.
    # ========================================================

    if location == "AT RESISTANCE":

        if current_candle_touches_resistance:

            reasons.append(
                "CURRENT PRICE/CANDLE IS "
                "INTERACTING WITH RESISTANCE"
            )


    elif location == "AT SUPPORT":

        if current_candle_touches_support:

            reasons.append(
                "CURRENT PRICE/CANDLE IS "
                "INTERACTING WITH SUPPORT"
            )


    elif location == "NEAR RESISTANCE":

        if current_candle_touches_resistance:

            reasons.append(
                "CURRENT CANDLE IS "
                "INTERACTING WITH RESISTANCE"
            )


    elif location == "NEAR SUPPORT":

        if current_candle_touches_support:

            reasons.append(
                "CURRENT CANDLE IS "
                "INTERACTING WITH SUPPORT"
            )


    elif location == "BREAKING RESISTANCE":

        reasons.append(
            "CURRENT PRICE HAS BROKEN "
            "THROUGH RESISTANCE"
        )


    elif location == "BREAKING SUPPORT":

        reasons.append(
            "CURRENT PRICE HAS BROKEN "
            "THROUGH SUPPORT"
        )

    # ========================================================
    # LEVEL TYPES
    # ========================================================

    support_type = None

    if nearest_support:

        support_type = nearest_support.get(
            "source"
        )


    resistance_type = None

    if nearest_resistance:

        resistance_type = nearest_resistance.get(
            "source"
        )


    # ========================================================
    # LOCATION QUALITY
    # ========================================================

    location_quality = 40.0


    # --------------------------------------------------------
    # AT LEVEL
    # --------------------------------------------------------

    if location in (
        "AT SUPPORT",
        "AT RESISTANCE"
    ):

        level = (
            nearest_support
            if location == "AT SUPPORT"
            else nearest_resistance
        )

        if level:

            if level.get("source") == "STRUCTURAL":

                location_quality = 100.0

            else:

                touch_count = level.get(
                    "touch_count",
                    1
                )

                if touch_count >= 3:

                    location_quality = 90.0

                elif touch_count == 2:

                    location_quality = 80.0

                else:

                    location_quality = 70.0


    # --------------------------------------------------------
    # FRESH BREAK
    # --------------------------------------------------------

    elif location in (
        "BREAKING SUPPORT",
        "BREAKING RESISTANCE"
    ):

        location_quality = 90.0


    # --------------------------------------------------------
    # NEAR LEVEL
    # --------------------------------------------------------

    elif location in (
        "NEAR SUPPORT",
        "NEAR RESISTANCE"
    ):

        level = (
            nearest_support
            if location == "NEAR SUPPORT"
            else nearest_resistance
        )

        if level:

            if level.get("source") == "STRUCTURAL":

                location_quality = 75.0

            else:

                location_quality = 60.0


    # --------------------------------------------------------
    # ABOVE / BELOW
    # --------------------------------------------------------

    elif location in (
        "ABOVE RESISTANCE",
        "BELOW SUPPORT"
    ):

        location_quality = 85.0


    # ========================================================
    # DEBUG
    # ========================================================

    print("\n")
    print("=" * 70)
    print("PRICE LOCATION ENGINE — FINAL")
    print("=" * 70)

    print(
        "Current Close Y:",
        round(
            current_close_y,
            2
        )
    )

    print(
        "Previous Close Y:",
        (
            round(
                previous_close_y,
                2
            )
            if previous_close_y is not None
            else None
        )
    )

    print(
        "Price Move Y:",
        round(
            price_move_y,
            2
        )
    )

    print(
        "Moving Up:",
        moving_up
    )

    print(
        "Moving Down:",
        moving_down
    )

    print(
        "Current High Y:",
        round(
            current_high_y,
            2
        )
    )

    print(
        "Current Low Y:",
        round(
            current_low_y,
            2
        )
    )

    print(
        "Nearest Resistance:",
        nearest_resistance
    )

    print(
        "Nearest Support:",
        nearest_support
    )

    print(
        "Resistance Distance:",
        resistance_distance
    )

    print(
        "Support Distance:",
        support_distance
    )

    print(
        "Resistance Gap:",
        resistance_gap
    )

    print(
        "Support Gap:",
        support_gap
    )

    print(
        "Touches Resistance:",
        current_candle_touches_resistance
    )

    print(
        "Touches Support:",
        current_candle_touches_support
    )

    print(
        "Broke Resistance:",
        broke_resistance
    )

    print(
        "Broke Support:",
        broke_support
    )

    print(
        "Final Location:",
        location
    )

    print(
        "Location Quality:",
        location_quality
    )

    print("=" * 70)
    print("\n")


    # ========================================================
    # RETURN PRICE LOCATION RESULT
    # ========================================================

    return {

        "status":
            "AVAILABLE",

        "location":
            location,

        "current_price_y":
            round(
                current_close_y,
                2
            ),

        "current_high_y":
            round(
                current_high_y,
                2
            ),

        "current_low_y":
            round(
                current_low_y,
                2
            ),

        "previous_price_y":
            (
                round(
                    previous_close_y,
                    2
                )
                if previous_close_y is not None
                else None
            ),

        "price_move_y":
            round(
                price_move_y,
                2
            ),

        "moving_up":
            moving_up,

        "moving_down":
            moving_down,

         "median_candle_range":
            round(
                median_range,
                2
            ),

        "at_threshold":
            round(
                at_threshold,
                2
            ),

        "near_threshold":
            round(
                near_threshold,
                2
            ),

        "nearest_resistance":
            nearest_resistance,

        "nearest_support":
            nearest_support,

        "active_resistance":
            (
                nearest_active_resistance
                if "nearest_active_resistance"
                in locals()
                else None
            ),

        "active_support":
            (
                nearest_active_support
                if "nearest_active_support"
                in locals()
                else None
            ),

        "structural_resistance":
            (
                nearest_structural_resistance
                if "nearest_structural_resistance"
                in locals()
                else None
            ),

        "structural_support":
            (
                nearest_structural_support
                if "nearest_structural_support"
                in locals()
                else None
            ),

        "resistance_type":
            resistance_type,

        "support_type":
            support_type,

        "distance_to_resistance":
            (
                round(
                    resistance_distance,
                    2
                )
                if resistance_distance is not None
                else None
            ),

        "distance_to_support":
            (
                round(
                    support_distance,
                    2
                )
                if support_distance is not None
                else None
            ),

        "location_quality":
            location_quality,

        "current_candle_touches_support":
            current_candle_touches_support,

        "current_candle_touches_resistance":
            current_candle_touches_resistance,

        "broke_support":
            broke_support,

        "broke_resistance":
            broke_resistance,

        "reasons":
            reasons
    }

# ============================================================
# STEP 13 — TRADE SETUP / CONFLUENCE DIAGNOSTIC
# ============================================================
def diagnose_trade_setup(
    sequence,
    current_direction,
    body_percentage,
    upper_wick_percentage,
    lower_wick_percentage,
    current_confidence
):
    """
    STEP 13 — RULE-BASED TRADE SETUP DIAGNOSTIC

    This stage does NOT generate a trading signal.

    It evaluates whether the currently reconstructed market
    contains enough structural and candle-level agreement
    to qualify as a potential directional setup.

    The engine deliberately separates:

        STRUCTURAL BIAS
        from
        CURRENT CANDLE DIRECTION

    A single counter-directional candle does NOT invalidate
    the structural bias.

    Returns:
        setup_direction
        structural_bias
        candle_alignment
        candle_strength
        rejection_status
        structure_status
        quality
        confluence_score
        final_status
        reasons
    """
    # ========================================================
    # NORMALISE INPUTS
    # ========================================================

    structural_bias = str(
        sequence.get(
            "structural_bias",
            sequence.get(
                "bos_choch_bias",
                sequence.get(
                    "trend",
                    "UNKNOWN"
                )
            )
        )
    ).upper()

    current_direction = str(
        current_direction
    ).upper()

    body_percentage = float(
        body_percentage
    )

    upper_wick_percentage = float(
        upper_wick_percentage
    )

    lower_wick_percentage = float(
        lower_wick_percentage
    )

    current_confidence = float(
        current_confidence
    )

    last_event = sequence.get(
        "last_bos_choch",
        None
    )

    current_structure = str(
        sequence.get(
            "swing_current_structure",
            sequence.get(
                "structural_sequence",
                sequence.get(
                    "current_structure",
                    "UNKNOWN"
                )
            )
        )
    ).upper()

    sequence_integrity = float(
        sequence.get(
            "sequence_integrity",
            0
        )
    )

    # ========================================================
    # DETERMINE STRUCTURAL DIRECTION
    # ========================================================

    if structural_bias == "BULLISH":

        setup_direction = "LONG"

    elif structural_bias == "BEARISH":

        setup_direction = "SHORT"

    else:

        setup_direction = "NONE"

    # ========================================================
    # STRUCTURE STATUS
    # ========================================================

    if structural_bias == "BULLISH":

        if (
            "HIGHER HIGH" in current_structure
            or
            "BULLISH" in current_structure
        ):

            structure_status = (
                "BULLISH STRUCTURE CONFIRMED"
            )

        else:

            structure_status = (
                "BULLISH BIAS — STRUCTURE DEVELOPING"
            )

    elif structural_bias == "BEARISH":

        if (
            "LOWER HIGH" in current_structure
            or
            "BEARISH" in current_structure
        ):

            structure_status = (
                "BEARISH STRUCTURE CONFIRMED"
            )

        else:

            structure_status = (
                "BEARISH BIAS — STRUCTURE DEVELOPING"
            )

    else:

        structure_status = (
            "NO CONFIRMED STRUCTURAL DIRECTION"
        )

    # ========================================================
    # CANDLE ALIGNMENT
    # ========================================================

    if setup_direction == "LONG":

        if current_direction == "GREEN":

            candle_alignment = "ALIGNED"

        elif current_direction == "RED":

            candle_alignment = (
                "COUNTER-DIRECTIONAL"
            )

        else:

            candle_alignment = "UNKNOWN"

    elif setup_direction == "SHORT":

        if current_direction == "RED":

            candle_alignment = "ALIGNED"

        elif current_direction == "GREEN":

            candle_alignment = (
                "COUNTER-DIRECTIONAL"
            )

        else:

            candle_alignment = "UNKNOWN"

    else:

        candle_alignment = "NO STRUCTURAL DIRECTION"

    # ========================================================
    # CANDLE STRENGTH
    # ========================================================

    if body_percentage >= 70:

        candle_strength = "STRONG"

    elif body_percentage >= 45:

        candle_strength = "MODERATE"

    elif body_percentage >= 25:

        candle_strength = "WEAK"

    else:

        candle_strength = "INDECISIVE"

    # ========================================================
    # REJECTION ANALYSIS
    # ========================================================
    
    rejection_status = "NO MAJOR REJECTION"
    
    if setup_direction == "LONG":
    
        if (
            upper_wick_percentage >= 60
            and
            upper_wick_percentage
            >
            lower_wick_percentage * 1.50
        ):
    
            rejection_status = (
                "MAJOR BULLISH SETUP UPPER-WICK REJECTION"
            )
    
        elif (
            upper_wick_percentage >= 45
            and
            upper_wick_percentage
            >
            lower_wick_percentage * 1.25
        ):
    
            rejection_status = (
                "BULLISH SETUP HAS MODERATE UPPER-WICK REJECTION"
            )
    
    elif setup_direction == "SHORT":
    
        if (
            lower_wick_percentage >= 60
            and
            lower_wick_percentage
            >
            upper_wick_percentage * 1.50
        ):
    
            rejection_status = (
                "MAJOR BEARISH SETUP LOWER-WICK REJECTION"
            )
    
        elif (
            lower_wick_percentage >= 45
            and
            lower_wick_percentage
            >
            upper_wick_percentage * 1.25
        ):
    
            rejection_status = (
                "BEARISH SETUP HAS MODERATE LOWER-WICK REJECTION"
            )

    # ========================================================
    # STRUCTURAL EVENT RELATIONSHIP
    # ========================================================

    event_alignment = "NEUTRAL"

    if last_event:

        event_direction = str(
            last_event.get(
                "direction",
                ""
            )
        ).upper()

        if (
            setup_direction == "LONG"
            and
            event_direction == "BULLISH"
        ):

            event_alignment = "ALIGNED"

        elif (
            setup_direction == "SHORT"
            and
            event_direction == "BEARISH"
        ):

            event_alignment = "ALIGNED"

        elif event_direction in (
            "BULLISH",
            "BEARISH"
        ):

            event_alignment = (
                "COUNTER-DIRECTIONAL"
            )

    # ========================================================
    # CONFLUENCE SCORE
    #
    # This is a diagnostic score only.
    #
    # It is NOT a probability of winning.
    # ========================================================

    score = 0.0

    # --------------------------------------------------------
    # Structural direction
    # --------------------------------------------------------

    if setup_direction in (
        "LONG",
        "SHORT"
    ):

        score += 30

    # --------------------------------------------------------
    # Structure confirmation
    # --------------------------------------------------------

    if (
        "CONFIRMED" in structure_status
    ):

        score += 20

    elif (
        "DEVELOPING" in structure_status
    ):

        score += 10

    # --------------------------------------------------------
    # Candle alignment
    # --------------------------------------------------------

    if candle_alignment == "ALIGNED":

        score += 20

    elif (
        candle_alignment == "COUNTER-DIRECTIONAL"
    ):

        score += 5

    # --------------------------------------------------------
    # Candle strength
    # --------------------------------------------------------

    if candle_strength == "STRONG":

        score += 15

    elif candle_strength == "MODERATE":

        score += 10

    elif candle_strength == "WEAK":

        score += 5

    # --------------------------------------------------------
    # Event alignment
    # --------------------------------------------------------

    if event_alignment == "ALIGNED":

        score += 10

    elif event_alignment == "COUNTER-DIRECTIONAL":

        score += 3

    # --------------------------------------------------------
    # Detection / sequence quality
    # --------------------------------------------------------

    if current_confidence >= 85:

        score += 3

    elif current_confidence >= 70:

        score += 2

    elif current_confidence >= 60:

        score += 1

    if sequence_integrity >= 90:

        score += 2

    elif sequence_integrity >= 75:

        score += 1

    # --------------------------------------------------------
    # Rejection penalty
    # --------------------------------------------------------

    if (
        rejection_status !=
        "NO MAJOR REJECTION"
    ):

        score -= 10

    confluence_score = round(
        clamp_score(score),
        1
    )

    # ========================================================
    # FINAL STATUS
    # ========================================================

    reasons = []

    if setup_direction == "NONE":

        final_status = "WAIT"

        reasons.append(
            "No confirmed structural direction."
        )

    else:

        if structural_bias == "BULLISH":

            reasons.append(
                "Structural bias is bullish."
            )

        elif structural_bias == "BEARISH":

            reasons.append(
                "Structural bias is bearish."
            )

        if candle_alignment == "ALIGNED":

            reasons.append(
                "Current candle agrees with structural direction."
            )

        elif (
            candle_alignment ==
            "COUNTER-DIRECTIONAL"
        ):

            reasons.append(
                "Current candle is counter-directional."
            )

        if candle_strength == "STRONG":

            reasons.append(
                "Current candle has strong body dominance."
            )

        elif candle_strength == "MODERATE":

            reasons.append(
                "Current candle has moderate body dominance."
            )

        if (
            rejection_status !=
            "NO MAJOR REJECTION"
        ):

            reasons.append(
                rejection_status
            )

        # ----------------------------------------------------
        # DO NOT CALL A COUNTER-DIRECTIONAL CANDLE A REVERSAL
        # ----------------------------------------------------

        if (
            candle_alignment ==
            "COUNTER-DIRECTIONAL"
            and
            confluence_score >= 55
        ):

            final_status = (
                "WAIT — STRUCTURE INTACT"
            )

        elif confluence_score >= 75:

            final_status = (
                f"VALID {setup_direction} SETUP"
            )

        elif confluence_score >= 55:

            final_status = (
                f"DEVELOPING {setup_direction} SETUP"
            )

        else:

            final_status = (
                "WAIT — INSUFFICIENT CONFLUENCE"
            )

    # ========================================================
    # RETURN
    # ========================================================

    return {

        "setup_direction":
            setup_direction,

        "structural_bias":
            structural_bias,

        "structure_status":
            structure_status,

        "candle_alignment":
            candle_alignment,

        "candle_strength":
            candle_strength,

        "rejection_status":
            rejection_status,

        "event_alignment":
            event_alignment,

        "confluence_score":
            confluence_score,

        "final_status":
            final_status,

        "reasons":
            reasons
    }       

# ============================================================
# PATCH 22 — BREAKOUT / ENTRY LOCATION VALIDATION
# ============================================================
#
# PURPOSE
# -------
# Determine whether the current candle has actually cleared
# an important price-location barrier.
#
# This does NOT generate BUY / SELL.
#
# It distinguishes:
#
#     APPROACHING RESISTANCE
#     AT RESISTANCE
#     BREAKING ABOVE RESISTANCE
#     ACCEPTED ABOVE RESISTANCE
#
# and the equivalent bearish conditions at support.
#
# IMPORTANT:
# Chart Y coordinates increase downward.
#
# Therefore:
#
#     Smaller Y = higher price
#     Larger Y  = lower price
#
# ============================================================

def analyze_breakout_location(
    candles,
    price_location,
    setup_direction,
    body_percentage,
    rejection_status
):

    candles = candles or []
    price_location = price_location or {}

    setup_direction = str(
        setup_direction or ""
    ).upper().strip()

    rejection_status = str(
        rejection_status or ""
    ).upper().strip()

    result = {

        "breakout_status":
            "NO BREAKOUT",

        "breakout_direction":
            "NONE",

        # ========================================================
        # PATCH 28 — BREAKOUT QUALITY VALIDATION
        # ========================================================
    
        "breakout_quality_score":
            0,
    
        "breakout_quality":
            "INVALID",
    
        # ========================================================
        # PATCH 29 — ENTRY TIMING / EXTENSION
        # ========================================================
        
        "entry_extension_distance":
            None,
        
        "entry_extension_multiple":
            None,
        
        "entry_timing":
            "UNKNOWN",
        
        "entry_timing_score":
            0,
        
        "breakout_candle_index":
            None,
    
        "breakout_candle_body_percentage":
            0.0,
    
        "breakout_candle_rejection":
            "UNKNOWN",
    
        "structural_level_valid":
            False,
        
        "breakout_level_y":
            None,

        "breakout_source":
            None,

        "breakout_distance":
            None,

        "breakout_strength":
            "NONE",

        "breakout_confirmed":
            False,

        "post_breakout_continuation":
            False,

        "breakout_confirmation_mode":
            "NONE",
        
        "breakout_confirmation_explanation":
            "",
        
        "breakout_age":
            None,

        "holding_above_resistance":
            False,

        "holding_below_support":
            False,

        "breakout_reasons":
            []
    }

    # --------------------------------------------------------
    # Need at least two candles.
    # --------------------------------------------------------

    if len(candles) < 2:

        result["breakout_reasons"].append(
            "Insufficient candle history for breakout validation."
        )

        return result

    current = candles[-1]
    previous = candles[-2]

    try:

        current_close = float(
            current["close"]
        )

        current_high = float(
            current["high"]
        )

        current_low = float(
            current["low"]
        )

        previous_close = float(
            previous["close"]
        )

    except Exception:

        result["breakout_reasons"].append(
            "Current or previous candle coordinates are unavailable."
        )

        return result

    # --------------------------------------------------------
    # Adaptive threshold
    # --------------------------------------------------------

    median_range = price_location.get(
        "median_candle_range",
        8.0
    )

    try:

        median_range = float(
            median_range or 8.0
        )

    except Exception:

        median_range = 8.0

    # ========================================================
    # BREAKOUT THRESHOLD
    # ========================================================
    # The screenshot coordinate system uses pixel distance.
    # A very large median candle range can otherwise make the
    # breakout threshold unrealistically large.
    #
    # Keep the threshold adaptive, but cap it so that a genuine
    # close beyond a structural level can be recognised.
    # ========================================================
    
    break_threshold = min(
        max(
            median_range * 0.50,
            3.0
        ),
        20.0
    )

    # ========================================================
    # LONG BREAKOUT
    # ========================================================

    if setup_direction == "LONG":

        resistance = price_location.get(
            "nearest_resistance"
        )

        if not resistance:

            result["breakout_reasons"].append(
                "No nearby resistance level is available for breakout validation."
            )

            return result

        try:

            resistance_y = float(
                resistance["y"]
            )

        except Exception:

            result["breakout_reasons"].append(
                "Resistance level is invalid."
            )

            return result

        result["breakout_level_y"] = (
            resistance_y
        )

        result["breakout_source"] = (
            resistance.get(
                "source",
                "UNKNOWN"
            )
        )

        # ----------------------------------------------------
        # Price must move ABOVE resistance.
        #
        # Smaller Y = higher price.
        # ----------------------------------------------------

        close_above_distance = (
            resistance_y
            -
            current_close
        )

        result["breakout_distance"] = round(
            close_above_distance,
            2
        )

        if (
            close_above_distance
            >=
            break_threshold
        ):

            result["breakout_direction"] = (
                "BULLISH"
            )

            result["breakout_status"] = (
                "BREAKING ABOVE RESISTANCE"
            )

            result["breakout_reasons"].append(
                "Current close has moved above the identified resistance level."
            )

            # ------------------------------------------------
            # Previous candle should not already be clearly
            # above the same level.
            # ------------------------------------------------

            previous_was_below = (
                previous_close
                >=
                resistance_y
            )

            if previous_was_below:

                result["breakout_confirmed"] = True

                result["breakout_status"] = (
                    "ACCEPTED ABOVE RESISTANCE"
                )

                result["breakout_strength"] = (
                    "STRONG"
                )

                result["breakout_reasons"].append(
                    "Current candle closed above resistance after approaching from below."
                )

            else:

                result["breakout_strength"] = (
                    "MODERATE"
                )

                result["breakout_reasons"].append(
                    "Price is above resistance, but the previous candle was already above the level."
                )

                # ------------------------------------------------
                # POST-BREAKOUT CONTINUATION
                # ------------------------------------------------
                # The current candle is still above resistance.
                # Determine whether price crossed this level
                # recently and is now holding above it.
                # ------------------------------------------------

                crossing_index = None

                for i in range(
                    len(candles) - 2,
                    -1,
                    -1
                ):

                    try:

                        candle_close = float(
                            candles[i]["close"]
                        )

                    except Exception:

                        continue

                    if (
                        candle_close
                        >=
                        resistance_y
                    ):

                        if i < len(candles) - 1:

                            try:

                                next_close = float(
                                    candles[i + 1]["close"]
                                )

                            except Exception:

                                continue

                            if (
                                next_close
                                <
                                resistance_y
                            ):

                                crossing_index = (
                                    i + 1
                                )

                                break

                if crossing_index is not None:

                    breakout_age = (
                        len(candles)
                        -
                        1
                        -
                        crossing_index
                    )

                    result["breakout_age"] = (
                        breakout_age
                    )

                    result["holding_above_resistance"] = (
                        current_close
                        <
                        resistance_y
                    )

                    # A recent crossing followed by continued
                    # closes above the level is continuation,
                    # not a fresh breakout.

                    if (
                        result[
                            "holding_above_resistance"
                        ]
                        and
                        breakout_age <= 5
                    ):

                        result[
                            "post_breakout_continuation"
                        ] = True

                        result[
                            "breakout_status"
                        ] = (
                            "POST-BREAKOUT CONTINUATION"
                        )

                        result[
                            "breakout_reasons"
                        ].append(
                            "Price recently broke above resistance and is continuing to hold above the level."
                        )

                        result[
                            "breakout_reasons"
                        ].append(
                            f"Recent bullish breakout occurred {breakout_age} candle(s) ago."
                        )

                        result[
                            "breakout_reasons"
                        ].append(
                            "Current price remains above the former resistance level."
                        )

        else:

            # ------------------------------------------------
            # Current candle has not actually cleared
            # resistance.
            # ------------------------------------------------

            if (
                current_high
                <=
                resistance_y
                +
                break_threshold
            ):

                result["breakout_status"] = (
                    "RESISTANCE NOT CLEARED"
                )

                result["breakout_reasons"].append(
                    "Current candle has not established a meaningful close above resistance."
                )

    # ========================================================
    # SHORT BREAKOUT
    # ========================================================

    elif setup_direction == "SHORT":

        support = price_location.get(
            "nearest_support"
        )

        if not support:

            result["breakout_reasons"].append(
                "No nearby support level is available for breakdown validation."
            )

            return result

        try:

            support_y = float(
                support["y"]
            )

        except Exception:

            result["breakout_reasons"].append(
                "Support level is invalid."
            )

            return result

        result["breakout_level_y"] = (
            support_y
        )

        result["breakout_source"] = (
            support.get(
                "source",
                "UNKNOWN"
            )
        )

        # ----------------------------------------------------
        # Price must move BELOW support.
        #
        # Larger Y = lower price.
        # ----------------------------------------------------

        close_below_distance = (
            current_close
            -
            support_y
        )

        result["breakout_distance"] = round(
            close_below_distance,
            2
        )

        if (
            close_below_distance
            >=
            break_threshold
        ):

            result["breakout_direction"] = (
                "BEARISH"
            )

            result["breakout_status"] = (
                "BREAKING BELOW SUPPORT"
            )

            result["breakout_reasons"].append(
                "Current close has moved below the identified support level."
            )

            previous_was_above = (
                previous_close
                <=
                support_y
            )

            if previous_was_above:

                result["breakout_confirmed"] = True

                result["breakout_status"] = (
                    "ACCEPTED BELOW SUPPORT"
                )

                result["breakout_strength"] = (
                    "STRONG"
                )

                result["breakout_reasons"].append(
                    "Current candle closed below support after approaching from above."
                )

            else:

                result["breakout_strength"] = (
                    "MODERATE"
                )

                result["breakout_reasons"].append(
                    "Price is below support, but the previous candle was already below the level."
                )

                # ------------------------------------------------
                # POST-BREAKDOWN CONTINUATION
                # ------------------------------------------------

                crossing_index = None

                for i in range(
                    len(candles) - 2,
                    -1,
                    -1
                ):

                    try:

                        candle_close = float(
                            candles[i]["close"]
                        )

                    except Exception:

                        continue

                    if (
                        candle_close
                        <=
                        support_y
                    ):

                        if i < len(candles) - 1:

                            try:

                                next_close = float(
                                    candles[i + 1]["close"]
                                )

                            except Exception:

                                continue

                            if (
                                next_close
                                >
                                support_y
                            ):

                                crossing_index = (
                                    i + 1
                                )

                                break

                if crossing_index is not None:

                    breakout_age = (
                        len(candles)
                        -
                        1
                        -
                        crossing_index
                    )

                    result["breakout_age"] = (
                        breakout_age
                    )

                    result["holding_below_support"] = (
                        current_close
                        >
                        support_y
                    )

                    if (
                        result[
                            "holding_below_support"
                        ]
                        and
                        breakout_age <= 5
                    ):

                        result[
                            "post_breakout_continuation"
                        ] = True

                        result[
                            "breakout_status"
                        ] = (
                            "POST-BREAKDOWN CONTINUATION"
                        )

                        result[
                            "breakout_reasons"
                        ].append(
                            "Price recently broke below support and is continuing to hold below the level."
                        )

                        result[
                            "breakout_reasons"
                        ].append(
                            f"Recent bearish breakdown occurred {breakout_age} candle(s) ago."
                        )

                        result[
                            "breakout_reasons"
                        ].append(
                            "Current price remains below the former support level."
                        )

        else:

            if (
                current_low
                >=
                support_y
                -
                break_threshold
            ):

                result["breakout_status"] = (
                    "SUPPORT NOT CLEARED"
                )

                result["breakout_reasons"].append(
                    "Current candle has not established a meaningful close below support."
                )

    else:

        result["breakout_reasons"].append(
            "No valid directional setup exists for breakout validation."
        )

        return result

    # ========================================================
    # CANDLE QUALITY CHECK
    # ========================================================

    try:

        body_percentage = float(
            body_percentage or 0
        )

    except Exception:

        body_percentage = 0.0

    if (
        result["breakout_confirmed"]
        and
        body_percentage >= 70
        and
        "MAJOR" not in rejection_status
    ):

        result["breakout_strength"] = (
            "STRONG"
        )

        result["breakout_reasons"].append(
            "Breakout candle has strong body dominance without major rejection."
        )

    elif result["breakout_confirmed"]:

        result["breakout_strength"] = (
            "MODERATE"
        )

        result["breakout_reasons"].append(
            "Breakout exists, but candle quality is not yet strong enough for premium confirmation."
        )

    # ========================================================
    # PATCH 28 — BREAKOUT QUALITY VALIDATION
    # ========================================================
    #
    # A breakout may be technically detected without being
    # strong enough to serve as structural confirmation.
    #
    # This layer does NOT create a signal.
    #
    # It only determines whether the breakout is strong
    # enough to be promoted by PATCH 27 into a synthetic BOS.
    # ========================================================

    breakout_quality_score = 0

    structural_level_valid = (
        result.get(
            "breakout_source"
        ) == "STRUCTURAL"
        and
        result.get(
            "breakout_level_y"
        ) is not None
    )

    if structural_level_valid:

        breakout_quality_score += 30

        result[
            "structural_level_valid"
        ] = True

    # --------------------------------------------------------
    # Breakout distance
    # --------------------------------------------------------

    try:

        breakout_distance = float(
            result.get(
                "breakout_distance",
                0
            ) or 0
        )

    except Exception:

        breakout_distance = 0.0

    if (
        breakout_distance
        >=
        break_threshold
    ):

        breakout_quality_score += 25

    elif (
        breakout_distance
        >=
        break_threshold * 0.75
    ):

        breakout_quality_score += 15

    # --------------------------------------------------------
    # Breakout candle body quality
    # --------------------------------------------------------

    breakout_body_percentage = 0.0
    breakout_candle_index = None

    # Fresh breakout
    #
    # The current candle is the breakout candle when the
    # breakout was accepted directly.
    #
    # For post-breakout continuation, PATCH 27 already knows
    # the breakout age. Therefore we can reconstruct the
    # original breakout candle index.
    # --------------------------------------------------------

    if result.get(
        "breakout_confirmed",
        False
    ):

        breakout_candle_index = (
            len(candles) - 1
        )

    elif result.get(
        "post_breakout_continuation",
        False
    ):

        try:

            breakout_age_value = int(
                result.get(
                    "breakout_age"
                )
            )

            breakout_candle_index = (
                len(candles)
                -
                1
                -
                breakout_age_value
            )

        except Exception:

            breakout_candle_index = None

    # --------------------------------------------------------
    # Calculate the ACTUAL breakout candle body percentage.
    # --------------------------------------------------------

    if (
        breakout_candle_index is not None
        and
        0 <= breakout_candle_index < len(candles)
    ):

        try:

            breakout_candle = candles[
                breakout_candle_index
            ]

            breakout_open = float(
                breakout_candle["open"]
            )

            breakout_close = float(
                breakout_candle["close"]
            )

            breakout_high = float(
                breakout_candle["high"]
            )

            breakout_low = float(
                breakout_candle["low"]
            )

            breakout_range = abs(
                breakout_high
                -
                breakout_low
            )

            breakout_body = abs(
                breakout_close
                -
                breakout_open
            )

            if breakout_range > 0:

                breakout_body_percentage = (
                    breakout_body
                    /
                    breakout_range
                ) * 100.0

        except Exception:

            breakout_body_percentage = 0.0

    result[
        "breakout_candle_index"
    ] = breakout_candle_index

    result[
        "breakout_candle_body_percentage"
    ] = round(
        breakout_body_percentage,
        1
    )

    if breakout_body_percentage >= 70:

        breakout_quality_score += 25

    elif breakout_body_percentage >= 55:

        breakout_quality_score += 18

    elif breakout_body_percentage >= 45:

        breakout_quality_score += 10

    # --------------------------------------------------------
    # Rejection quality
    # --------------------------------------------------------

    if (
        "MAJOR"
        not in
        rejection_status
    ):

        breakout_quality_score += 10

        result[
            "breakout_candle_rejection"
        ] = "NO MAJOR REJECTION"

    else:

        result[
            "breakout_candle_rejection"
        ] = "MAJOR REJECTION"

    # --------------------------------------------------------
    # Freshness
    # --------------------------------------------------------

    breakout_age_value = result.get(
        "breakout_age"
    )

    if (
        breakout_age_value is not None
    ):

        try:

            breakout_age_value = int(
                breakout_age_value
            )

        except Exception:

            breakout_age_value = None

    if (
        breakout_age_value is not None
        and
        0 <= breakout_age_value <= 5
    ):

        breakout_quality_score += 10

    # --------------------------------------------------------
    # Final quality classification
    # --------------------------------------------------------

    breakout_quality_score = max(
        0,
        min(
            100,
            int(
                round(
                    breakout_quality_score
                )
            )
        )
    )

    result[
        "breakout_quality_score"
    ] = breakout_quality_score

    if breakout_quality_score >= 80:

        result[
            "breakout_quality"
        ] = "STRONG"

    elif breakout_quality_score >= 65:

        result[
            "breakout_quality"
        ] = "ACCEPTABLE"

    elif breakout_quality_score >= 50:

        result[
            "breakout_quality"
        ] = "WEAK"

    else:

        result[
            "breakout_quality"
        ] = "INVALID"

    result[
        "breakout_reasons"
    ].append(
        "BREAKOUT QUALITY: "
        f"{result['breakout_quality']} "
        f"({breakout_quality_score}/100)"
    )

    result[
        "breakout_reasons"
    ].append(
        "BREAKOUT CANDLE BODY: "
        f"{breakout_body_percentage:.1f}%"
    )

    result[
        "breakout_reasons"
    ].append(
        "BREAKOUT LEVEL VALID: "
        f"{result['structural_level_valid']}"
    )
    
    # ========================================================
    # PATCH 29 — ENTRY TIMING / EXTENSION ANALYSIS
    # ========================================================
    #
    # This measures how far current price has travelled beyond
    # the breakout level.
    #
    # It does NOT assume that every post-breakout continuation
    # is a bad entry.
    #
    # The purpose is to distinguish:
    #
    #   TIMELY
    #   EXTENDED
    #   SEVERELY EXTENDED
    #
    # from one another.
    # ========================================================
    
    try:
    
        current_price_for_extension = float(
            current_close
        )
    
    except Exception:
    
        current_price_for_extension = None
    
    try:
    
        breakout_level_for_extension = float(
            result.get(
                "breakout_level_y"
            )
        )
    
    except Exception:
    
        breakout_level_for_extension = None
    
    try:
    
        median_range_for_extension = float(
            median_range
        )
    
    except Exception:
    
        median_range_for_extension = 0.0
    
    
    if (
        current_price_for_extension is not None
        and
        breakout_level_for_extension is not None
        and
        median_range_for_extension > 0
    ):
    
        if setup_direction == "LONG":
    
            entry_extension_distance = (
                breakout_level_for_extension
                -
                current_price_for_extension
            )
    
        elif setup_direction == "SHORT":
    
            entry_extension_distance = (
                current_price_for_extension
                -
                breakout_level_for_extension
            )
    
        else:
    
            entry_extension_distance = 0.0
    
        entry_extension_distance = max(
            0.0,
            float(
                entry_extension_distance
            )
        )
    
        entry_extension_multiple = (
            entry_extension_distance
            /
            median_range_for_extension
        )
    
        result[
            "entry_extension_distance"
        ] = round(
            entry_extension_distance,
            2
        )
    
        result[
            "entry_extension_multiple"
        ] = round(
            entry_extension_multiple,
            2
        )
    
        # ----------------------------------------------------
        # TIMING CLASSIFICATION
        # ----------------------------------------------------
    
        if entry_extension_multiple <= 1.25:
    
            result[
                "entry_timing"
            ] = "TIMELY"
    
            result[
                "entry_timing_score"
            ] = 100
    
        elif entry_extension_multiple <= 2.0:
    
            result[
                "entry_timing"
            ] = "EXTENDED"
    
            result[
                "entry_timing_score"
            ] = 75
    
        elif entry_extension_multiple <= 3.0:
    
            result[
                "entry_timing"
            ] = "LATE"
    
            result[
                "entry_timing_score"
            ] = 50
    
        else:
    
            result[
                "entry_timing"
            ] = "SEVERELY EXTENDED"
    
            result[
                "entry_timing_score"
            ] = 20
    
        result[
            "breakout_reasons"
        ].append(
            "ENTRY TIMING: "
            f"{result['entry_timing']}"
        )
    
        result[
            "breakout_reasons"
        ].append(
            "ENTRY EXTENSION: "
            f"{result['entry_extension_multiple']:.2f}x "
            "MEDIAN RANGE"
        )
    return result

# ============================================================
# STEP 13B — SETUP CLASSIFICATION USING PRICE LOCATION
# ============================================================

def classify_setup_with_price_location(
    setup_analysis,
    price_location
):
    """
    STEP 13B — NEXT-CANDLE SETUP CLASSIFICATION

    Purpose
    -------
    Combine the existing structural/candle setup diagnostic
    with the newly validated price-location engine.

    This does NOT generate BUY / SELL.

    It determines what type of setup is currently developing
    for the NEXT candle.

    Direction comes from structural bias.

    Price location determines whether the current location
    supports, weakens, or conflicts with that direction.
    """

    setup_analysis = setup_analysis or {}
    price_location = price_location or {}

    # ========================================================
    # SAFE INPUTS
    # ========================================================

    structural_bias = str(
        setup_analysis.get(
            "structural_bias",
            "UNKNOWN"
        )
    ).upper().strip()

    setup_direction = str(
        setup_analysis.get(
            "setup_direction",
            "NONE"
        )
    ).upper().strip()

    candle_alignment = str(
        setup_analysis.get(
            "candle_alignment",
            "UNKNOWN"
        )
    ).upper().strip()

    candle_strength = str(
        setup_analysis.get(
            "candle_strength",
            "UNKNOWN"
        )
    ).upper().strip()

    location = str(
        price_location.get(
            "location",
            "UNKNOWN"
        )
    ).upper().strip()

    location_quality = float(
        price_location.get(
            "location_quality",
            0
        ) or 0
    )

    resistance = price_location.get(
        "nearest_resistance"
    )

    support = price_location.get(
        "nearest_support"
    )

    resistance_source = (
        resistance.get("source")
        if resistance
        else None
    )

    support_source = (
        support.get("source")
        if support
        else None
    )

    # ========================================================
    # DEFAULT RESULT
    # ========================================================

    classification = (
        "WAIT — NO VALID SETUP"
    )

    classification_direction = (
        setup_direction
    )

    location_effect = (
        "NEUTRAL"
    )

    classification_reasons = []

    # ========================================================
    # NO STRUCTURAL DIRECTION
    # ========================================================

    if setup_direction not in (
        "LONG",
        "SHORT"
    ):

        classification = (
            "WAIT — NO STRUCTURAL DIRECTION"
        )

        classification_reasons.append(
            "No confirmed structural direction "
            "is available for the next candle."
        )

        setup_analysis[
            "setup_classification"
        ] = classification

        setup_analysis[
            "classification_direction"
        ] = classification_direction

        setup_analysis[
            "location_effect"
        ] = location_effect

        setup_analysis[
            "location_quality"
        ] = location_quality

        setup_analysis[
            "resistance_source"
        ] = resistance_source

        setup_analysis[
            "support_source"
        ] = support_source

        setup_analysis[
            "classification_reasons"
        ] = classification_reasons

        return setup_analysis

    # ========================================================
    # LONG SETUP
    # ========================================================

    if setup_direction == "LONG":

        # ----------------------------------------------------
        # LONG AT RESISTANCE
        # ----------------------------------------------------

        if location == "AT RESISTANCE":

            location_effect = (
                "NEGATIVE"
            )

            classification = (
                "WAIT — LONG AT RESISTANCE"
            )

            classification_reasons.append(
                "Bullish structure is currently "
                "positioned at resistance."
            )

            classification_reasons.append(
                "The next candle would be entering "
                "directly into nearby resistance."
            )

            if resistance_source:

                classification_reasons.append(
                    f"Resistance source: "
                    f"{resistance_source}."
                )

        # ----------------------------------------------------
        # LONG NEAR RESISTANCE
        # ----------------------------------------------------

        elif location == "NEAR RESISTANCE":

            location_effect = (
                "CAUTION"
            )

            classification = (
                "DEVELOPING LONG — "
                "RESISTANCE NEARBY"
            )

            classification_reasons.append(
                "Bullish structure is intact, "
                "but resistance is nearby."
            )

            classification_reasons.append(
                "The next candle needs confirmation "
                "before continuation is considered."
            )

        # ----------------------------------------------------
        # LONG AT SUPPORT
        # ----------------------------------------------------

        elif location == "AT SUPPORT":

            location_effect = (
                "POSITIVE"
            )

            classification = (
                "LONG AT SUPPORT"
            )

            classification_reasons.append(
                "Price is positioned at support "
                "while structural bias is bullish."
            )

            classification_reasons.append(
                "The location supports a potential "
                "bullish continuation/reaction."
            )

        # ----------------------------------------------------
        # LONG NEAR SUPPORT
        # ----------------------------------------------------

        elif location == "NEAR SUPPORT":

            location_effect = (
                "POSITIVE"
            )

            classification = (
                "DEVELOPING LONG — "
                "SUPPORT NEARBY"
            )

            classification_reasons.append(
                "Price is approaching support "
                "within the bullish structural direction."
            )

        # ----------------------------------------------------
        # LONG MID-RANGE
        # ----------------------------------------------------

        elif location == "MID-RANGE":

            location_effect = (
                "NEUTRAL"
            )

            classification = (
                "LONG CONTINUATION — "
                "MID-RANGE"
            )

            classification_reasons.append(
                "Bullish structure remains intact."
            )

            classification_reasons.append(
                "Price is not currently at a major "
                "support or resistance level."
            )

        # ----------------------------------------------------
        # UNKNOWN
        # ----------------------------------------------------

        else:

            location_effect = (
                "UNKNOWN"
            )

            classification = (
                "WAIT — LOCATION UNCERTAIN"
            )

            classification_reasons.append(
                "Price location could not be "
                "reliably classified."
            )

    # ========================================================
    # SHORT SETUP
    # ========================================================

    elif setup_direction == "SHORT":

        # ----------------------------------------------------
        # SHORT AT SUPPORT
        # ----------------------------------------------------

        if location == "AT SUPPORT":

            location_effect = (
                "NEGATIVE"
            )

            classification = (
                "WAIT — SHORT AT SUPPORT"
            )

            classification_reasons.append(
                "Bearish structure is currently "
                "positioned at support."
            )

            classification_reasons.append(
                "The next candle would be selling "
                "directly into nearby support."
            )

            if support_source:

                classification_reasons.append(
                    f"Support source: "
                    f"{support_source}."
                )

        # ----------------------------------------------------
        # SHORT NEAR SUPPORT
        # ----------------------------------------------------

        elif location == "NEAR SUPPORT":

            location_effect = (
                "CAUTION"
            )

            classification = (
                "DEVELOPING SHORT — "
                "SUPPORT NEARBY"
            )

            classification_reasons.append(
                "Bearish structure is intact, "
                "but support is nearby."
            )

            classification_reasons.append(
                "The next candle needs confirmation "
                "before continuation is considered."
            )

        # ----------------------------------------------------
        # SHORT AT RESISTANCE
        # ----------------------------------------------------

        elif location == "AT RESISTANCE":

            location_effect = (
                "POSITIVE"
            )

            classification = (
                "SHORT AT RESISTANCE"
            )

            classification_reasons.append(
                "Price is positioned at resistance "
                "while structural bias is bearish."
            )

            classification_reasons.append(
                "The location supports a potential "
                "bearish reaction."
            )

        # ----------------------------------------------------
        # SHORT NEAR RESISTANCE
        # ----------------------------------------------------

        elif location == "NEAR RESISTANCE":

            location_effect = (
                "POSITIVE"
            )

            classification = (
                "DEVELOPING SHORT — "
                "RESISTANCE NEARBY"
            )

            classification_reasons.append(
                "Price is approaching resistance "
                "within the bearish structural direction."
            )

        # ----------------------------------------------------
        # SHORT MID-RANGE
        # ----------------------------------------------------

        elif location == "MID-RANGE":

            location_effect = (
                "NEUTRAL"
            )

            classification = (
                "SHORT CONTINUATION — "
                "MID-RANGE"
            )

            classification_reasons.append(
                "Bearish structure remains intact."
            )

            classification_reasons.append(
                "Price is not currently at a major "
                "support or resistance level."
            )

        # ----------------------------------------------------
        # UNKNOWN
        # ----------------------------------------------------

        else:

            location_effect = (
                "UNKNOWN"
            )

            classification = (
                "WAIT — LOCATION UNCERTAIN"
            )

            classification_reasons.append(
                "Price location could not be "
                "reliably classified."
            )

    # ========================================================
    # CURRENT CANDLE OVERRIDE
    #
    # A strong counter-directional candle at a major level
    # should remain WAIT rather than being treated as a
    # confirmed continuation.
    # ========================================================

    if (
        candle_alignment ==
        "COUNTER-DIRECTIONAL"
        and
        location in (
            "AT RESISTANCE",
            "AT SUPPORT"
        )
    ):

        classification = (
            "WAIT — COUNTER-DIRECTIONAL "
            "AT MAJOR LEVEL"
        )

        location_effect = (
            "NEGATIVE"
        )

        classification_reasons.append(
            "Current candle is counter-directional "
            "while price is at a major level."
        )

        classification_reasons.append(
            "A continuation setup requires a "
            "new confirmation candle."
        )

    # ========================================================
    # WRITE RESULTS INTO EXISTING SETUP ANALYSIS
    # ========================================================

    setup_analysis[
        "setup_classification"
    ] = classification

    setup_analysis[
        "classification_direction"
    ] = classification_direction

    setup_analysis[
        "location_effect"
    ] = location_effect

    setup_analysis[
        "location_quality"
    ] = location_quality

    setup_analysis[
        "resistance_source"
    ] = resistance_source

    setup_analysis[
        "support_source"
    ] = support_source

    setup_analysis[
        "classification_reasons"
    ] = classification_reasons

    return setup_analysis
# ============================================================
# STEP 13 — TRADE SETUP / CONFLUENCE DIAGNOSTIC
# ============================================================
#
# Calculate the diagnostic here, but DO NOT DISPLAY IT here.
# The diagnostic is rendered at the bottom of the page after
# the signal engine has completed.
# ============================================================

# Use the last reconstructed sequence when available.
# Before candle detection, this remains an empty dictionary so
# the application can load normally without a NameError.
sequence = st.session_state.get(
    "sequence_analysis",
    {}
)

setup_analysis = diagnose_trade_setup(
    sequence,

    sequence.get(
        "current_direction",
        "UNKNOWN"
    ),

    sequence.get(
        "body_percentage",
        0
    ),

    sequence.get(
        "upper_wick_percentage",
        0
    ),

    sequence.get(
        "lower_wick_percentage",
        0
    ),

    sequence.get(
        "current_confidence",
        0
    )
)

# ============================================================
# PRICE LOCATION ANALYSIS
# ============================================================
#
# This is a diagnostic layer only.
# It does NOT change the BUY / SELL decision yet.
# ============================================================

price_location = analyze_price_location(
    st.session_state.get(
        "candles",
        []
    ),

    sequence.get(
        "swing_highs",
        []
    ),

    sequence.get(
        "swing_lows",
        []
    )
)

# Store it inside the sequence so Step 14 can use it later.

sequence["price_location"] = price_location

# ============================================================
# PATCH 22 — RUN BREAKOUT / ENTRY LOCATION VALIDATION
# ============================================================

breakout_location = analyze_breakout_location(
    st.session_state.get(
        "candles",
        []
    ),

    price_location,

    setup_analysis.get(
        "setup_direction",
        "NONE"
    ),

    sequence.get(
        "body_percentage",
        0
    ),

    setup_analysis.get(
        "rejection_status",
        "NO MAJOR REJECTION"
    )
)

setup_analysis[
    "breakout_location"
] = breakout_location

# ============================================================
# STEP 13B — SETUP CLASSIFICATION
# ============================================================

setup_analysis = classify_setup_with_price_location(
    setup_analysis,
    price_location
)
    
# ============================================================
# PATCH 26 — POST-BREAKOUT SETUP OVERRIDE
# ============================================================
#
# IMPORTANT
# ---------
# A confirmed recent breakout changes the meaning of the
# previous resistance/support condition.
#
# Once price has broken through resistance and is holding
# above it, the old "AT RESISTANCE" conflict must NOT continue
# to block the bullish continuation setup.
#
# Likewise, once price has broken through support and is
# holding below it, the old "AT SUPPORT" conflict must NOT
# continue to block bearish continuation.
#
# This does NOT generate BUY / SELL.
# It only corrects the setup state before Step 15.
# ============================================================

breakout_patch = (
    setup_analysis.get(
        "breakout_location",
        {}
    )
    or {}
)

post_breakout_continuation = bool(
    breakout_patch.get(
        "post_breakout_continuation",
        False
    )
)

breakout_direction = str(
    breakout_patch.get(
        "breakout_direction",
        "NONE"
    )
).upper().strip()

holding_above_resistance = bool(
    breakout_patch.get(
        "holding_above_resistance",
        False
    )
)

holding_below_support = bool(
    breakout_patch.get(
        "holding_below_support",
        False
    )
)

breakout_age = breakout_patch.get(
    "breakout_age"
)

try:

    breakout_age = (
        int(breakout_age)
        if breakout_age is not None
        else None
    )

except Exception:

    breakout_age = None


# ============================================================
# LONG POST-BREAKOUT CONTINUATION
# ============================================================

if (
    post_breakout_continuation
    and
    breakout_direction == "BULLISH"
    and
    holding_above_resistance
    and
    breakout_age is not None
    and
    breakout_age <= 5
    and
    setup_analysis.get(
        "setup_direction",
        "NONE"
    ) == "LONG"
):

    setup_analysis[
        "setup_classification"
    ] = (
        "LONG POST-BREAKOUT "
        "CONTINUATION"
    )

    setup_analysis[
        "location_effect"
    ] = "POSITIVE"

    setup_analysis[
        "location_quality"
    ] = "POSITIVE"

    setup_analysis.setdefault(
        "classification_reasons",
        []
    ).append(
        "Recent bullish breakout changes "
        "the previous resistance condition "
        "into a post-breakout continuation state."
    )

    setup_analysis[
        "classification_reasons"
    ].append(
        "Price is holding above the former "
        "resistance level."
    )

    setup_analysis[
        "classification_reasons"
    ].append(
        f"Breakout occurred "
        f"{breakout_age} candle(s) ago."
    )


# ============================================================
# SHORT POST-BREAKDOWN CONTINUATION
# ============================================================

elif (
    post_breakout_continuation
    and
    breakout_direction == "BEARISH"
    and
    holding_below_support
    and
    breakout_age is not None
    and
    breakout_age <= 5
    and
    setup_analysis.get(
        "setup_direction",
        "NONE"
    ) == "SHORT"
):

    setup_analysis[
        "setup_classification"
    ] = (
        "SHORT POST-BREAKDOWN "
        "CONTINUATION"
    )

    setup_analysis[
        "location_effect"
    ] = "POSITIVE"

    setup_analysis[
        "location_quality"
    ] = "POSITIVE"

    setup_analysis.setdefault(
        "classification_reasons",
        []
    ).append(
        "Recent bearish breakdown changes "
        "the previous support condition "
        "into a post-breakdown continuation state."
    )

    setup_analysis[
        "classification_reasons"
    ].append(
        "Price is holding below the former "
        "support level."
    )

    setup_analysis[
        "classification_reasons"
    ].append(
        f"Breakdown occurred "
        f"{breakout_age} candle(s) ago."
    )
# ============================================================
# STEP 15 — ENTRY TRIGGER CLASSIFICATION
# ============================================================
#
# PURPOSE
# -------
# Determine whether the CURRENT candle provides enough
# confirmation for the classified setup to remain valid
# for the NEXT candle.
#
# IMPORTANT
# ---------
# This does NOT generate BUY / SELL.
#
# It only determines:
#
#     VALID TRIGGER
#     DEVELOPING TRIGGER
#     NO TRIGGER
#
# Step 14 will use this information later.
# ============================================================

def classify_entry_trigger(
    sequence,
    setup_analysis
):
    """
    STEP 15 — ENTRY TRIGGER CLASSIFICATION

    This layer evaluates the current candle as confirmation
    for the already-classified setup.

    It does NOT predict the next candle directly and does
    NOT generate a BUY / SELL signal.
    """

    sequence = sequence or {}
    setup_analysis = setup_analysis or {}

    # ========================================================
    # SAFE INPUTS
    # ========================================================

    setup_direction = str(
        setup_analysis.get(
            "setup_direction",
            "NONE"
        )
    ).upper().strip()

    setup_classification = str(
        setup_analysis.get(
            "setup_classification",
            ""
        )
    ).upper().strip()

    location_effect = str(
        setup_analysis.get(
            "location_effect",
            "UNKNOWN"
        )
    ).upper().strip()

    candle_alignment = str(
        setup_analysis.get(
            "candle_alignment",
            "UNKNOWN"
        )
    ).upper().strip()

    candle_strength = str(
        setup_analysis.get(
            "candle_strength",
            "UNKNOWN"
        )).upper().strip()

    rejection_status = str(
        setup_analysis.get(
            "rejection_status",
            ""
        )
    ).upper().strip()

    event_alignment = str(
        setup_analysis.get(
            "event_alignment",
            "NEUTRAL"
        )
    ).upper().strip()

    # ========================================================
    # PATCH 26 — POST-BREAKOUT CONTINUATION INPUTS
    # ========================================================

    breakout_location = (
        setup_analysis.get(
            "breakout_location",
            {}
        )
        or {}
    )

    post_breakout_continuation = bool(
        breakout_location.get(
            "post_breakout_continuation",
            False
        )
    )

    breakout_direction = str(
        breakout_location.get(
            "breakout_direction",
            "NONE"
        )
    ).upper().strip()

    holding_above_resistance = bool(
        breakout_location.get(
            "holding_above_resistance",
            False
        )
    )

    holding_below_support = bool(
        breakout_location.get(
            "holding_below_support",
            False
        )
    )

    breakout_age = (
        breakout_location.get(
            "breakout_age"
        )
    )

    try:

        breakout_age = (
            int(breakout_age)
            if breakout_age is not None
            else None
        )

    except Exception:

        breakout_age = None
    
    try:

        body_percentage = float(
            sequence.get(
                "body_percentage",
                0
            ) or 0
        )

    except Exception:

        body_percentage = 0.0

    try:

        detection_confidence = float(
            sequence.get(
                "current_confidence",
                0
            ) or 0
        )

    except Exception:

        detection_confidence = 0.0

    try:

        sequence_integrity = float(
            sequence.get(
                "sequence_integrity",
                0
            ) or 0
        )

    except Exception:

        sequence_integrity = 0.0

    # ========================================================
    # DEFAULT RESULT
    # ========================================================

    trigger = "NO TRIGGER"

    trigger_quality = "NONE"

    trigger_direction = "NONE"

    trigger_score = 0

    trigger_reasons = []

    # ========================================================
    # NO STRUCTURAL DIRECTION
    # ========================================================

    if setup_direction not in (
        "LONG",
        "SHORT"
    ):

        trigger_reasons.append(
            "No directional setup exists."
        )

        return {
            "entry_trigger":
                trigger,

            "trigger_quality":
                trigger_quality,

            "trigger_direction":
                trigger_direction,

            "trigger_score":
                trigger_score,

            "trigger_reasons":
                trigger_reasons
        }

    # ========================================================
    # HARD BLOCK — SETUP CLASSIFICATION ALREADY SAYS WAIT
    # ========================================================

    if setup_classification.startswith(
        "WAIT"
    ):

        trigger_reasons.append(
            "Setup classification is currently "
            "WAIT."
        )

        trigger_reasons.append(
            "The current candle has not provided "
            "enough confirmation for the setup."
        )

        return {
            "entry_trigger":
                trigger,

            "trigger_quality":
                trigger_quality,

            "trigger_direction":
                trigger_direction,

            "trigger_score":
                trigger_score,

            "trigger_reasons":
                trigger_reasons
        }

    # ========================================================
    # HARD BLOCK — COUNTER-DIRECTIONAL CANDLE
    # ========================================================

    if (
        candle_alignment ==
        "COUNTER-DIRECTIONAL"
    ):

        trigger_reasons.append(
            "Current candle is "
            "counter-directional."
        )

        trigger_reasons.append(
            "A counter-directional candle does not "
            "confirm continuation."
        )

        return {
            "entry_trigger":
                trigger,

            "trigger_quality":
                trigger_quality,

            "trigger_direction":
                trigger_direction,

            "trigger_score":
                trigger_score,

            "trigger_reasons":
                trigger_reasons
        }

    # ========================================================
    # HARD BLOCK — MAJOR REJECTION
    # ========================================================

    major_rejection = (
        rejection_status == "MAJOR REJECTION"
        or
        rejection_status == "STRONG REJECTION"
    )

    if major_rejection:

        trigger_reasons.append(
            "Current candle shows strong "
            "directional rejection."
        )

        trigger_reasons.append(
            "The rejection prevents the candle "
            "from being treated as a clean entry trigger."
        )

        return {
            "entry_trigger":
                trigger,

            "trigger_quality":
                trigger_quality,

            "trigger_direction":
                trigger_direction,

            "trigger_score":
                trigger_score,

            "trigger_reasons":
                trigger_reasons
        }

    # ========================================================
    # DETERMINE TRIGGER DIRECTION
    # ========================================================

    if setup_direction == "LONG":

        trigger_direction = "LONG"

    elif setup_direction == "SHORT":

        trigger_direction = "SHORT"

    # ========================================================
    # CANDLE MUST AGREE WITH SETUP
    # ========================================================

    if candle_alignment != "ALIGNED":

        trigger_reasons.append(
            "Current candle does not provide "
            "directional confirmation."
        )

        return {
            "entry_trigger":
                trigger,

            "trigger_quality":
                trigger_quality,

            "trigger_direction":
                trigger_direction,

            "trigger_score":
                trigger_score,

            "trigger_reasons":
                trigger_reasons
        }

    trigger_reasons.append(
        "Current candle agrees with the "
        "structural setup direction."
    )

    # ========================================================
    # PATCH 26 — POST-BREAKOUT CONTINUATION
    # ========================================================
    #
    # A recent breakout that is still holding beyond the
    # broken level is stronger evidence than ordinary
    # mid-range continuation.
    #
    # This does NOT create a BUY / SELL signal.
    # It only improves the ENTRY TRIGGER assessment.
    # ========================================================

    if (
        post_breakout_continuation
        and
        breakout_age is not None
        and
        breakout_age <= 5
    ):

        if (
            setup_direction == "LONG"
            and
            breakout_direction == "BULLISH"
            and
            holding_above_resistance
        ):

            trigger_score += 15

            trigger_reasons.append(
                "Recent bullish breakout is holding above resistance."
            )

            trigger_reasons.append(
                f"Breakout occurred {breakout_age} candle(s) ago."
            )

            trigger_reasons.append(
                "Post-breakout continuation supports the LONG trigger."
            )

        elif (
            setup_direction == "SHORT"
            and
            breakout_direction == "BEARISH"
            and
            holding_below_support
        ):

            trigger_score += 15

            trigger_reasons.append(
                "Recent bearish breakdown is holding below support."
            )

            trigger_reasons.append(
                f"Breakdown occurred {breakout_age} candle(s) ago."
            )

            trigger_reasons.append(
                "Post-breakdown continuation supports the SHORT trigger."
            )

    # ========================================================
    # BODY STRENGTH
    # ========================================================

    if candle_strength == "STRONG":

        trigger_score += 40

        trigger_reasons.append(
            "Current candle has strong "
            "body dominance."
        )

    elif candle_strength == "MODERATE":

        trigger_score += 30

        trigger_reasons.append(
            "Current candle has moderate "
            "body dominance."
        )

    elif candle_strength == "WEAK":

        trigger_score += 15

        trigger_reasons.append(
            "Current candle is aligned but "
            "body strength is weak."
        )

    else:

        trigger_score += 5

        trigger_reasons.append(
            "Current candle does not show "
            "clear body dominance."
        )

    # ========================================================
    # LOCATION EFFECT
    # ========================================================

    if location_effect == "POSITIVE":

        trigger_score += 30

        trigger_reasons.append(
            "Price location supports the "
            "setup direction."
        )

    elif location_effect == "NEUTRAL":

        trigger_score += 15

        trigger_reasons.append(
            "Price location is neutral to "
            "the setup direction."
        )

    elif location_effect == "CAUTION":

        trigger_score += 5

        trigger_reasons.append(
            "A nearby opposing level reduces "
            "trigger quality."
        )

    elif location_effect == "NEGATIVE":

        trigger_score -= 20

        trigger_reasons.append(
            "Price location conflicts with "
            "the setup direction."
        )

    # ========================================================
    # EVENT ALIGNMENT
    # ========================================================

    if event_alignment == "ALIGNED":

        trigger_score += 20

        trigger_reasons.append(
            "The latest structural event agrees "
            "with the setup direction."
        )

    elif event_alignment == "COUNTER-DIRECTIONAL":

        trigger_score -= 10

        trigger_reasons.append(
            "The latest structural event is "
            "counter-directional."
        )

    # ========================================================
    # DATA QUALITY
    # ========================================================

    if detection_confidence >= 85:

        trigger_score += 5

    elif detection_confidence < 60:

        trigger_score -= 10

        trigger_reasons.append(
            "Detection confidence is below "
            "the preferred trigger threshold."
        )

    if sequence_integrity >= 90:

        trigger_score += 5

    elif sequence_integrity < 70:

        trigger_score -= 10

        trigger_reasons.append(
            "Sequence integrity is below "
            "the preferred trigger threshold."
        )

    # ========================================================
    # NORMALISE SCORE
    # ========================================================

    trigger_score = max(
        0,
        min(
            100,
            int(
                round(
                    trigger_score
                )
            )
        )
    )

    # ========================================================
    # FINAL TRIGGER CLASSIFICATION
    # ========================================================

    if trigger_score >= 70:

        if (
            post_breakout_continuation
            and
            breakout_direction == "BULLISH"
            and
            trigger_direction == "LONG"
        ):

            trigger = (
                "VALID LONG POST-BREAKOUT TRIGGER"
            )

        elif (
            post_breakout_continuation
            and
            breakout_direction == "BEARISH"
            and
            trigger_direction == "SHORT"
        ):

            trigger = (
                "VALID SHORT POST-BREAKDOWN TRIGGER"
            )

        else:

            trigger = (
                f"VALID {trigger_direction} TRIGGER"
            )

        trigger_quality = "STRONG"

        trigger_reasons.append(
            "Current candle provides sufficient "
            "confirmation for the classified setup."
        )

        trigger_reasons.append(
            "Current candle provides sufficient "
            "confirmation for the classified setup."
        )

    elif trigger_score >= 50:

        trigger = (
            f"DEVELOPING {trigger_direction} TRIGGER"
        )

        trigger_quality = "MODERATE"

        trigger_reasons.append(
            "The setup has some confirmation, "
            "but the trigger is not yet strong enough."
        )

    else:

        trigger = "NO TRIGGER"

        trigger_quality = "NONE"

        trigger_reasons.append(
            "Current candle confirmation is "
            "insufficient."
        )

    # ========================================================
    # RETURN
    # ========================================================

    return {

        "entry_trigger":
            trigger,

        "trigger_quality":
            trigger_quality,

        "trigger_direction":
            trigger_direction,

        "trigger_score":
            trigger_score,

        "trigger_reasons":
            trigger_reasons
    }

# ============================================================
# RUN STEP 15 — ENTRY TRIGGER CLASSIFICATION
# ============================================================

# ============================================================
# STEP 15 INPUT DEBUG
# ============================================================

with st.expander(
    "Entry Trigger Input Debug",
    expanded=True
):

    st.write(
        "**Setup Classification received by Step 15:**",
        setup_analysis.get(
            "setup_classification",
            "MISSING"
        )
    )

    st.write(
        "**Location Effect received by Step 15:**",
        setup_analysis.get(
            "location_effect",
            "MISSING"
        )
    )

    st.write(
        "**Candle Alignment received by Step 15:**",
        setup_analysis.get(
            "candle_alignment",
            "MISSING"
        )
    )

    st.write(
        "**Candle Strength received by Step 15:**",
        setup_analysis.get(
            "candle_strength",
            "MISSING"
        )
    )

    st.write(
        "**Rejection Status received by Step 15:**",
        setup_analysis.get(
            "rejection_status",
            "MISSING"
        )
    )

    st.write(
        "**Event Alignment received by Step 15:**",
        setup_analysis.get(
            "event_alignment",
            "MISSING"
        )
    )

    st.write(
        "**Post-Breakout Continuation received by Step 15:**",
        setup_analysis.get(
            "breakout_location",
            {}
        ).get(
            "post_breakout_continuation",
            False
        )
    )

    st.write(
        "**Breakout Direction received by Step 15:**",
        setup_analysis.get(
            "breakout_location",
            {}
        ).get(
            "breakout_direction",
            "NONE"
        )
    )

    st.write(
        "**Breakout Age received by Step 15:**",
        setup_analysis.get(
            "breakout_location",
            {}
        ).get(
            "breakout_age",
            "UNKNOWN"
        )
    )
entry_trigger = classify_entry_trigger(
    sequence,
    setup_analysis
)

# Store the trigger information for later
# Step 14 integration.

setup_analysis[
    "entry_trigger"
] = entry_trigger[
    "entry_trigger"
]

setup_analysis[
    "trigger_quality"
] = entry_trigger[
    "trigger_quality"
]

setup_analysis[
    "trigger_direction"
] = entry_trigger[
    "trigger_direction"
]

setup_analysis[
    "trigger_score"
] = entry_trigger[
    "trigger_score"
]

setup_analysis[
    "trigger_reasons"
] = entry_trigger[
    "trigger_reasons"
]

# ============================================================
# PATCH 16 — CONFIRMATION ENGINE
# ============================================================
#
# PURPOSE
# -------
# Determine whether the current setup has enough confirmation
# to justify allowing the NEXT-CANDLE decision layer to proceed.
#
# IMPORTANT
# ---------
# This patch does NOT generate BUY / SELL.
# It does NOT change the existing signal engine yet.
#
# It creates a separate confirmation state that we will test
# before connecting it to the final signal decision.
# ============================================================

def evaluate_confirmation(
    sequence,
    setup_analysis
):
    """
    PATCH 16 — CONFIRMATION ENGINE

    Produces:

        CONFIRMED LONG
        CONFIRMED SHORT

        DEVELOPING LONG CONFIRMATION
        DEVELOPING SHORT CONFIRMATION

        WAIT — STRUCTURAL CONFIRMATION REQUIRED
        WAIT — NO ENTRY TRIGGER
        WAIT — LOCATION CONFLICT

        REJECTED — MAJOR CANDLE REJECTION

        NO CONFIRMATION

    This layer does not generate a trading signal.
    """

    sequence = sequence or {}
    setup_analysis = setup_analysis or {}

    # ========================================================
    # SAFE INPUTS
    # ========================================================

    setup_direction = str(
        setup_analysis.get(
            "setup_direction",
            "NONE"
        )
    ).upper().strip()

    entry_trigger = str(
        setup_analysis.get(
            "entry_trigger",
            "NO TRIGGER"
        )
    ).upper().strip()

    trigger_quality = str(
        setup_analysis.get(
            "trigger_quality",
            "NONE"
        )
    ).upper().strip()

    try:

        trigger_score = float(
            setup_analysis.get(
                "trigger_score",
                0
            ) or 0
        )

    except Exception:

        trigger_score = 0.0

    candle_alignment = str(
        setup_analysis.get(
            "candle_alignment",
            "UNKNOWN"
        )
    ).upper().strip()

    candle_strength = str(
        setup_analysis.get(
            "candle_strength",
            "UNKNOWN"
        )
    ).upper().strip()

    rejection_status = str(
        setup_analysis.get(
            "rejection_status",
            "UNKNOWN"
        )
    ).upper().strip()

    event_alignment = str(
        setup_analysis.get(
            "event_alignment",
            "NEUTRAL"
        )
    ).upper().strip()

    location_effect = str(
        setup_analysis.get(
            "location_effect",
            "UNKNOWN"
        )
    ).upper().strip()

    # ========================================================
    # PATCH 36 — EFFECTIVE STRUCTURAL EVENT ALIGNMENT
    # ========================================================
    #
    # The displayed/latest BOS-CHoCH event can be historical.
    # If a newer completed HH->HL / LL->LH sequence has formed
    # after that event and the current structural bias agrees
    # with the setup, the newer regime supersedes the stale event.
    #
    # Keep the original event_alignment unchanged for audit
    # transparency. Use effective_event_alignment only for this
    # confirmation decision.
    # ========================================================

    effective_event_alignment = event_alignment
    stale_event_superseded_for_confirmation = False

    try:
        current_candle_index = int(
            sequence.get(
                "count",
                0
            ) or 0
        ) - 1
    except Exception:
        current_candle_index = -1

    try:
        current_sequence_index = int(
            sequence.get(
                "structural_sequence_index",
                -1
            )
        )
    except Exception:
        current_sequence_index = -1

    last_event = sequence.get(
        "last_bos_choch",
        None
    )

    try:
        last_event_index = int(
            last_event.get(
                "candle_index",
                -1
            )
        ) if isinstance(last_event, dict) else -1
    except Exception:
        last_event_index = -1

    last_event_age = (
        current_candle_index - last_event_index
        if current_candle_index >= 0 and last_event_index >= 0
        else None
    )

    current_sequence_age = (
        current_candle_index - current_sequence_index
        if current_candle_index >= 0 and current_sequence_index >= 0
        else None
    )

    current_structure_for_confirmation = str(
        sequence.get(
            "swing_current_structure",
            sequence.get(
                "current_structure",
                sequence.get(
                    "structural_sequence",
                    "UNKNOWN"
                )
            )
        )
    ).upper().strip()

    current_bias_for_confirmation = str(
        sequence.get(
            "structural_bias",
            sequence.get(
                "bos_choch_bias",
                "UNKNOWN"
            )
        )
    ).upper().strip()

    current_regime_aligned = (
        (
            setup_direction == "LONG"
            and
            current_bias_for_confirmation == "BULLISH"
            and
            (
                "HIGHER HIGH" in current_structure_for_confirmation
                or "HIGHER LOW" in current_structure_for_confirmation
                or "BULLISH" in current_structure_for_confirmation
                or "HH" in current_structure_for_confirmation
                or "HL" in current_structure_for_confirmation
            )
        )
        or
        (
            setup_direction == "SHORT"
            and
            current_bias_for_confirmation == "BEARISH"
            and
            (
                "LOWER HIGH" in current_structure_for_confirmation
                or "LOWER LOW" in current_structure_for_confirmation
                or "BEARISH" in current_structure_for_confirmation
                or "LH" in current_structure_for_confirmation
                or "LL" in current_structure_for_confirmation
            )
        )
    )

    if (
        event_alignment == "COUNTER-DIRECTIONAL"
        and
        last_event_age is not None
        and
        last_event_age > 12
        and
        current_sequence_index >= 0
        and
        current_sequence_age is not None
        and
        current_sequence_age <= 12
        and
        current_sequence_index > last_event_index
        and
        current_regime_aligned
    ):

        effective_event_alignment = "ALIGNED"
        stale_event_superseded_for_confirmation = True

    # ========================================================
    # DEFAULTS
    # ========================================================

    confirmation_status = "NO CONFIRMATION"

    confirmation_quality = "NONE"

    confirmation_score = 0

    confirmation_reasons = []

    # ========================================================
    # DIRECTION CHECK
    # ========================================================

    if setup_direction not in (
        "LONG",
        "SHORT"
    ):

        confirmation_reasons.append(
            "No valid directional setup exists."
        )

        return {
            "confirmation_status":
                confirmation_status,

            "confirmation_quality":
                confirmation_quality,

            "confirmation_score":
                confirmation_score,

            "confirmation_reasons":
                confirmation_reasons
        }

    # ========================================================
    # 1. ENTRY TRIGGER CONTRIBUTION — 30 POINTS
    # ========================================================

    if trigger_quality == "STRONG":

        confirmation_score += 30

        confirmation_reasons.append(
            "Entry trigger is strong."
        )

    elif trigger_quality == "MODERATE":

        confirmation_score += 20

        confirmation_reasons.append(
            "Entry trigger is developing with moderate quality."
        )

    else:

        confirmation_reasons.append(
            "Entry trigger has not reached a usable confirmation quality."
        )

    # ========================================================
    # 2. CANDLE ALIGNMENT — 20 POINTS
    # ========================================================

    if candle_alignment == "ALIGNED":

        confirmation_score += 20

        confirmation_reasons.append(
            "Current candle agrees with the setup direction."
        )

    else:

        confirmation_reasons.append(
            "Current candle is not fully aligned with the setup direction."
        )

    # ========================================================
    # 3. CANDLE STRENGTH — 15 POINTS
    # ========================================================

    if candle_strength == "STRONG":

        confirmation_score += 15

        confirmation_reasons.append(
            "Current candle has strong directional body strength."
        )

    elif candle_strength == "MODERATE":

        confirmation_score += 10

        confirmation_reasons.append(
            "Current candle has moderate directional body strength."
        )

    elif candle_strength == "WEAK":

        confirmation_score += 5

        confirmation_reasons.append(
            "Current candle is aligned but relatively weak."
        )

    # ========================================================
    # 4. REJECTION — 15 POINTS
    # ========================================================

    major_rejection = (
        rejection_status == "MAJOR REJECTION"
        or
        rejection_status == "STRONG REJECTION"
    )

    no_major_rejection = (
        rejection_status == "NO MAJOR REJECTION"
    )

    if major_rejection:

        confirmation_reasons.append(
            "Major candle rejection prevents confirmation."
        )

    elif no_major_rejection:

        confirmation_score += 15

        confirmation_reasons.append(
            "Current candle shows no major rejection."
        )

    else:

        confirmation_reasons.append(
            "Rejection status is not clean enough for full confirmation."
        )

    # ========================================================
    # 5. STRUCTURAL EVENT — 10 POINTS
    # ========================================================

    if effective_event_alignment == "ALIGNED":

        confirmation_score += 10

        if stale_event_superseded_for_confirmation:

            confirmation_reasons.append(
                "Latest structural event is stale; a newer current "
                "structural regime supersedes it."
            )

        else:

            confirmation_reasons.append(
                "Latest structural event agrees with the setup direction."
            )

    elif effective_event_alignment == "NEUTRAL":

        confirmation_score += 5

        confirmation_reasons.append(
            "Latest structural event is neutral to the setup direction."
        )

    elif effective_event_alignment == "COUNTER-DIRECTIONAL":

        confirmation_reasons.append(
            "Latest structural event conflicts with the setup direction."
        )

    # ========================================================
    # 6. PRICE LOCATION — 10 POINTS
    # ========================================================

    if location_effect == "POSITIVE":

        confirmation_score += 10

        confirmation_reasons.append(
            "Price location supports the setup direction."
        )

    elif location_effect == "NEUTRAL":

        confirmation_score += 5

        confirmation_reasons.append(
            "Price location is neutral to the setup direction."
        )

    elif location_effect == "CAUTION":

        confirmation_score += 2

        confirmation_reasons.append(
            "Price location introduces caution."
        )

    elif location_effect == "NEGATIVE":

        confirmation_reasons.append(
            "Price location conflicts with the setup direction."
        )

    # ========================================================
    # NORMALISE
    # ========================================================

    confirmation_score = max(
        0,
        min(
            100,
            int(
                round(
                    confirmation_score
                )
            )
        )
    )

    # ========================================================
    # HARD BLOCK — MAJOR REJECTION
    # ========================================================

    if major_rejection:

        confirmation_status = (
            "REJECTED — MAJOR CANDLE REJECTION"
        )

        confirmation_quality = "NONE"

        return {
            "confirmation_status":
                confirmation_status,

            "confirmation_quality":
                confirmation_quality,

            "confirmation_score":
                confirmation_score,

            "confirmation_reasons":
                confirmation_reasons
        }

    # ========================================================
    # HARD BLOCK — NO ENTRY TRIGGER
    # ========================================================

    if entry_trigger == "NO TRIGGER":

        confirmation_status = (
            "WAIT — NO ENTRY TRIGGER"
        )

        confirmation_quality = "NONE"

        confirmation_reasons.append(
            "Confirmation cannot proceed until an entry trigger exists."
        )

        return {
            "confirmation_status":
                confirmation_status,

            "confirmation_quality":
                confirmation_quality,

            "confirmation_score":
                confirmation_score,

            "confirmation_reasons":
                confirmation_reasons
        }

    # ========================================================
    # STRUCTURAL CONFLICT
    #
    # A counter-directional EVENT does not automatically mean
    # reversal. It means the current setup is not yet fully
    # confirmed.
    # ========================================================

    if effective_event_alignment == "COUNTER-DIRECTIONAL":

        confirmation_status = (
            "WAIT — STRUCTURAL CONFIRMATION REQUIRED"
        )

        confirmation_quality = "MODERATE"

        confirmation_reasons.append(
            "The current candle has confirmation, but the latest "
            "structural event is still counter-directional."
        )

        confirmation_reasons.append(
            "The engine will not treat this as fully confirmed "
            "until structural evidence agrees with the setup."
        )

        return {
            "confirmation_status":
                confirmation_status,

            "confirmation_quality":
                confirmation_quality,

            "confirmation_score":
                confirmation_score,

            "confirmation_reasons":
                confirmation_reasons
        }

    # ========================================================
    # LOCATION CONFLICT
    # ========================================================

    if location_effect == "NEGATIVE":

        confirmation_status = (
            "WAIT — LOCATION CONFLICT"
        )

        confirmation_quality = "LOW"

        confirmation_reasons.append(
            "The setup is facing an opposing price-location condition."
        )

        return {
            "confirmation_status":
                confirmation_status,

            "confirmation_quality":
                confirmation_quality,

            "confirmation_score":
                confirmation_score,

            "confirmation_reasons":
                confirmation_reasons
        }

    # ========================================================
    # FULL CONFIRMATION
    # ========================================================

    if (
        trigger_score >= 70
        and
        candle_alignment == "ALIGNED"
        and
        effective_event_alignment == "ALIGNED"
        and
        no_major_rejection
        and
        location_effect != "NEGATIVE"
    ):

        confirmation_status = (
            f"CONFIRMED {setup_direction}"
        )

        confirmation_quality = "STRONG"

        confirmation_reasons.append(
            "Entry trigger, candle direction, structural event, "
            "and price location are aligned."
        )

        confirmation_reasons.append(
            "The setup has passed the confirmation gate."
        )

    # ========================================================
    # DEVELOPING CONFIRMATION
    # ========================================================

    elif confirmation_score >= 50:

        confirmation_status = (
            f"DEVELOPING {setup_direction} CONFIRMATION"
        )

        confirmation_quality = "MODERATE"

        confirmation_reasons.append(
            "The setup has meaningful confirmation but has not "
            "passed all confirmation gates."
        )

    # ========================================================
    # INSUFFICIENT CONFIRMATION
    # ========================================================

    else:

        confirmation_status = (
            "WAIT — INSUFFICIENT CONFIRMATION"
        )

        confirmation_quality = "LOW"

        confirmation_reasons.append(
            "The current evidence is not sufficient for confirmation."
        )

    return {
        "confirmation_status":
            confirmation_status,

        "confirmation_quality":
            confirmation_quality,

        "confirmation_score":
            confirmation_score,

        "confirmation_reasons":
            confirmation_reasons
    }

# ============================================================
# PATCH 17 — STRUCTURAL CONFIRMATION ENGINE
# ============================================================
#
# PURPOSE
# -------
# Determine whether the current structural state has actually
# confirmed the setup direction after a counter-directional
# structural event.
#
# IMPORTANT
# ---------
# A counter-directional CHoCH does NOT automatically mean
# reversal.
#
# A candle reclaiming the broken structural level is treated
# as DEVELOPING evidence.
#
# A new directional BOS after the counter-directional event
# is treated as STRUCTURAL CONFIRMATION.
#
# This patch does NOT generate BUY / SELL.
# ============================================================

def evaluate_structural_confirmation(
    sequence,
    setup_analysis
):
    """
    PATCH 17 — STRUCTURAL CONFIRMATION ENGINE

    Returns:

        CONFIRMED LONG
        CONFIRMED SHORT

        DEVELOPING LONG — LEVEL RECLAIMED
        DEVELOPING SHORT — LEVEL RECLAIMED

        WAIT — STRUCTURAL BOS REQUIRED

        WAIT — STRUCTURAL DATA INSUFFICIENT

    The score is an evidence score.
    It is NOT a probability of winning.
    """

    sequence = sequence or {}
    setup_analysis = setup_analysis or {}

    # ========================================================
    # 1. SAFE INPUTS
    # ========================================================

    setup_direction = str(
        setup_analysis.get(
            "setup_direction",
            "NONE"
        )
    ).upper().strip()

    structural_bias = str(
        sequence.get(
            "structural_bias",
            sequence.get(
                "bos_choch_bias",
                "UNKNOWN"
            )
        )
    ).upper().strip()

    events = sequence.get(
        "bos_choch_events",
        []
    )

    if not isinstance(events, list):

        events = []

    # ========================================================
    # 2. CURRENT CANDLE INDEX
    # ========================================================

    try:

        candle_count = int(
            sequence.get(
                "count",
                0
            ) or 0
        )

    except Exception:

        candle_count = 0

    if candle_count > 0:

        current_candle_index = (
            candle_count - 1
        )

    else:

        current_candle_index = None

    # ========================================================
    # 3. CURRENT CLOSE
    #
    # Chart coordinates:
    #
    # Smaller Y = higher price
    # Larger Y   = lower price
    # ========================================================

    current_close_y = None

    candles = sequence.get(
        "candles",
        []
    )

    if isinstance(candles, list) and candles:

        try:

            current_close_y = float(
                candles[-1]["close"]
            )

        except Exception:

            current_close_y = None

    # ========================================================
    # 4. NORMALISE EVENTS
    # ========================================================

    normalised_events = []

    for event in events:

        if not isinstance(event, dict):

            continue

        event_name = str(
            event.get(
                "event",
                ""
            )
        ).upper().strip()

        event_direction = str(
            event.get(
                "direction",
                ""
            )
        ).upper().strip()

        try:

            candle_index = int(
                event.get(
                    "candle_index",
                    -1
                )
            )

        except Exception:

            candle_index = -1

        try:

            level_price = float(
                event.get(
                    "level_price"
                )
            )

        except Exception:

            level_price = None

        normalised_events.append(
            {
                "event":
                    event_name,

                "direction":
                    event_direction,

                "candle_index":
                    candle_index,

                "level_price":
                    level_price,

                "level_type":
                    event.get(
                        "level_type",
                        "UNKNOWN"
                    ),

                "raw":
                    event
            }
        )

    normalised_events.sort(
        key=lambda event:
        event["candle_index"]
    )
    
    # ========================================================
    # PATCH 18 — LATEST STRUCTURAL EVENT
    # ========================================================
    
    latest_structural_event = None
    latest_structural_event_age = None
    
    if normalised_events:
    
        latest_structural_event = (
            normalised_events[-1]
        )
    
        if current_candle_index is not None:
    
            try:
    
                latest_structural_event_age = (
                    current_candle_index
                    -
                    latest_structural_event[
                        "candle_index"
                    ]
                )
    
            except Exception:
    
                latest_structural_event_age = None
    
    # ========================================================
    # 5. DEFAULT RESULT
    # ========================================================
    
    confirmation_status = (
        "WAIT — STRUCTURAL DATA INSUFFICIENT"
    )
    
    confirmation_quality = "NONE"
    
    confirmation_score = 0
    
    reference_level_y = None
    
    reference_level_type = "NONE"
    
    current_reclaimed = False
    
    confirming_event = None
    
    counter_event = None
    
    structural_reasons = []

    # ========================================================
    # 6. VALIDATE DIRECTION
    # ========================================================

    if setup_direction not in (
        "LONG",
        "SHORT"
    ):

        structural_reasons.append(
            "No valid LONG or SHORT setup direction exists."
        )

        return {
            "structural_confirmation_status":
                confirmation_status,

            "structural_confirmation_quality":
                confirmation_quality,

            "structural_confirmation_score":
                confirmation_score,

            "structural_reference_level_y":
                reference_level_y,

            "structural_reference_level_type":
                reference_level_type,

            "structural_current_close_y":
                current_close_y,

            "structural_level_reclaimed":
                current_reclaimed,

            "structural_confirming_event":
                confirming_event,

            "structural_counter_event":
                counter_event,

            "structural_confirmation_reasons":
                structural_reasons,
            
            "structural_latest_event":
                latest_structural_event,
            
            "structural_latest_event_age":
                latest_structural_event_age
        }

    # ========================================================
    # 7. EXPECTED / OPPOSITE EVENTS
    # ========================================================

    if setup_direction == "LONG":

        expected_bos = "BULLISH BOS"

        expected_direction = "BULLISH"

        opposite_direction = "BEARISH"

    else:

        expected_bos = "BEARISH BOS"

        expected_direction = "BEARISH"

        opposite_direction = "BULLISH"

    # ========================================================
    # 8. FIND LATEST COUNTER-DIRECTIONAL EVENT
    # ========================================================

    counter_events = [

        event

        for event in normalised_events

        if (
            event["direction"]
            ==
            opposite_direction
        )
    ]

    if counter_events:

        counter_event = counter_events[-1]

        reference_level_y = (
            counter_event[
                "level_price"
            ]
        )

        reference_level_type = (
            counter_event[
                "level_type"
            ]
        )

    # ========================================================
    # 9. FIND CONFIRMING BOS
    #
    # We specifically require a BOS in the setup direction.
    #
    # A CHoCH in the correct direction is NOT enough to call
    # the structure fully confirmed.
    # ========================================================

    directional_bos_events = [

        event

        for event in normalised_events

        if (
            event["event"]
            ==
            expected_bos
            and
            event["direction"]
            ==
            expected_direction
        )
    ]

    # --------------------------------------------------------
    # If there was a counter-directional event, the confirming
    # BOS must occur AFTER that event.
    # --------------------------------------------------------

    if counter_event is not None:

        confirming_candidates = [

            event

            for event in directional_bos_events

            if (
                event["candle_index"]
                >
                counter_event["candle_index"]
            )
        ]

    else:

        confirming_candidates = (
            directional_bos_events
        )

    if confirming_candidates:

        confirming_event = (
            confirming_candidates[-1]
        )

    # ========================================================
    # 10. FRESH CONFIRMING STRUCTURAL BOS
    # ========================================================
    #
    # A directional BOS is only considered a confirming BOS
    # when:
    #
    #   1. It is in the setup direction.
    #   2. It occurred after the counter-directional event.
    #   3. It is recent enough to support a NEXT-CANDLE decision.
    #
    # IMPORTANT:
    #
    # A historical BOS may still exist in the event history,
    # but it must NOT be treated as current structural
    # confirmation for the next candle.
    #
    # Fresh BOS window:
    #
    #   0–5 candles old = fresh
    #
    # Age 0 is allowed because the reconstructed current
    # candle may itself be the candle that produced the BOS.
    # ========================================================
    
    fresh_confirming_event = None
    
    if confirming_event is not None:
    
        if current_candle_index is not None:
    
            try:
    
                confirming_event_age = (
                    current_candle_index
                    -
                    confirming_event[
                        "candle_index"
                    ]
                )
    
            except Exception:
    
                confirming_event_age = None
    
        else:
    
            confirming_event_age = None
    
    else:
    
        confirming_event_age = None
    
    
    # ========================================================
    # ACCEPT FRESH CONFIRMING BOS
    # ========================================================
    
    if (
        confirming_event is not None
        and
        confirming_event_age is not None
        and
        0 <= confirming_event_age <= 5
    ):
    
        fresh_confirming_event = (
            confirming_event
        )
    
        confirmation_status = (
            f"CONFIRMED {setup_direction}"
        )
    
        confirmation_quality = "STRONG"
    
        confirmation_score = 100
    
        structural_reasons.append(
            f"{expected_bos} occurred after the "
            "counter-directional structural event."
        )
    
        structural_reasons.append(
            f"The confirming {expected_bos} is fresh "
            f"({confirming_event_age} candle(s) old)."
        )
    
        return {
            "structural_confirmation_status":
                confirmation_status,
    
            "structural_confirmation_quality":
                confirmation_quality,
    
            "structural_confirmation_score":
                confirmation_score,
    
            "structural_reference_level_y":
                reference_level_y,
    
            "structural_reference_level_type":
                reference_level_type,
    
            "structural_current_close_y":
                current_close_y,
    
            "structural_level_reclaimed":
                current_reclaimed,
    
            "structural_confirming_event":
                fresh_confirming_event,
    
            "structural_counter_event":
                counter_event,
    
            "structural_confirmation_reasons":
                structural_reasons,
            
            "structural_latest_event":
                latest_structural_event,
            
            "structural_latest_event_age":
                latest_structural_event_age,
            
            "structural_confirming_event_age":
                confirming_event_age
        }
    
    
    # ========================================================
    # HISTORICAL BOS EXISTS BUT IS TOO OLD
    # ========================================================
    
    if (
        confirming_event is not None
        and
        confirming_event_age is not None
        and
        confirming_event_age > 5
    ):
    
        structural_reasons.append(
            f"{expected_bos} occurred after the "
            "counter-directional structural event, "
            f"but it is {confirming_event_age} candles old."
        )
    
        structural_reasons.append(
            f"A fresh {expected_bos} within the next "
            "5 candles is required for current "
            "structural confirmation."
        )
    
        # Do NOT treat the old BOS as a confirming event.
        confirming_event = None

    # ========================================================
    # 11. CHECK FOR LEVEL RECLAIM
    #
    # This is NOT full structural confirmation.
    #
    # It means price has recovered above/below the level that
    # was previously broken.
    # ========================================================

    if (
        counter_event is not None
        and
        reference_level_y is not None
        and
        current_close_y is not None
    ):

        if setup_direction == "LONG":

            # Smaller Y = higher price.
            #
            # Therefore current close above the broken
            # bearish level means current Y is smaller.

            current_reclaimed = (
                current_close_y
                <
                reference_level_y
            )

        else:

            # SHORT:
            #
            # Current close below the broken bullish level
            # means current Y is larger.

            current_reclaimed = (
                current_close_y
                >
                reference_level_y
            )

    # ========================================================
    # PATCH 27 — STRUCTURAL BREAKOUT CONFIRMATION BRIDGE
    # ========================================================
    #
    # PURPOSE
    # -------
    # A validated structural breakout can provide the fresh
    # directional confirmation required after a counter-directional
    # structural event.
    #
    # This does NOT weaken the structural confirmation engine.
    #
    # It requires ALL of the following:
    #
    #   1. A post-breakout continuation is actually detected.
    #   2. The breakout comes from a STRUCTURAL level.
    #   3. Breakout direction matches the setup direction.
    #   4. Price is still holding beyond the broken level.
    #   5. Breakout is fresh (0–5 candles).
    #
    # When all conditions are satisfied, the breakout is treated as
    # the current confirming structural BOS.
    #
    # This is especially important when the breakout detector has
    # recognised the structural break but the historical BOS event
    # detector has not created a matching BULLISH/BEARISH BOS event.
    # ========================================================
    
    breakout_location = (
        setup_analysis.get(
            "breakout_location",
            {}
        )
        or {}
    )
    
    post_breakout_continuation = bool(
        breakout_location.get(
            "post_breakout_continuation",
            False
        )
    )
    
    breakout_direction = str(
        breakout_location.get(
            "breakout_direction",
            "NONE"
        )
    ).upper().strip()
    
    breakout_source = str(
        breakout_location.get(
            "breakout_source",
            ""
        )
    ).upper().strip()
    
    breakout_status = str(
        breakout_location.get(
            "breakout_status",
            ""
        )
    ).upper().strip()
    
    holding_above_resistance = bool(
        breakout_location.get(
            "holding_above_resistance",
            False
        )
    )
    
    holding_below_support = bool(
        breakout_location.get(
            "holding_below_support",
            False
        )
    )
    
    breakout_level_y = breakout_location.get(
        "breakout_level_y"
    )
    
    breakout_age = breakout_location.get(
        "breakout_age"
    )
    
    try:
    
        breakout_age = (
            int(breakout_age)
            if breakout_age is not None
            else None
        )
    
    except Exception:
    
        breakout_age = None
    
    
    # ========================================================
    # PATCH 28 — BREAKOUT QUALITY INPUT
    # ========================================================
    
    breakout_quality = str(
        breakout_location.get(
            "breakout_quality",
            "INVALID"
        )
    ).upper().strip()
    
    try:
    
        breakout_quality_score = float(
            breakout_location.get(
                "breakout_quality_score",
                0
            ) or 0
        )
    
    except Exception:
    
        breakout_quality_score = 0.0
    
    structural_level_valid = bool(
        breakout_location.get(
            "structural_level_valid",
            False
        )
    )
    # ========================================================
    # VALIDATE STRUCTURAL BREAKOUT
    # ========================================================
    
    structural_breakout_confirmed = False
    
    if (
        post_breakout_continuation
        and
        breakout_source == "STRUCTURAL"
        and
        structural_level_valid
        and
        breakout_quality
        in (
            "STRONG",
            "ACCEPTABLE"
        )
        and
        breakout_quality_score >= 65
        and
        breakout_age is not None
        and
        0 <= breakout_age <= 5
    ):
    
        if (
            setup_direction == "LONG"
            and
            breakout_direction == "BULLISH"
            and
            holding_above_resistance
        ):
    
            structural_breakout_confirmed = True
    
        elif (
            setup_direction == "SHORT"
            and
            breakout_direction == "BEARISH"
            and
            holding_below_support
        ):
    
            structural_breakout_confirmed = True
    
    # ========================================================
    # PATCH 30 — EXPOSE STRUCTURAL BREAKOUT VALIDATION
    # ========================================================
    
    breakout_location["structural_breakout_validated"] = (
        structural_breakout_confirmed
    )
    
    # ========================================================
    # PATCH 33 — BREAKOUT CONFIRMATION AUTHORITY
    # ========================================================
    #
    # A raw breakout and a structural breakout validation are
    # NOT the same thing.
    #
    # RAW BREAKOUT:
    #   Current candle itself newly clears the level.
    #
    # STRUCTURAL VALIDATION:
    #   A previous breakout already occurred and the current
    #   price action is continuing to hold beyond that level.
    #
    # Therefore:
    #
    #   Raw Breakout Confirmed = False
    #   Structural Breakout Validated = True
    #
    # is a valid post-breakout continuation state.
    # ========================================================
    
    if structural_breakout_confirmed:
    
        breakout_location[
            "breakout_confirmation_mode"
        ] = "STRUCTURAL VALIDATION"
    
        breakout_location[
            "breakout_confirmation_explanation"
        ] = (
            "Raw breakout is not required because the "
            "structural breakout was previously established "
            "and the current price is holding beyond the "
            "validated structural level."
        )
    
    elif bool(
        breakout_location.get(
            "breakout_confirmed",
            False
        )
    ):
    
        breakout_location[
            "breakout_confirmation_mode"
        ] = "RAW BREAKOUT"
    
        breakout_location[
            "breakout_confirmation_explanation"
        ] = (
            "The current candle directly established "
            "the breakout beyond the identified level."
        )
    
    else:
    
        breakout_location[
            "breakout_confirmation_mode"
        ] = "NONE"
    
        breakout_location[
            "breakout_confirmation_explanation"
        ] = (
            "Neither a raw breakout nor a validated "
            "structural breakout is currently established."
        )
    # ========================================================
    # CREATE STRUCTURAL CONFIRMATION FROM BREAKOUT
    # ========================================================
    
    if structural_breakout_confirmed:
    
        synthetic_bos_index = -1
    
        if (
            current_candle_index is not None
            and
            breakout_age is not None
        ):
    
            synthetic_bos_index = (
                current_candle_index
                -
                breakout_age
            )
    
        confirming_event = {
    
            "event":
                expected_bos,
    
            "direction":
                expected_direction,
    
            "candle_index":
                synthetic_bos_index,
    
            "level_price":
                breakout_level_y,
    
            "level_type":
                "STRUCTURAL BREAKOUT",
    
            "source":
                "STRUCTURAL_BREAKOUT_VALIDATION",
    
            "synthetic":
                True
        }
    
        confirming_event_age = (
            breakout_age
        )
    
        confirmation_status = (
            f"CONFIRMED {setup_direction}"
        )
    
        confirmation_quality = "STRONG"
    
        confirmation_score = 100
    
        structural_reasons.append(
            f"Fresh structural {expected_bos} "
            "is confirmed by the breakout engine."
        )
    
        structural_reasons.append(
            f"Structural breakout occurred "
            f"{breakout_age} candle(s) ago."
        )
    
        structural_reasons.append(
            "Price is holding beyond the broken "
            "structural level."
        )
    
        structural_reasons.append(
            "The validated structural breakout "
            "provides current directional confirmation."
        )
    
        return {
    
            "structural_confirmation_status":
                confirmation_status,
    
            "structural_confirmation_quality":
                confirmation_quality,
    
            "structural_confirmation_score":
                confirmation_score,
    
            "structural_reference_level_y":
                reference_level_y,
    
            "structural_reference_level_type":
                reference_level_type,
    
            "structural_current_close_y":
                current_close_y,
    
            "structural_level_reclaimed":
                current_reclaimed,
    
            "structural_confirming_event":
                confirming_event,
    
            "structural_confirming_event_age":
                confirming_event_age,
    
            "structural_counter_event":
                counter_event,
    
            "structural_confirmation_reasons":
                structural_reasons,
    
            "structural_latest_event":
                latest_structural_event,
    
            "structural_latest_event_age":
                latest_structural_event_age
        }
    
    # ========================================================
    # PATCH 28 — BREAKOUT QUALITY FAILURE DIAGNOSTICS
    # ========================================================
    
    if (
        post_breakout_continuation
        and
        breakout_source == "STRUCTURAL"
        and
        not structural_breakout_confirmed
    ):
    
        if not structural_level_valid:
    
            structural_reasons.append(
                "STRUCTURAL BREAKOUT REJECTED — "
                "BREAKOUT LEVEL DID NOT PASS QUALITY VALIDATION."
            )
    
        elif breakout_quality_score < 65:
    
            structural_reasons.append(
                "STRUCTURAL BREAKOUT REJECTED — "
                f"BREAKOUT QUALITY TOO LOW "
                f"({breakout_quality_score:.0f}/100)."
            )
    
        else:
    
            structural_reasons.append(
                "STRUCTURAL BREAKOUT WAS NOT ELIGIBLE "
                "FOR SYNTHETIC BOS CONFIRMATION."
            )
    # ========================================================
    # PATCH 34 — TRUE STRUCTURAL CONTINUATION CONFIRMATION
    # ========================================================
    #
    # A continuation setup must NOT require another fresh BOS.
    # If the current structural bias, current structure and the
    # latest structural event all agree, the existing structure
    # is already directional evidence.
    #
    # Requirements:
    #   1. Structural bias agrees with setup direction.
    #   2. Latest structural event agrees with setup direction.
    #   3. Latest event is reasonably recent (<= 12 candles).
    #   4. No newer counter-directional event exists.
    #   5. Current structure supports the same direction.
    #
    # A continuation confirmation is NOT the same as a fresh BOS.
    # It authorizes the continuation path only.
    # ========================================================

    current_structure = str(
        sequence.get(
            "swing_current_structure",
            sequence.get(
                "current_structure",
                sequence.get(
                    "structural_sequence",
                    "UNKNOWN"
                )
            )
        )
    ).upper().strip()

    bias_aligned = (
        (setup_direction == "LONG" and structural_bias == "BULLISH")
        or
        (setup_direction == "SHORT" and structural_bias == "BEARISH")
    )

    latest_event_aligned = False
    latest_event_age_for_continuation = None

    if latest_structural_event is not None:
        latest_event_name = str(
            latest_structural_event.get(
                "event",
                ""
            )
        ).upper().strip()

        latest_event_aligned = (
            (setup_direction == "LONG" and latest_event_name.startswith("BULLISH"))
            or
            (setup_direction == "SHORT" and latest_event_name.startswith("BEARISH"))
        )

        latest_event_age_for_continuation = (
            latest_structural_event_age
        )

    structure_aligned = (
        (
            setup_direction == "LONG"
            and
            (
                "BULLISH" in current_structure
                or "HIGHER HIGH" in current_structure
                or "HIGHER LOW" in current_structure
                or "HH" in current_structure
                or "HL" in current_structure
            )
        )
        or
        (
            setup_direction == "SHORT"
            and
            (
                "BEARISH" in current_structure
                or "LOWER HIGH" in current_structure
                or "LOWER LOW" in current_structure
                or "LH" in current_structure
                or "LL" in current_structure
            )
        )
    )

    # ========================================================
    # PATCH 35 — CURRENT REGIME OVERRIDES STALE EVENT HISTORY
    # ========================================================
    #
    # A CHOCH/BOS is an event in history. It is NOT the market
    # regime forever.
    #
    # If the latest event is very old but a NEW completed
    # HH->HL / LL->LH sequence has formed after that event, the
    # newer swing sequence is the authoritative current regime.
    #
    # Example:
    #     BULLISH CHOCH — 61 candles ago
    #     newer LL -> LH sequence
    #     current bias = BEARISH
    #
    # The 61-candle-old CHOCH must remain visible in the audit,
    # but it must not veto a valid current bearish continuation.
    # ========================================================

    try:
        current_sequence_index = int(
            sequence.get(
                "structural_sequence_index",
                -1
            )
        )
    except Exception:
        current_sequence_index = -1

    current_sequence_age = None

    if (
        current_candle_index is not None
        and
        current_sequence_index >= 0
    ):
        current_sequence_age = (
            current_candle_index
            -
            current_sequence_index
        )

    stale_event_superseded = False

    if (
        latest_structural_event is not None
        and
        latest_structural_event_age is not None
        and
        latest_structural_event_age > 12
        and
        current_sequence_index >= 0
        and
        current_sequence_age is not None
        and
        current_sequence_age <= 12
        and
        current_sequence_index
        >
        latest_structural_event.get(
            "candle_index",
            -1
        )
        and
        bias_aligned
        and
        structure_aligned
    ):
        stale_event_superseded = True

        structural_reasons.append(
            "LATEST STRUCTURAL EVENT IS STALE AND HAS BEEN "
            "SUPERSEDED BY A NEWER COMPLETED SWING SEQUENCE."
        )

        structural_reasons.append(
            f"CURRENT STRUCTURAL SEQUENCE AGE: "
            f"{current_sequence_age} CANDLES."
        )

        structural_reasons.append(
            "CURRENT STRUCTURAL REGIME IS AUTHORITATIVE "
            "OVER THE STALE EVENT."
        )

    newer_counter_event = False

    if latest_structural_event is not None:
        latest_index = latest_structural_event.get(
            "candle_index",
            -1
        )

        for event in normalised_events:
            event_name = str(
                event.get(
                    "event",
                    ""
                )
            ).upper().strip()

            if (
                event.get("candle_index", -1) > latest_index
                and
                (
                    (setup_direction == "LONG" and event_name.startswith("BEARISH"))
                    or
                    (setup_direction == "SHORT" and event_name.startswith("BULLISH"))
                )
            ):
                newer_counter_event = True
                break

    continuation_authorized_by_regime = (
        bias_aligned
        and
        structure_aligned
        and
        (
            (
                latest_event_aligned
                and
                latest_event_age_for_continuation is not None
                and
                0 <= latest_event_age_for_continuation <= 12
            )
            or
            stale_event_superseded
        )
        and
        not newer_counter_event
    )

    if continuation_authorized_by_regime:

        confirmation_status = (
            f"CONFIRMED {setup_direction}"
        )

        confirmation_quality = "CONTINUATION"

        confirmation_score = 85

        confirming_event = None

        if stale_event_superseded:
            confirming_event_age = (
                current_sequence_age
            )
        else:
            confirming_event_age = (
                latest_event_age_for_continuation
            )

        structural_reasons.append(
            "CURRENT STRUCTURAL BIAS AGREES WITH SETUP DIRECTION."
        )

        if latest_event_aligned:
            structural_reasons.append(
                "LATEST STRUCTURAL EVENT AGREES WITH SETUP DIRECTION."
            )
            structural_reasons.append(
                f"LATEST STRUCTURAL EVENT AGE: "
                f"{latest_event_age_for_continuation} CANDLES."
            )
        else:
            structural_reasons.append(
                "LATEST STRUCTURAL EVENT IS HISTORICAL; "
                "CURRENT REGIME HAS SUPERSEDED IT."
            )

        structural_reasons.append(
            "CURRENT STRUCTURE SUPPORTS THE SAME DIRECTION."
        )

        structural_reasons.append(
            "CURRENT COMPLETED SWING SEQUENCE SUPPORTS "
            "THE CURRENT STRUCTURAL BIAS."
        )

        structural_reasons.append(
            "NO NEWER COUNTER-DIRECTIONAL STRUCTURAL EVENT "
            "OVERRIDES THE CURRENT REGIME."
        )

        structural_reasons.append(
            "STRUCTURAL CONTINUATION CONFIRMED WITHOUT "
            "REQUIRING A NEW BOS."
        )

        return {
            "structural_confirmation_status": confirmation_status,
            "structural_confirmation_quality": confirmation_quality,
            "structural_confirmation_score": confirmation_score,
            "structural_reference_level_y": reference_level_y,
            "structural_reference_level_type": reference_level_type,
            "structural_current_close_y": current_close_y,
            "structural_level_reclaimed": current_reclaimed,
            "structural_confirming_event": confirming_event,
            "structural_confirming_event_age": confirming_event_age,
            "structural_counter_event": counter_event,
            "structural_confirmation_reasons": structural_reasons,
            "structural_latest_event": latest_structural_event,
            "structural_latest_event_age": latest_structural_event_age,
            "structural_current_sequence_index": current_sequence_index,
            "structural_current_sequence_age": current_sequence_age,
            "structural_latest_event_superseded": stale_event_superseded
        }

    # ========================================================
    # 12. RECLAIMED BUT NOT YET CONFIRMED
    # ========================================================

    if current_reclaimed:

        confirmation_status = (
            f"DEVELOPING {setup_direction} "
            "— LEVEL RECLAIMED"
        )

        confirmation_quality = "MODERATE"

        confirmation_score = 70

        structural_reasons.append(
            "Price has reclaimed the structural level "
            "broken by the counter-directional event."
        )

        structural_reasons.append(
            f"A new {expected_bos} is still required "
            "for full structural confirmation."
        )

        return {
            "structural_confirmation_status":
                confirmation_status,

            "structural_confirmation_quality":
                confirmation_quality,

            "structural_confirmation_score":
                confirmation_score,

            "structural_reference_level_y":
                reference_level_y,

            "structural_reference_level_type":
                reference_level_type,

            "structural_current_close_y":
                current_close_y,

            "structural_level_reclaimed":
                current_reclaimed,

            "structural_confirming_event":
                confirming_event,

            "structural_confirming_event_age":
                None,
            
            "structural_counter_event":
                counter_event,

            "structural_confirmation_reasons":
                structural_reasons,

            "structural_latest_event":
                latest_structural_event,
    
            "structural_latest_event_age":
                latest_structural_event_age
        }

    # ========================================================
    # 13. COUNTER EVENT STILL ACTIVE
    # ========================================================

    if counter_event is not None:

        confirmation_status = (
            "WAIT — STRUCTURAL BOS REQUIRED"
        )

        confirmation_quality = "LOW"

        confirmation_score = 40

        structural_reasons.append(
            "A counter-directional structural event "
            "is still the latest relevant event."
        )

        structural_reasons.append(
            f"Price has not reclaimed the broken "
            f"{reference_level_type.lower()}."
        )

        structural_reasons.append(
            f"A new {expected_bos} is required before "
            "the setup can be structurally confirmed."
        )

    # ========================================================
    # 14. NO COUNTER EVENT
    # ========================================================
    
    else:
    
        latest_event = (
            normalised_events[-1]
            if normalised_events
            else None
        )
    
        latest_event_age = None
    
        # ----------------------------------------------------
        # Determine the age of the latest structural event.
        # ----------------------------------------------------
    
        if latest_event is not None:
    
            try:
    
                latest_event_age = (
                    current_candle_index
                    -
                    latest_event[
                        "candle_index"
                    ]
                )
    
            except Exception:
    
                latest_event_age = None
    
        # ----------------------------------------------------
        # A BOS without a counter-event must still be fresh.
        # ----------------------------------------------------
    
        if (
            latest_event is not None
            and
            latest_event["event"]
            ==
            expected_bos
            and
            latest_event_age is not None
            and
            0 <= latest_event_age <= 5
        ):
    
            confirmation_status = (
                f"CONFIRMED {setup_direction}"
            )
    
            confirmation_quality = "STRONG"
    
            confirmation_score = 100
    
            confirming_event = (
                latest_event
            )
    
            confirming_event_age = (
                latest_event_age
            )
    
            structural_reasons.append(
                f"Latest structural event is a "
                f"fresh {expected_bos}."
            )
    
            structural_reasons.append(
                f"The confirming {expected_bos} is "
                f"{latest_event_age} candle(s) old."
            )
    
        elif (
            latest_event is not None
            and
            latest_event["event"]
            ==
            expected_bos
        ):
    
            confirmation_status = (
                "WAIT — FRESH STRUCTURAL BOS REQUIRED"
            )
    
            confirmation_quality = "LOW"
    
            confirmation_score = 40
    
            confirming_event = None
    
            confirming_event_age = (
                latest_event_age
            )
    
            structural_reasons.append(
                f"The latest {expected_bos} is "
                f"{latest_event_age} candle(s) old."
            )
    
            structural_reasons.append(
                f"A fresh {expected_bos} within "
                "the last 5 candles is required "
                "for next-candle confirmation."
            )
    
        else:
    
            confirmation_status = (
                "WAIT — STRUCTURAL BOS REQUIRED"
            )
    
            confirmation_quality = "LOW"
    
            confirmation_score = 40
    
            confirming_event = None
    
            confirming_event_age = None
    
            structural_reasons.append(
                f"No confirmed {expected_bos} is "
                "available for the current setup."
            )
    # ========================================================
    # 15. RETURN
    # ========================================================

    return {
        "structural_confirmation_status":
            confirmation_status,

        "structural_confirmation_quality":
            confirmation_quality,

        "structural_confirmation_score":
            confirmation_score,

        "structural_reference_level_y":
            reference_level_y,

        "structural_reference_level_type":
            reference_level_type,

        "structural_current_close_y":
            current_close_y,

        "structural_level_reclaimed":
            current_reclaimed,

        "structural_confirming_event":
            confirming_event,

        "structural_confirming_event_age":
            confirming_event_age,
        
        "structural_counter_event":
            counter_event,

        "structural_confirmation_reasons":
            structural_reasons,

        "structural_latest_event":
            latest_structural_event,

        "structural_latest_event_age":
            latest_structural_event_age
    }

# ============================================================
# STABILIZATION BASELINE
# ============================================================
# Existing trading logic is frozen in this baseline.
# Stabilization changes only: authoritative confirmation
# scoring, authoritative latest-event alignment, and
# duplicate audit-message suppression.
# ============================================================

# ============================================================
# STEP 14 — REFINED BUY / SELL SIGNAL ENGINE
# ============================================================

def generate_signal(sequence, setup_analysis):
    """
    STEP 14 — REFINED BUY / SELL SIGNAL ENGINE

    PURPOSE
    -------
    Convert the validated structural state and current candle
    information into an actionable BUY / SELL decision.

    IMPORTANT DESIGN CHANGE
    -----------------------
    A BOS is NOT required to be recent in order for a signal
    to exist.

    The engine now recognises two valid pathways:

    PATH A — FRESH BOS
        Current structural bias
        +
        recent directional BOS
        +
        no later opposite BOS
        +
        acceptable candle
        =
        BUY / SELL

    PATH B — STRUCTURAL CONTINUATION
        Current structural bias
        +
        historical directional BOS
        +
        no later opposite BOS
        +
        current structure remains intact
        +
        current candle / confluence supports continuation
        =
        BUY / SELL

    This prevents a perfectly valid trend continuation from being
    rejected simply because the original BOS happened many candles
    ago.

    HARD BLOCKERS
    -------------
        1. No structural direction
        2. Later opposite BOS
        3. Extremely poor detection confidence
        4. Extremely poor sequence integrity

    NOT HARD BLOCKERS
    -----------------
        - Counter-directional candle
        - Wick rejection
        - Old BOS
        - Weak current candle
        - Moderate confluence

    SCORE
    -----
        Structure / Current Bias       30
        Current Candle                 20
        Structural Confirmation        15
        Freshness / Recency             10
        Detection Confidence            10
        Sequence Integrity              10
        Confluence                       5
        -----------------------------------
        TOTAL                          100

    DECISION
    --------
        72+       BUY / SELL
        65–71     WATCH
        <65       NO SIGNAL

    NOTE
    ----
    The score is a setup-quality score.
    It is NOT a probability of winning.
    """

    # ========================================================
    # 1. SAFE INPUTS
    # ========================================================

    sequence = sequence or {}
    setup_analysis = setup_analysis or {}

    # ========================================================
    # PATCH 29 — ENTRY TIMING INPUT
    # ========================================================
    
    breakout_location = (
        setup_analysis.get(
            "breakout_location",
            {}
        )
        or {}
    )
    
    entry_timing = str(
        breakout_location.get(
            "entry_timing",
            "UNKNOWN"
        )
    ).upper().strip()
    
    try:
    
        entry_extension_multiple = float(
            breakout_location.get(
                "entry_extension_multiple",
                0
            ) or 0
        )
    
    except Exception:
    
        entry_extension_multiple = 0.0
    
    try:
    
        entry_timing_score = float(
            breakout_location.get(
                "entry_timing_score",
                0
            ) or 0
        )
    
    except Exception:
    
        entry_timing_score = 0.0
    
    reasons = []
    warnings = []
    blockers = []

    # ========================================================
    # 2. CURRENT STRUCTURAL BIAS
    #
    # THIS IS NOW THE PRIMARY DIRECTIONAL AUTHORITY.
    # ========================================================

    structural_bias = str(
        sequence.get(
            "structural_bias",
            sequence.get(
                "bos_choch_bias",
                "UNKNOWN"
            )
        )
    ).upper().strip()

    current_structure = str(
        sequence.get(
            "swing_current_structure",
            sequence.get(
                "current_structure",
                sequence.get(
                    "structural_sequence",
                    "UNKNOWN"
                )
            )
        )
    ).upper().strip()

    current_direction = str(
        sequence.get(
            "current_direction",
            ""
        )
    ).upper().strip()

    # ========================================================
    # 3. SETUP DIRECTION
    # ========================================================

    setup_direction = str(
        setup_analysis.get(
            "setup_direction",
            ""
        )
    ).upper().strip()

    # --------------------------------------------------------
    # CURRENT STRUCTURAL BIAS HAS PRIORITY.
    #
    # We do NOT allow an old BOS to force the direction if the
    # current structural engine says otherwise.
    # --------------------------------------------------------

    if structural_bias == "BULLISH":

        direction = "LONG"

    elif structural_bias == "BEARISH":

        direction = "SHORT"

    elif setup_direction in (
        "LONG",
        "BUY"
    ):

        direction = "LONG"

    elif setup_direction in (
        "SHORT",
        "SELL"
    ):

        direction = "SHORT"

    else:

        direction = ""

    # ========================================================
    # 4. NO CURRENT STRUCTURAL DIRECTION
    # ========================================================

    if direction not in (
        "LONG",
        "SHORT"
    ):

        return {
            "signal": "NO SIGNAL",
            "trigger": "NO CURRENT STRUCTURAL DIRECTION",
            "event": "NONE",
            "event_age": None,
            "score": 0,
            "decision": "NO SIGNAL",
            "reasons": [
                "CURRENT STRUCTURAL BIAS IS NOT CONFIRMED"
            ],
            "components": {}
        }

    # ========================================================
    # 5. CURRENT CANDLE INFORMATION
    # ========================================================

    candle_alignment = str(
        setup_analysis.get(
            "candle_alignment",
            "UNKNOWN"
        )
    ).upper().strip()

    candle_strength = str(
        setup_analysis.get(
            "candle_strength",
            "UNKNOWN"
        )
    ).upper().strip()

    rejection_status = str(
        setup_analysis.get(
            "rejection_status",
            ""
        )
    ).upper().strip()

    event_alignment = str(
        setup_analysis.get(
            "event_alignment",
            "NEUTRAL"
        )
    ).upper().strip()

    # ========================================================
    # 6. DATA QUALITY
    # ========================================================

    try:

        detection_confidence = float(
            sequence.get(
                "current_confidence",
                0
            ) or 0
        )

    except Exception:

        detection_confidence = 0.0

    try:

        sequence_integrity = float(
            sequence.get(
                "sequence_integrity",
                0
            ) or 0
        )

    except Exception:

        sequence_integrity = 0.0

    try:

        confluence = float(
            setup_analysis.get(
                "confluence_score",
                0
            ) or 0
        )

    except Exception:

        confluence = 0.0

    detection_confidence = max(
        0.0,
        min(100.0, detection_confidence)
    )

    sequence_integrity = max(
        0.0,
        min(100.0, sequence_integrity)
    )

    confluence = max(
        0.0,
        min(100.0, confluence)
    )

    # ========================================================
    # 7. CANDLE CLASSIFICATION
    # ========================================================

    aligned = (
        candle_alignment == "ALIGNED"
        or
        candle_alignment.startswith("ALIGNED")
    )

    counter_directional = (
        "COUNTER" in candle_alignment
        or
        "OPPOSITE" in candle_alignment
    )

    if aligned:

        reasons.append(
            "CURRENT CANDLE AGREES WITH STRUCTURAL BIAS"
        )

    elif counter_directional:

        warnings.append(
            "CURRENT CANDLE IS COUNTER-DIRECTIONAL "
            "— TREATED AS PULLBACK / RETRACEMENT"
        )

    else:

        warnings.append(
            "CURRENT CANDLE ALIGNMENT IS UNCERTAIN"
        )

    # ========================================================
    # 8. REJECTION
    # ========================================================

    major_rejection = (
        rejection_status.startswith(
            "MAJOR "
        )
    )
    
    moderate_rejection = (
        "MODERATE "
        in
        rejection_status
    )

    if major_rejection:

        warnings.append(
            "STRONG WICK REJECTION "
            "— QUALITY REDUCED"
        )

    elif moderate_rejection:

        warnings.append(
            "WICK REJECTION DETECTED "
            "— SMALL QUALITY PENALTY"
        )

    # STABILIZATION — keep audit order while suppressing exact
    # duplicate messages emitted by multiple decision layers.
    def unique_messages(items):
        seen = set()
        output = []
        for item in items:
            if item not in seen:
                seen.add(item)
                output.append(item)
        return output

    # ========================================================
    # PATCH 20 — AUTHORITATIVE STRUCTURAL EVENT
    # ========================================================
    #
    # Structural Confirmation is the authority on the latest
    # structural event used by the final decision engine.
    #
    # Step 14 may still use historical BOS information for
    # continuation scoring, but it must not override the
    # authoritative latest-event state.
    # ========================================================

    authoritative_latest_event = (
        setup_analysis.get(
            "structural_latest_event"
        )
    )

    authoritative_latest_event_age = (
        setup_analysis.get(
            "structural_latest_event_age"
        )
    )

    authoritative_event_name = "NONE"

    if isinstance(
        authoritative_latest_event,
        dict
    ):

        authoritative_event_name = str(
            authoritative_latest_event.get(
                "event",
                "NONE"
            )
        ).upper().strip()

    try:

        if (
            authoritative_latest_event_age
            is not None
        ):

            authoritative_latest_event_age = int(
                authoritative_latest_event_age
            )

    except Exception:

        authoritative_latest_event_age = None

    # ========================================================
    # PATCH 32 — AUTHORITATIVE STRUCTURAL FRESHNESS INPUT
    # ========================================================
    #
    # The Structural Confirmation Engine is the authority on
    # the BOS that actually confirms the current setup.
    #
    # Step 14 may still contain an older historical BOS.
    # That historical BOS remains useful for continuation
    # context, but it must NOT override a newer confirming BOS.
    # ========================================================
    
    structural_confirming_event = (
        setup_analysis.get(
            "structural_confirming_event"
        )
    )
    
    structural_confirming_event_age = (
        setup_analysis.get(
            "structural_confirming_event_age"
        )
    )
    
    confirming_event_name = ""
    
    if isinstance(
        structural_confirming_event,
        dict
    ):
    
        confirming_event_name = str(
            structural_confirming_event.get(
                "event",
                ""
            )
        ).upper().strip()
    
    try:
    
        if (
            structural_confirming_event_age
            is not None
        ):
    
            structural_confirming_event_age = int(
                structural_confirming_event_age
            )
    
    except Exception:
    
        structural_confirming_event_age = None
    
    if authoritative_event_name != "NONE":

        reasons.append(
            "AUTHORITATIVE STRUCTURAL EVENT: "
            f"{authoritative_event_name}"
        )

        if (
            authoritative_latest_event_age
            is not None
        ):

            reasons.append(
                "AUTHORITATIVE STRUCTURAL EVENT AGE: "
                f"{authoritative_latest_event_age} CANDLES"
            )

    else:

        warnings.append(
            "AUTHORITATIVE STRUCTURAL EVENT "
            "IS UNAVAILABLE"
        )

    # STABILIZATION — the final gate uses the same authoritative
    # structural event that the Structural Confirmation engine uses.
    authoritative_event_alignment = "NEUTRAL"

    if authoritative_event_name != "NONE":

        if (
            direction == "LONG"
            and
            authoritative_event_name.startswith("BULLISH")
        ) or (
            direction == "SHORT"
            and
            authoritative_event_name.startswith("BEARISH")
        ):

            authoritative_event_alignment = "ALIGNED"

        else:

            authoritative_event_alignment = "COUNTER-DIRECTIONAL"

    # ========================================================
    # 9. STRUCTURAL EVENTS
    # ========================================================

    events = sequence.get(
        "bos_choch_events",
        []
    )

    if not isinstance(events, list):

        events = []

    normalised_events = []

    for event in events:

        if not isinstance(event, dict):

            continue

        event_name = str(
            event.get(
                "event",
                ""
            )
        ).upper().strip()

        event_direction = str(
            event.get(
                "direction",
                ""
            )
        ).upper().strip()

        try:

            candle_index = int(
                event.get(
                    "candle_index",
                    -1
                )
            )

        except Exception:

            candle_index = -1

        normalised_events.append(
            {
                "event":
                    event_name,

                "direction":
                    event_direction,

                "candle_index":
                    candle_index,

                "raw":
                    event
            }
        )

    # ========================================================
    # 10. EXPECTED / OPPOSITE BOS
    # ========================================================

    if direction == "LONG":

        expected_bos = "BULLISH BOS"
        expected_direction = "BULLISH"
        opposite_bos = "BEARISH BOS"
        opposite_direction = "BEARISH"

    else:

        expected_bos = "BEARISH BOS"
        expected_direction = "BEARISH"
        opposite_bos = "BULLISH BOS"
        opposite_direction = "BULLISH"

    # ========================================================
    # 11. FIND DIRECTIONAL BOS
    # ========================================================

    matching_bos = [
        event
        for event in normalised_events
        if event["event"] == expected_bos
    ]

    matching_bos.sort(
        key=lambda event:
        event["candle_index"]
    )

    # ========================================================
    # 12. CURRENT CANDLE INDEX
    # ========================================================

    try:

        candle_count = int(
            sequence.get(
                "count",
                0
            ) or 0
        )

    except Exception:

        candle_count = 0

    if candle_count > 0:

        latest_candle_index = (
            candle_count - 1
        )

    elif matching_bos:

        latest_candle_index = (
            matching_bos[-1]["candle_index"]
        )

        warnings.append(
            "CANDLE COUNT UNAVAILABLE"
        )

    else:

        latest_candle_index = 0

        warnings.append(
            "CANDLE INDEX UNAVAILABLE"
        )

    # ========================================================
    # 13. SELECT MOST RECENT DIRECTIONAL BOS
    #
    # IMPORTANT:
    #
    # We no longer reject the setup simply because this event
    # is old.
    # ========================================================

    anchor_event = None

    if matching_bos:

        anchor_event = matching_bos[-1]

    # ========================================================
    # 14. BOS AGE
    # ========================================================

    if anchor_event is not None:

        event_age = (
            latest_candle_index
            -
            anchor_event["candle_index"]
        )

        event_age = max(
            0,
            event_age
        )

    else:

        event_age = None

    # ========================================================
    # 15. CHECK FOR LATER OPPOSITE BOS
    #
    # THIS REMAINS A HARD STRUCTURAL INVALIDATION.
    # ========================================================

    later_opposite_bos = False

    if anchor_event is not None:

        for event in normalised_events:

            if (
                event["event"] == opposite_bos
                and
                event["candle_index"]
                >
                anchor_event["candle_index"]
            ):

                later_opposite_bos = True

                break

    # --------------------------------------------------------
    # PATCH 20 — AUTHORITATIVE LATEST EVENT CHECK
    # --------------------------------------------------------
    #
    # Structural Confirmation now supplies the authoritative
    # latest structural event.
    #
    # This prevents Step 14 from silently selecting a different
    # "latest event" than the structural confirmation engine.
    # --------------------------------------------------------

    if (
        authoritative_event_name
        ==
        opposite_bos
    ):

        later_opposite_bos = True

        reasons.append(
            "AUTHORITATIVE LATEST EVENT CONFLICTS "
            "WITH CURRENT STRUCTURAL BIAS"
        )

    # ========================================================
    # 16. DETERMINE SIGNAL PATH
    # ========================================================

    if anchor_event is None:

        signal_path = "STRUCTURAL_CONTINUATION"

        warnings.append(
            "NO DIRECTIONAL BOS AVAILABLE — "
            "USING CURRENT STRUCTURAL BIAS"
        )

    elif event_age is not None and event_age <= 5:

        signal_path = "FRESH_BOS"

        reasons.append(
            f"FRESH {expected_bos} CONFIRMATION"
        )

    else:

        signal_path = "STRUCTURAL_CONTINUATION"

        reasons.append(
            f"HISTORICAL {expected_bos} SUPPORTS "
            "CURRENT STRUCTURAL BIAS"
        )

    # ========================================================
    # 17. CURRENT STRUCTURE QUALITY
    #
    # This is what allows a 67-candle-old BOS to remain useful.
    # ========================================================

    structure_score = 0

    if direction == "LONG":

        if (
            "BULLISH" in current_structure
            or
            "HIGHER HIGH" in current_structure
            or
            "HIGHER LOW" in current_structure
            or
            "HH" in current_structure
            or
            "HL" in current_structure
        ):

            structure_score = 30

            reasons.append(
                "CURRENT STRUCTURE SUPPORTS BULLISH BIAS"
            )

        else:

            structure_score = 23

            warnings.append(
                "BULLISH BIAS EXISTS BUT CURRENT "
                "STRUCTURE DESCRIPTION IS LIMITED"
            )

    else:

        if (
            "BEARISH" in current_structure
            or
            "LOWER HIGH" in current_structure
            or
            "LOWER LOW" in current_structure
            or
            "LH" in current_structure
            or
            "LL" in current_structure
        ):

            structure_score = 30

            reasons.append(
                "CURRENT STRUCTURE SUPPORTS BEARISH BIAS"
            )

        else:

            structure_score = 23

            warnings.append(
                "BEARISH BIAS EXISTS BUT CURRENT "
                "STRUCTURE DESCRIPTION IS LIMITED"
            )

    # ========================================================
    # 18. CURRENT CANDLE SCORE
    #
    # 20 POINTS
    #
    # Alignment helps.
    # Counter-directional candle does NOT kill the setup.
    # ========================================================

    if aligned:

        if candle_strength == "STRONG":

            candle_score = 20

        elif candle_strength == "MODERATE":

            candle_score = 18

        elif candle_strength == "WEAK":

            candle_score = 15

        else:

            candle_score = 12

    elif counter_directional:

        if candle_strength == "STRONG":

            candle_score = 11

        elif candle_strength == "MODERATE":

            candle_score = 13

        elif candle_strength == "WEAK":

            candle_score = 12

        else:

            candle_score = 10

    else:

        candle_score = 10

    # --------------------------------------------------------
    # Rejection penalty
    # --------------------------------------------------------

    if major_rejection:

        candle_score -= 7

    elif moderate_rejection:

        candle_score -= 3

    candle_score = max(
        0,
        min(20, candle_score)
    )

    # ========================================================
    # 19. STRUCTURAL CONFIRMATION SCORE
    #
    # 15 POINTS
    #
    # Fresh BOS gets full value.
    # Old BOS still provides historical confirmation.
    #
    # If there is no BOS at all, current structure can still
    # provide partial continuation confirmation.
    # ========================================================

    authoritative_confirming_bos = (
        confirming_event_name == expected_bos
        and
        structural_confirming_event_age is not None
        and
        0 <= structural_confirming_event_age <= 5
    )

    if authoritative_confirming_bos:

        structural_confirmation_score = 15

    elif signal_path == "FRESH_BOS":

        structural_confirmation_score = 15

    elif signal_path == "STRUCTURAL_CONTINUATION":

        if (
            anchor_event is not None
            and
            event_alignment == "ALIGNED"
        ):

            structural_confirmation_score = 12

        elif anchor_event is not None:

            structural_confirmation_score = 10

        else:

            structural_confirmation_score = 8

    else:

        structural_confirmation_score = 5

    # ========================================================
    # PATCH 32 — AUTHORITATIVE FRESHNESS SCORE
    # ========================================================
    #
    # Freshness hierarchy:
    #
    # 1. Fresh Structural Confirmation BOS
    #    -> PRIMARY
    #
    # 2. Historical directional BOS
    #    -> FALLBACK
    #
    # This prevents an old historical BOS from penalising a
    # setup that has just received a fresh structural BOS
    # confirmation.
    #
    # IMPORTANT:
    # Freshness remains a QUALITY FACTOR.
    # It does NOT independently authorize a signal.
    # ========================================================
    
    if (
        confirming_event_name
        == expected_bos
        and
        structural_confirming_event_age
        is not None
    ):
    
        freshness_reference_age = (
            structural_confirming_event_age
        )
    
        freshness_reference = (
            "STRUCTURAL CONFIRMING BOS"
        )
    
    else:
    
        freshness_reference_age = event_age
    
        freshness_reference = (
            "HISTORICAL DIRECTIONAL BOS"
        )
    
    
    if freshness_reference_age is None:
    
        freshness_score = 4
    
    elif freshness_reference_age <= 2:
    
        freshness_score = 10
    
    elif freshness_reference_age <= 4:
    
        freshness_score = 9
    
    elif freshness_reference_age <= 6:
    
        freshness_score = 8
    
    elif freshness_reference_age <= 8:
    
        freshness_score = 7
    
    elif freshness_reference_age <= 15:
    
        freshness_score = 5
    
    elif freshness_reference_age <= 30:
    
        freshness_score = 3
    
    elif freshness_reference_age <= 60:
    
        freshness_score = 2
    
    else:
    
        freshness_score = 1
    
    
    if (
        freshness_reference_age is not None
        and
        freshness_reference_age > 8
    ):
    
        warnings.append(
            f"{freshness_reference} IS HISTORICAL "
            f"({freshness_reference_age} CANDLES OLD)"
        )

    # ========================================================
    # 21. DETECTION CONFIDENCE
    # ========================================================

    if detection_confidence >= 90:

        confidence_score = 10

    elif detection_confidence >= 85:

        confidence_score = 9

    elif detection_confidence >= 80:

        confidence_score = 8

    elif detection_confidence >= 75:

        confidence_score = 7

    elif detection_confidence >= 70:

        confidence_score = 6

    elif detection_confidence >= 60:

        confidence_score = 5

    elif detection_confidence >= 50:

        confidence_score = 3

    elif detection_confidence >= 40:

        confidence_score = 2

    else:

        confidence_score = 0

    if detection_confidence < 40:

        blockers.append(
            "DETECTION CONFIDENCE TOO LOW "
            f"({detection_confidence:.1f}%)"
        )

    elif detection_confidence < 55:

        warnings.append(
            "DETECTION CONFIDENCE IS LOW "
            f"({detection_confidence:.1f}%)"
        )

    # ========================================================
    # 22. SEQUENCE INTEGRITY
    # ========================================================

    if sequence_integrity >= 95:

        integrity_score = 10

    elif sequence_integrity >= 90:

        integrity_score = 9

    elif sequence_integrity >= 85:

        integrity_score = 8

    elif sequence_integrity >= 80:

        integrity_score = 7

    elif sequence_integrity >= 75:

        integrity_score = 6

    elif sequence_integrity >= 65:

        integrity_score = 5

    elif sequence_integrity >= 55:

        integrity_score = 3

    elif sequence_integrity >= 45:

        integrity_score = 2

    else:

        integrity_score = 0

    if sequence_integrity < 40:

        blockers.append(
            "SEQUENCE INTEGRITY TOO LOW "
            f"({sequence_integrity:.1f}%)"
        )

    elif sequence_integrity < 55:

        warnings.append(
            "SEQUENCE INTEGRITY IS LOW "
            f"({sequence_integrity:.1f}%)"
        )

    # ========================================================
    # 23. CONFLUENCE
    #
    # Only 5 points here because Step 13 is diagnostic and
    # should not overpower structural information.
    # ========================================================

    if confluence >= 85:

        confluence_score = 5

    elif confluence >= 75:

        confluence_score = 5

    elif confluence >= 65:

        confluence_score = 4

    elif confluence >= 55:

        confluence_score = 3

    elif confluence >= 45:

        confluence_score = 2

    elif confluence >= 35:

        confluence_score = 1

    else:

        confluence_score = 0

    # ========================================================
    # 24. TOTAL SCORE
    # ========================================================

    total_score = (
        structure_score
        +
        candle_score
        +
        structural_confirmation_score
        +
        freshness_score
        +
        confidence_score
        +
        integrity_score
        +
        confluence_score
    )

    total_score = max(
        0,
        min(
            100,
            int(
                round(
                    total_score
                )
            )
        )
    )

    # ========================================================
    # 25. SIGNAL PATH DIAGNOSTICS
    # ========================================================

    reasons.append(
        f"SIGNAL PATH: {signal_path}"
    )

    reasons.append(
        f"CURRENT STRUCTURE: {current_structure}"
    )

    reasons.append(
        f"CURRENT STRUCTURAL BIAS: "
        f"{structural_bias}"
    )

    reasons.append(
        f"CURRENT CANDLE: "
        f"{current_direction}"
    )

    reasons.append(
        f"CANDLE: "
        f"{candle_alignment} / "
        f"{candle_strength}"
    )

    if anchor_event is not None:

        reasons.append(
            f"LATEST DIRECTIONAL BOS: "
            f"{expected_bos}"
        )
    
        reasons.append(
            f"BOS AGE: "
            f"{event_age} CANDLES"
        )
    
    else:
    
        reasons.append(
            "NO HISTORICAL DIRECTIONAL BOS FOUND"
        )
    
    
    if (
        confirming_event_name
        == expected_bos
        and
        structural_confirming_event_age
        is not None
    ):
    
        reasons.append(
            "AUTHORITATIVE CONFIRMING BOS: "
            f"{confirming_event_name}"
        )
    
        reasons.append(
            "AUTHORITATIVE CONFIRMING BOS AGE: "
            f"{structural_confirming_event_age} CANDLES"
        )
    
        reasons.append(
            "FRESHNESS BASIS: "
            "STRUCTURAL CONFIRMING BOS"
        )
    
    else:
    
        reasons.append(
            "FRESHNESS BASIS: "
            "HISTORICAL DIRECTIONAL BOS"
        )

    reasons.append(
        f"DETECTION CONFIDENCE: "
        f"{detection_confidence:.1f}%"
    )

    reasons.append(
        f"SEQUENCE INTEGRITY: "
        f"{sequence_integrity:.1f}%"
    )

    reasons.append(
        f"CONFLUENCE: "
        f"{confluence:.1f}"
    )

    reasons.append(
        "ENTRY TIMING: "
        f"{entry_timing}"
    )
    
    reasons.append(
        "ENTRY EXTENSION: "
        f"{entry_extension_multiple:.2f}x MEDIAN RANGE"
    )
    # ========================================================
    # 26. SCORE BREAKDOWN
    # ========================================================

    reasons.append(
        f"SCORE BREAKDOWN: "
        f"STRUCTURE {structure_score}/30 | "
        f"CANDLE {candle_score}/20 | "
        f"STRUCTURAL CONFIRMATION "
        f"{structural_confirmation_score}/15 | "
        f"FRESHNESS {freshness_score}/10 | "
        f"CONFIDENCE {confidence_score}/10 | "
        f"INTEGRITY {integrity_score}/10 | "
        f"CONFLUENCE {confluence_score}/5"
    )

    # ========================================================
    # PATCH 19 — FINAL NEXT-CANDLE SIGNAL GATE
    # ========================================================
    #
    # PURPOSE
    # -------
    # This is the FINAL permission gate before BUY / SELL.
    #
    # Step 14 may calculate a high score, but a high score alone
    # is NOT sufficient to generate a next-candle signal.
    #
    # A BUY / SELL signal requires ALL mandatory conditions below:
    #
    #   1. Confirmed structural confirmation
    #   2. Confirmed Step 16 confirmation
    #   3. Valid entry trigger
    #   4. Structural authorization: fresh BOS OR valid continuation
    #   6. Current candle aligned with setup
    #   7. Strong candle body (>=70%)
    #   8. Detection confidence >=85%
    #   9. Sequence integrity >=90%
    #  10. Confluence >=75
    #  11. No major rejection
    #  12. No negative price-location conflict
    #
    # A CHoCH alone can NEVER authorize BUY / SELL.
    #
    # This patch does NOT replace Step 14.
    # It acts as the final safety gate.
    # ========================================================
    
    final_gate_blockers = []
    
    # ========================================================
    # 1. STRUCTURAL CONFIRMATION
    # ========================================================
    
    structural_confirmation_status = str(
        setup_analysis.get(
            "structural_confirmation_status",
            ""
        )
    ).upper().strip()
    
    structural_confirmation_quality = str(
        setup_analysis.get(
            "structural_confirmation_quality",
            "UNKNOWN"
        )
    ).upper().strip()
    
    expected_structural_confirmation = (
        f"CONFIRMED {direction}"
    )
    
    if (
        structural_confirmation_status
        !=
        expected_structural_confirmation
    ):
    
        final_gate_blockers.append(
            "STRUCTURAL CONFIRMATION IS NOT FULLY CONFIRMED"
        )
    
    # ========================================================
    # 2. STEP 16 CONFIRMATION
    # ========================================================
    
    confirmation_status = str(
        setup_analysis.get(
            "confirmation_status",
            ""
        )
    ).upper().strip()
    
    expected_confirmation = (
        f"CONFIRMED {direction}"
    )
    
    if (
        confirmation_status
        !=
        expected_confirmation
    ):
    
        final_gate_blockers.append(
            "CONFIRMATION ENGINE HAS NOT FULLY CONFIRMED "
            f"{direction}"
        )
       
    # ========================================================
    # ENTRY TRIGGER VALIDATION
    # ========================================================
    #
    # The Entry Trigger engine may return direction-specific
    # trigger types such as:
    #
    #   VALID LONG POST-BREAKOUT TRIGGER
    #   VALID SHORT POST-BREAKDOWN TRIGGER
    #
    # Therefore we must NOT require an exact generic string
    # such as:
    #
    #   VALID LONG TRIGGER
    #
    # The trigger must instead:
    #   1. Be VALID
    #   2. Match the setup direction
    #   3. End with TRIGGER
    # ========================================================
    
    entry_trigger = str(
        setup_analysis.get(
            "entry_trigger",
            ""
        )
    ).upper().strip()
    
    
    expected_direction_trigger = (
        f"VALID {direction}"
    )
    
    
    entry_trigger_valid = (
        entry_trigger.startswith(
            expected_direction_trigger
        )
        and
        entry_trigger.endswith(
            "TRIGGER"
        )
    )
    
    
    if not entry_trigger_valid:
    
        final_gate_blockers.append(
            "ENTRY TRIGGER IS NOT VALID"
        )
    
    # ========================================================
    # 4. CANDLE ALIGNMENT
    # ========================================================
    
    if candle_alignment != "ALIGNED":
    
        final_gate_blockers.append(
            "CURRENT CANDLE IS NOT ALIGNED "
            "WITH THE STRUCTURAL DIRECTION"
        )
    
    # ========================================================
    # 5. CANDLE BODY STRENGTH
    # ========================================================
    
    try:
    
        body_percentage = float(
            sequence.get(
                "body_percentage",
                0
            ) or 0
        )
    
    except Exception:
    
        body_percentage = 0.0
    
    if body_percentage < 70:
    
        final_gate_blockers.append(
            "CURRENT CANDLE BODY IS BELOW "
            f"THE 70% MINIMUM ({body_percentage:.1f}%)"
        )
    
    # ========================================================
    # 6. DETECTION CONFIDENCE
    # ========================================================
    
    if detection_confidence < 85:
    
        final_gate_blockers.append(
            "DETECTION CONFIDENCE IS BELOW "
            f"85% ({detection_confidence:.1f}%)"
        )
    
    # ========================================================
    # 7. SEQUENCE INTEGRITY
    # ========================================================
    
    if sequence_integrity < 90:
    
        final_gate_blockers.append(
            "SEQUENCE INTEGRITY IS BELOW "
            f"90% ({sequence_integrity:.1f}%)"
        )
    
    # ========================================================
    # 8. CONFLUENCE
    # ========================================================
    
    if confluence < 75:
    
        final_gate_blockers.append(
            "CONFLUENCE IS BELOW "
            f"75 ({confluence:.1f})"
        )
    
    # ========================================================
    # 9. MAJOR REJECTION
    # ========================================================
    
    if major_rejection:
    
        final_gate_blockers.append(
            "MAJOR CANDLE REJECTION INVALIDATES "
            "THE NEXT-CANDLE SIGNAL"
        )
    
    # ========================================================
    # 10. PRICE LOCATION
    # ========================================================
    
    location_effect = str(
        setup_analysis.get(
            "location_effect",
            "UNKNOWN"
        )
    ).upper().strip()
    
    if location_effect == "NEGATIVE":
    
        final_gate_blockers.append(
            "PRICE LOCATION CONFLICTS WITH "
            "THE SETUP DIRECTION"
        )
    
    # ========================================================
    # 11. EVENT ALIGNMENT
    # ========================================================
    
    stale_event_superseded = bool(
        setup_analysis.get(
            "structural_latest_event_superseded",
            False
        )
    )

    if event_alignment != "ALIGNED":

        if (
            stale_event_superseded
            and
            structural_confirmation_status
            ==
            f"CONFIRMED {direction}"
            and
            structural_confirmation_quality
            ==
            "CONTINUATION"
        ):

            reasons.append(
                "STALE COUNTER-DIRECTIONAL EVENT IS "
                "OVERRIDDEN BY THE NEWER CURRENT STRUCTURAL REGIME"
            )

        else:

            final_gate_blockers.append(
                "LATEST STRUCTURAL EVENT IS NOT "
                "ALIGNED WITH THE SETUP DIRECTION"
            )

    # ========================================================
    # 12. STRUCTURAL AUTHORIZATION — FRESH BOS OR CONTINUATION
    # ========================================================
    #
    # The old gate incorrectly required a fresh BOS for EVERY
    # signal. That made STRUCTURAL_CONTINUATION impossible.
    #
    # There are now two legitimate authorization paths:
    #
    #   A. FRESH BOS
    #      confirming BOS <= 5 candles old
    #
    #   B. STRUCTURAL CONTINUATION
    #      structural confirmation engine explicitly confirms
    #      the setup as a continuation
    #
    # A CHoCH alone still does not authorize a signal. The
    # continuation engine must confirm bias + aligned event +
    # aligned current structure + no newer counter-event.
    # ========================================================

    structural_confirming_event = (
        setup_analysis.get(
            "structural_confirming_event"
        )
    )

    confirming_event_name = ""

    if isinstance(
        structural_confirming_event,
        dict
    ):
        confirming_event_name = str(
            structural_confirming_event.get(
                "event",
                ""
            )
        ).upper().strip()

    structural_confirming_event_age = (
        setup_analysis.get(
            "structural_confirming_event_age"
        )
    )

    try:
        if structural_confirming_event_age is not None:
            structural_confirming_event_age = int(
                structural_confirming_event_age
            )
    except Exception:
        structural_confirming_event_age = None

    structural_confirmation_quality = str(
        setup_analysis.get(
            "structural_confirmation_quality",
            ""
        )
    ).upper().strip()

    structural_confirmation_status = str(
        setup_analysis.get(
            "structural_confirmation_status",
            ""
        )
    ).upper().strip()

    fresh_bos_authorized = (
        confirming_event_name == expected_bos
        and
        structural_confirming_event_age is not None
        and
        0 <= structural_confirming_event_age <= 5
    )

    continuation_authorized = (
        signal_path == "STRUCTURAL_CONTINUATION"
        and
        structural_confirmation_status
        ==
        f"CONFIRMED {direction}"
        and
        structural_confirmation_quality
        ==
        "CONTINUATION"
    )

    if fresh_bos_authorized:
        reasons.append(
            f"AUTHORITATIVE CONFIRMING {expected_bos}: "
            f"{structural_confirming_event_age} CANDLES OLD"
        )

    elif continuation_authorized:
        reasons.append(
            "STRUCTURAL CONTINUATION AUTHORIZATION: "
            "FRESH BOS NOT REQUIRED"
        )

    else:
        final_gate_blockers.append(
            "NO VALID STRUCTURAL AUTHORIZATION PATH "
            "(FRESH BOS OR STRUCTURAL CONTINUATION)"
        )
    
    # ========================================================
    # PATCH 31 — ENTRY TIMING SAFETY GATE
    # ========================================================
    #
    # Entry timing is now a FINAL SIGNAL QUALITY CONTROL.
    #
    # TIMELY:
    #     <= 1.25x median range
    #     Fully acceptable.
    #
    # EXTENDED:
    #     <= 2.00x median range
    #     Allowed, but only as a weaker entry.
    #
    # LATE:
    #     <= 3.00x median range
    #     Too extended for a next-candle signal.
    #
    # SEVERELY EXTENDED:
    #     > 3.00x median range
    #     Never authorize a next-candle signal.
    # ========================================================
    
    if entry_timing == "LATE":
    
        final_gate_blockers.append(
            "ENTRY IS TOO EXTENDED FOR A NEXT-CANDLE SIGNAL "
            f"({entry_extension_multiple:.2f}x MEDIAN RANGE)"
        )
    
    elif entry_timing == "SEVERELY EXTENDED":
    
        final_gate_blockers.append(
            "ENTRY IS SEVERELY EXTENDED "
            f"({entry_extension_multiple:.2f}x MEDIAN RANGE)"
        )
    
    elif entry_timing == "UNKNOWN":
    
        final_gate_blockers.append(
            "ENTRY TIMING COULD NOT BE VALIDATED"
        )
    
    # ========================================================
    # 14. STRUCTURAL COUNTER-EVENT CHECK
    # ========================================================
    #
    # A counter-directional CHoCH by itself must never produce
    # a signal.
    #
    # If the structural confirmation engine still says the setup
    # is developing or waiting, the signal is blocked.
    # ========================================================
    
    if (
        "DEVELOPING"
        in
        structural_confirmation_status
    ):
    
        final_gate_blockers.append(
            "STRUCTURAL SETUP IS STILL DEVELOPING"
        )
    
    elif (
        "WAIT"
        in
        structural_confirmation_status
    ):
    
        final_gate_blockers.append(
            "STRUCTURAL CONFIRMATION IS STILL WAITING"
        )
    
    # ========================================================
    # 15. FINAL GATE RESULT
    # ========================================================
    
    if final_gate_blockers:
    
        blockers.extend(
            final_gate_blockers
        )
    
        reasons.append(
            "FINAL NEXT-CANDLE SIGNAL GATE: "
            "BLOCKED"
        )
    
        for gate_reason in final_gate_blockers:
    
            reasons.append(
                f"FINAL GATE — {gate_reason}"
            )
    
    else:
    
        reasons.append(
            "FINAL NEXT-CANDLE SIGNAL GATE: "
            "PASSED"
        )
    # ========================================================
    # 27. HARD BLOCKERS
    # ========================================================

    if blockers:

        return {
            "signal":
                "NO SIGNAL",

            "trigger":
                blockers[0],

            "event":
                authoritative_event_name,

            "event_age":
                authoritative_latest_event_age,

            "score":
                total_score,

            "decision":
                "NO SIGNAL",

            # ====================================================
            # PATCH 21 — DECISION STATE FOR HARD BLOCK
            # ====================================================

            "structural_confirmation_status":
                structural_confirmation_status,

            "structural_confirmation_quality":
                structural_confirmation_quality,

            "structural_confirming_event":
                confirming_event_name,

            "structural_confirming_event_age":
                structural_confirming_event_age,

            "signal_path":
                signal_path,

            "direction":
                direction,

            "final_gate_blocked":
                True,

            "final_gate_blockers":
                final_gate_blockers,
            
            "reasons":
                unique_messages(
                    blockers
                    +
                    warnings
                    +
                    reasons
                ),

            "components": {

                "structure":
                    structure_score,

                "candle":
                    candle_score,

                "structural_confirmation":
                    structural_confirmation_score,

                "freshness":
                    freshness_score,

                "confidence":
                    confidence_score,

                "integrity":
                    integrity_score,

                "confluence":
                    confluence_score
            }
        }

    # ========================================================
    # 28. FINAL DECISION
    # ========================================================

    if total_score >= 72:

        if direction == "LONG":

            signal = "BUY"

            if signal_path == "FRESH_BOS":

                trigger = (
                    "BULLISH BOS "
                    "CONFIRMATION"
                )

            else:

                trigger = (
                    "BULLISH STRUCTURAL "
                    "CONTINUATION"
                )

        else:

            signal = "SELL"

            if signal_path == "FRESH_BOS":

                trigger = (
                    "BEARISH BOS "
                    "CONFIRMATION"
                )

            else:

                trigger = (
                    "BEARISH STRUCTURAL "
                    "CONTINUATION"
                )

        decision = "SIGNAL"

    elif total_score >= 65:

        signal = "WATCH"

        trigger = (
            "STRUCTURAL SETUP DEVELOPING"
        )

        decision = "WATCH"

    else:

        signal = "NO SIGNAL"

        trigger = (
            "INSUFFICIENT SIGNAL QUALITY"
        )

        decision = "NO SIGNAL"

    # ========================================================
    # 29. FINAL RESULT
    # ========================================================

    return {

        "signal":
            signal,

        "trigger":
            trigger,

        "event":
            authoritative_event_name,

        "event_age":
            authoritative_latest_event_age,

        "score":
            total_score,

        "decision":
            decision,

        # ====================================================
        # PATCH 21 — DECISION STATE FOR SIGNAL AUDIT
        # ====================================================

        "structural_confirmation_status":
            structural_confirmation_status,

        "structural_confirmation_quality":
            structural_confirmation_quality,

        "structural_confirming_event":
            confirming_event_name,

        "structural_confirming_event_age":
            structural_confirming_event_age,

        "signal_path":
            signal_path,

        "direction":
            direction,

        "final_gate_blocked":
            bool(final_gate_blockers),

        "final_gate_blockers":
            final_gate_blockers,

        "reasons":
            unique_messages(
                warnings + reasons
            ),

        "components": {

            "structure":
                structure_score,

            "candle":
                candle_score,

            "structural_confirmation":
                structural_confirmation_score,

            "freshness":
                freshness_score,

            "confidence":
                confidence_score,

            "integrity":
                integrity_score,

            "confluence":
                confluence_score
        }
    }

# ============================================================
# RUN PATCH 16 — CONFIRMATION ENGINE
# ============================================================

confirmation_result = evaluate_confirmation(
    sequence,
    setup_analysis
)

# Store confirmation information for later signal integration.

setup_analysis[
    "confirmation_status"
] = confirmation_result[
    "confirmation_status"
]

setup_analysis[
    "confirmation_quality"
] = confirmation_result[
    "confirmation_quality"
]

setup_analysis[
    "confirmation_score"
] = confirmation_result[
    "confirmation_score"
]

setup_analysis[
    "confirmation_reasons"
] = confirmation_result[
    "confirmation_reasons"
]

# ============================================================
# RUN PATCH 17 — STRUCTURAL CONFIRMATION ENGINE
# ============================================================

# PATCH 18 — CONNECT RECONSTRUCTED CANDLES
# Structural Confirmation needs access to the actual
# reconstructed candle OHLC data.
#
# We create a temporary copy of the sequence analysis
# so the existing sequence_analysis object is NOT changed.

structural_sequence = dict(
    sequence
)

structural_sequence["candles"] = (
    st.session_state.get(
        "candles",
        []
    )
)

structural_confirmation_result = (
    evaluate_structural_confirmation(
        structural_sequence,
        setup_analysis
    )
)

setup_analysis[
    "structural_confirmation_status"
] = (
    structural_confirmation_result[
        "structural_confirmation_status"
    ]
)

setup_analysis[
    "structural_confirmation_quality"
] = (
    structural_confirmation_result[
        "structural_confirmation_quality"
    ]
)

setup_analysis[
    "structural_confirmation_score"
] = (
    structural_confirmation_result[
        "structural_confirmation_score"
    ]
)

setup_analysis[
    "structural_reference_level_y"
] = (
    structural_confirmation_result[
        "structural_reference_level_y"
    ]
)

setup_analysis[
    "structural_reference_level_type"
] = (
    structural_confirmation_result[
        "structural_reference_level_type"
    ]
)

setup_analysis[
    "structural_current_close_y"
] = (
    structural_confirmation_result[
        "structural_current_close_y"
    ]
)

setup_analysis[
    "structural_level_reclaimed"
] = (
    structural_confirmation_result[
        "structural_level_reclaimed"
    ]
)

setup_analysis[
    "structural_confirming_event"
] = (
    structural_confirmation_result[
        "structural_confirming_event"
    ]
)

setup_analysis[
    "structural_confirming_event_age"
] = (
    structural_confirmation_result.get(
        "structural_confirming_event_age"
    )
)
setup_analysis[
    "structural_counter_event"
] = (
    structural_confirmation_result[
        "structural_counter_event"
    ]
)

setup_analysis[
    "structural_confirmation_reasons"
] = (
    structural_confirmation_result[
        "structural_confirmation_reasons"
    ]
)

setup_analysis[
    "structural_latest_event"
] = (
    structural_confirmation_result.get(
        "structural_latest_event"
    )
)

setup_analysis[
    "structural_latest_event_age"
] = (
    structural_confirmation_result.get(
        "structural_latest_event_age"
    )
)

setup_analysis[
    "structural_current_sequence_index"
] = (
    structural_confirmation_result.get(
        "structural_current_sequence_index"
    )
)

setup_analysis[
    "structural_current_sequence_age"
] = (
    structural_confirmation_result.get(
        "structural_current_sequence_age"
    )
)

setup_analysis[
    "structural_latest_event_superseded"
] = (
    structural_confirmation_result.get(
        "structural_latest_event_superseded",
        False
    )
)
# ============================================================
# NEXT-CANDLE DIRECTION PREDICTION ENGINE
# ============================================================
#
# This engine is intentionally independent from the validated
# BUY / SELL trade engine below.  Its job is NOT to decide whether
# a trade is valid.  Its only question is:
#
#     "Given the candles visible in this screenshot, which
#      direction is the NEXT candle more likely to take?"
#
# It therefore ALWAYS returns UP or DOWN when enough candles exist.
# The score is a model-strength score, NOT a calibrated probability.
# ============================================================

def predict_next_candle(candles, sequence=None, setup_analysis=None):
    """Four-part next-candle model: direction, continuation/reversal,
    contradiction, and market reliability. Scores are heuristic, not probabilities.
    """
    if candles is None or len(candles) < 6:
        return {
            "prediction": "UNKNOWN", "direction": "UNKNOWN", "strength": 0.0,
            "bullish_score": 0.0, "bearish_score": 0.0, "net_score": 0.0,
            "regime": "INSUFFICIENT DATA", "reliability": "LOW",
            "reversal_risk": "UNKNOWN", "directional_evidence": "INSUFFICIENT",
            "reasons": ["At least 6 reconstructed candles are required for the four-part assessment."],
            "evidence": [], "analysis": {},
        }

    sequence = sequence or {}
    setup_analysis = setup_analysis or {}

    def clamp(v, lo=-100.0, hi=100.0):
        return max(lo, min(hi, float(v)))

    def num(c, key, default=0.0):
        try:
            v = float(c.get(key, default))
            return v if np.isfinite(v) else default
        except (TypeError, ValueError):
            return default

    def sign(c):
        color = str(c.get("color", "")).upper()
        if color == "GREEN": return 1
        if color == "RED": return -1
        body = num(c, "body_height")
        return 1 if body < 0 else -1 if body > 0 else 0

    recent = list(candles[-12:])
    current = recent[-1]
    closes = [num(c, "close") for c in recent]
    heights = [max(num(c, "height", 1.0), 1.0) for c in recent]
    directions = [sign(c) for c in recent]
    valid_dirs = [d for d in directions if d]
    avg_range = max(float(np.median(heights)), 1.0)

    try:
        regime = detect_market_regime(candles)
    except Exception:
        regime = {"regime": "TRANSITION / MIXED", "trend_efficiency": 0.0,
                  "direction_flip_rate": 0.5, "relative_latest_range": 1.0,
                  "reason": "Regime assessment unavailable."}
    regime_name = str(regime.get("regime", "TRANSITION / MIXED"))

    # PART 1 — DIRECTION: use net price displacement and close-location behaviour.
    displacement = closes[0] - closes[-1]  # image Y is inverted: lower Y = higher price
    displacement_norm = displacement / avg_range
    path_direction_score = clamp(np.tanh(displacement_norm / 1.8) * 34.0)

    # A short linear slope is used as a single trend measure, not stacked with
    # candle counts, body momentum and swing labels as separate votes.
    x = np.arange(len(closes), dtype=float)
    try:
        slope = float(np.polyfit(x, np.asarray(closes, dtype=float), 1)[0])
        slope_score = clamp(np.tanh((-slope / avg_range) * 5.0) * 18.0)
    except Exception:
        slope_score = 0.0
    direction_score = path_direction_score * 0.70 + slope_score * 0.30

    # One structural context vote only. BOS/CHoCH and swing structure are not
    # separately added because they frequently describe the same movement.
    structural_bias = str(sequence.get("structural_bias", setup_analysis.get("structural_bias", ""))).upper()
    structure_vote = 0.0
    if "BULL" in structural_bias:
        structure_vote = 8.0
    elif "BEAR" in structural_bias:
        structure_vote = -8.0
    direction_score += structure_vote

    # PART 2 — CONTINUATION VS REVERSAL: assess the latest candle's close location,
    # body strength, wick rejection, and whether bodies are contracting.
    height = max(num(current, "height", 1.0), 1.0)
    body = abs(num(current, "body_height"))
    body_ratio = min(1.0, body / height)
    upper = max(0.0, num(current, "upper_wick")) / height
    lower = max(0.0, num(current, "lower_wick")) / height
    current_dir = sign(current)
    body_strength = body_ratio * 12.0 * current_dir

    # Candle close position: reconstructed high/low are in screen coordinates.
    high_y, low_y, close_y = num(current, "high"), num(current, "low"), num(current, "close")
    span = max(low_y - high_y, 1.0)
    close_position = clamp((close_y - high_y) / span, 0.0, 1.0)
    # A close near the top of the chart candle range supports UP; near bottom supports DOWN.
    close_location_score = (close_position - 0.5) * -16.0

    reversal_score = 0.0
    reversal_reasons = []
    if upper >= 0.22 and upper > lower * 1.25:
        reversal_score -= min(22.0, upper * 28.0)
        reversal_reasons.append("Upper-wick rejection: buyers failed to hold the higher price area.")
    if lower >= 0.22 and lower > upper * 1.25:
        reversal_score += min(22.0, lower * 28.0)
        reversal_reasons.append("Lower-wick rejection: sellers failed to hold the lower price area.")

    # Contraction is measured against the previous two candle bodies, not only
    # the previous candle, to reduce one-candle noise.
    body_sizes = [abs(num(c, "body_height")) for c in recent]
    contraction = False
    if len(body_sizes) >= 4:
        prior_mean = float(np.mean(body_sizes[-4:-1]))
        contraction = prior_mean > 0 and body_sizes[-1] < prior_mean * 0.62
    if contraction and current_dir:
        reversal_score -= current_dir * 8.0
        reversal_reasons.append("Latest body has contracted sharply against the preceding three-candle average.")

    continuation_score = body_strength + close_location_score

    # REGIME-DRIVEN DIRECTION MODEL: the detected regime selects the model.
    # All inputs come from this screenshot; no prior screenshots are required.
    regime_model = regime_name
    regime_detail = {}
    prior = recent[:-1] if len(recent) > 1 else recent
    prior_high_y = min([num(c, "high", num(c, "close")) for c in prior])
    prior_low_y = max([num(c, "low", num(c, "close")) for c in prior])
    visible_span = max(prior_low_y - prior_high_y, 1.0)
    latest_close_y = num(current, "close")
    range_position = clamp((latest_close_y - prior_high_y) / visible_span, 0.0, 1.0)
    # In screen coordinates, a larger Y is a lower market price.
    # Near lower range boundary favours UP rejection; upper boundary favours DOWN.
    range_rejection_score = (range_position - 0.5) * 34.0
    breakout_score = 0.0
    if latest_close_y < prior_high_y:
        breakout_score = 18.0
    elif latest_close_y > prior_low_y:
        breakout_score = -18.0

    recent_three = recent[-3:]
    short_pressure = clamp(np.tanh(
        (num(recent_three[0], "close") - num(recent_three[-1], "close"))
        / avg_range / 1.5
    ) * 30.0)

    if regime_name == "TRENDING":
        combined_direction = clamp(
            direction_score * 0.48 + continuation_score * 0.72
            + reversal_score * 1.10 + structure_vote * 0.25
        )
        regime_detail = {
            "primary_logic": "Trend continuation versus exhaustion",
            "trend_pressure": round(direction_score, 1),
            "continuation_weighted": round(continuation_score * 0.72, 1),
            "reversal_weighted": round(reversal_score * 1.10, 1),
        }
    elif regime_name == "RANGING / CHOPPY":
        combined_direction = clamp(
            range_rejection_score * 0.85 + reversal_score * 1.15
            + breakout_score * 0.65 + continuation_score * 0.18
            + direction_score * 0.12
        )
        regime_detail = {
            "primary_logic": "Range position, boundary rejection and breakout",
            "range_position": round(range_position, 3),
            "range_rejection_score": round(range_rejection_score, 1),
            "breakout_score": round(breakout_score, 1),
        }
    elif regime_name == "TRANSITION / MIXED":
        combined_direction = clamp(
            short_pressure * 0.70 + direction_score * 0.22
            + continuation_score * 0.42 + reversal_score * 1.20
            + structure_vote * 0.12
        )
        regime_detail = {
            "primary_logic": "Emerging pressure and directional handover",
            "short_pressure": round(short_pressure, 1),
            "full_window_direction": round(direction_score, 1),
            "reversal_weighted": round(reversal_score * 1.20, 1),
        }
    elif regime_name == "UNSTABLE / HIGH VOLATILITY":
        latest_pressure = short_pressure * 0.45 + body_strength * 0.35
        combined_direction = clamp(
            latest_pressure + close_location_score * 0.75
            + reversal_score * 1.25 + direction_score * 0.12
            + structure_vote * 0.08
        )
        regime_detail = {
            "primary_logic": "Immediate pressure versus volatility-driven rejection",
            "latest_pressure": round(latest_pressure, 1),
            "close_location_score": round(close_location_score, 1),
            "reversal_weighted": round(reversal_score * 1.25, 1),
        }
    else:
        combined_direction = clamp(
            direction_score + continuation_score * 0.45 + reversal_score
        )
        regime_model = "DEFAULT / FALLBACK"
        regime_detail = {"primary_logic": "Default blended price-action model"}

    # PART 3 — CONTRADICTION: explicitly look for evidence against the candidate.
    contradiction_points = []
    candidate_dir = 1 if combined_direction >= 0 else -1
    if structure_vote and np.sign(structure_vote) != candidate_dir:
        contradiction_points.append("Current structural bias conflicts with the price-action direction.")
    if reversal_score and np.sign(reversal_score) != candidate_dir:
        contradiction_points.append("Latest-candle rejection conflicts with the proposed direction.")
    if current_dir and current_dir != candidate_dir:
        contradiction_points.append("The latest candle closes against the proposed direction.")
    last_three = [d for d in directions[-3:] if d]
    if len(last_three) == 3 and len(set(last_three)) == 1 and last_three[-1] != candidate_dir:
        contradiction_points.append("The latest three candles are aligned against the proposed direction.")

    contradiction_count = len(contradiction_points)
    contradiction_penalty = min(24.0, contradiction_count * 6.0)
    # Contradictions reduce confidence in the candidate direction; they must
    # never mathematically boost a DOWN candidate toward UP (or vice versa).
    # Do not let a penalty alone manufacture an opposite-direction prediction.
    candidate_strength = max(0.01, abs(combined_direction) - contradiction_penalty)
    final_score = candidate_dir * candidate_strength
    prediction = "UP" if final_score > 0 else "DOWN"
    prediction_dir = 1 if prediction == "UP" else -1

    # PART 4 — RELIABILITY: a separate quality assessment, not another vote
    # for direction. Regime, disagreement, volatility and reversal risk reduce it.
    efficiency = float(regime.get("trend_efficiency", 0.0) or 0.0)
    flip_rate = float(regime.get("direction_flip_rate", 0.0) or 0.0)
    relative_range = float(regime.get("relative_latest_range", 1.0) or 1.0)
    reversal_magnitude = abs(reversal_score)
    reliability_score = 72.0
    reliability_score -= min(22.0, contradiction_count * 7.0)
    reliability_score -= min(20.0, reversal_magnitude * 0.75)
    if regime_name == "RANGING / CHOPPY": reliability_score -= 14.0
    elif regime_name == "TRANSITION / MIXED": reliability_score -= 9.0
    elif regime_name == "UNSTABLE / HIGH VOLATILITY": reliability_score -= 24.0
    elif regime_name == "TRENDING": reliability_score += 4.0
    if flip_rate >= 0.65: reliability_score -= 8.0
    if relative_range >= 1.8: reliability_score -= 8.0
    if efficiency < 0.18: reliability_score -= 6.0
    reliability_score = round(max(20.0, min(78.0, reliability_score)), 1)

    if reliability_score >= 62:
        reliability = "HIGHER RELIABILITY"
    elif reliability_score >= 45:
        reliability = "MODERATE RELIABILITY"
    else:
        reliability = "LOW RELIABILITY"

    if reversal_magnitude >= 12 or contradiction_count >= 2:
        reversal_risk = "HIGH"
    elif reversal_magnitude >= 6 or contradiction_count == 1:
        reversal_risk = "ELEVATED"
    else:
        reversal_risk = "LOW"

    abs_direction = abs(final_score)
    if abs_direction >= 24: directional_evidence = "STRONGER"
    elif abs_direction >= 11: directional_evidence = "MODERATE"
    else: directional_evidence = "WEAK"

    # Preserve legacy score fields for the existing UI and journal.
    bullish_score = max(0.0, final_score)
    bearish_score = max(0.0, -final_score)
    reasons = [f"Regime-driven model ({regime_model}) favors {prediction}; net directional evidence is {final_score:+.1f}."]
    reasons.append(f"Continuation assessment: {continuation_score:+.1f}; reversal pressure: {reversal_score:+.1f}.")
    reasons.append(f"Contradiction checks found {contradiction_count} opposing factor(s).")
    reasons.append(f"Market regime: {regime_name}. {regime.get('reason', '')}")
    reasons.append(f"Selected prediction logic: {regime_detail.get('primary_logic', 'Default price-action model')}.")
    reasons.extend(reversal_reasons)
    reasons.extend(contradiction_points)
    if contraction:
        reasons.append("Latest candle body is materially smaller than the preceding three-candle average.")
    if structure_vote:
        reasons.append(f"Structural bias contributes one context vote ({structural_bias}).")

    evidence = [
        ("Price displacement / slope", "BULLISH" if direction_score >= 0 else "BEARISH", round(abs(direction_score), 1)),
        ("Latest candle continuation", "BULLISH" if continuation_score >= 0 else "BEARISH", round(abs(continuation_score), 1)),
        ("Reversal pressure", "BULLISH" if reversal_score >= 0 else "BEARISH", round(abs(reversal_score), 1)),
        ("Structural context", "BULLISH" if structure_vote >= 0 else "BEARISH", round(abs(structure_vote), 1)),
    ]
    evidence = [item for item in evidence if item[2] > 0]

    return {
        "prediction": prediction, "direction": prediction,
        "strength": reliability_score,
        "bullish_score": round(bullish_score, 1),
        "bearish_score": round(bearish_score, 1),
        "net_score": round(final_score, 1),
        "regime": regime_name,
        "regime_model": regime_model,
        "regime_detail": regime_detail,
        "regime_reason": regime.get("reason", ""),
        "regime_confidence_note": reliability,
        "reliability": reliability,
        "reliability_score": reliability_score,
        "reversal_risk": reversal_risk,
        "directional_evidence": directional_evidence,
        "continuation_score": round(continuation_score, 1),
        "reversal_score": round(reversal_score, 1),
        "contradiction_count": contradiction_count,
        "contradictions": contradiction_points,
        "latest_event": "NOT USED AS A SEPARATE VOTE",
        "latest_event_age": None,
        "body_percentage": round(body_ratio * 100.0, 1),
        "upper_wick_percentage": round(upper * 100.0, 1),
        "lower_wick_percentage": round(lower * 100.0, 1),
        "reasons": reasons[:12],
        "evidence": evidence,
        "analysis": {
            "direction_score": round(direction_score, 1),
            "continuation_score": round(continuation_score, 1),
            "reversal_score": round(reversal_score, 1),
            "contradiction_count": contradiction_count,
            "reliability_score": reliability_score,
            "close_position": round(close_position, 3),
            "body_contraction": contraction,
        },
    }


# ============================================================
# V3 HYBRID MARKET INTELLIGENCE LAYER
# ============================================================
# This layer does not replace candle reconstruction, BOS/CHoCH,
# the existing regime detector, or the legacy next-candle model.
# It interprets their evidence as a market narrative, checks
# agreement/contradiction, and may abstain with NO TRADE.
#
# Important: this is a deterministic local reasoning layer, not
# an external LLM. Every conclusion is traceable to measured inputs.
# ============================================================

def build_market_narrative(candles, sequence=None, setup_analysis=None,
                           prediction_result=None, regime_result=None):
    """Create a traceable market story from reconstructed chart evidence."""
    sequence = sequence or {}
    setup_analysis = setup_analysis or {}
    prediction_result = prediction_result or {}
    regime_result = regime_result or {}

    if candles is None or len(candles) < 8:
        return {
            "phase": "INSUFFICIENT DATA",
            "control": "UNKNOWN",
            "narrative": ["At least 8 reconstructed candles are required for the V3 narrative assessment."],
            "facts": [], "decision": "NO TRADE", "confidence": "LOW",
            "confidence_score": 0.0, "candidate": "UNKNOWN",
            "blockers": ["Insufficient candle history."],
            "support_distance": None, "resistance_distance": None,
        }

    recent = list(candles[-12:])
    def n(c, key, default=0.0):
        try:
            value = float(c.get(key, default))
            return value if np.isfinite(value) else default
        except (TypeError, ValueError):
            return default

    # Screenshot coordinates are inverted: smaller Y = higher market price.
    closes = [n(c, "close") for c in recent]
    ranges = [max(n(c, "height", 1.0), 1.0) for c in recent]
    scale = max(float(np.median(ranges)), 1.0)
    directions = []
    for c in recent:
        colour = str(c.get("color", "")).upper()
        if colour == "GREEN": directions.append(1)
        elif colour == "RED": directions.append(-1)
        else:
            body = n(c, "body_height")
            directions.append(1 if body < 0 else -1 if body > 0 else 0)

    last6 = [d for d in directions[-6:] if d]
    up_count = sum(d == 1 for d in last6)
    down_count = sum(d == -1 for d in last6)
    # Positive price movement is an upward move, despite inverted image Y.
    displacement_up = closes[0] - closes[-1]
    recent_up = closes[-4] - closes[-1]
    control = "BUYERS" if displacement_up > 0.35 * scale else "SELLERS" if displacement_up < -0.35 * scale else "BALANCED"

    # Locate simple close-based turning points. These are descriptive pivots,
    # not a replacement for the validated swing engine.
    peaks, troughs = [], []
    for i in range(1, len(closes) - 1):
        if closes[i] < closes[i-1] and closes[i] <= closes[i+1]:
            peaks.append((i, closes[i]))  # local price high (low screen Y)
        if closes[i] > closes[i-1] and closes[i] >= closes[i+1]:
            troughs.append((i, closes[i]))  # local price low (high screen Y)

    lower_high = (len(peaks) >= 2 and peaks[-1][1] > peaks[-2][1] + 0.15 * scale)
    higher_high = (len(peaks) >= 2 and peaks[-1][1] < peaks[-2][1] - 0.15 * scale)
    lower_low = (len(troughs) >= 2 and troughs[-1][1] > troughs[-2][1] + 0.15 * scale)
    higher_low = (len(troughs) >= 2 and troughs[-1][1] < troughs[-2][1] - 0.15 * scale)

    structural_bias = str(sequence.get("structural_bias", setup_analysis.get("structural_bias", "UNKNOWN"))).upper()
    latest_event = sequence.get("structural_latest_event", setup_analysis.get("structural_latest_event", ""))
    if isinstance(latest_event, dict):
        latest_event_text = str(latest_event.get("event", latest_event))
    else:
        latest_event_text = str(latest_event or "No current structural event supplied")
    regime = str(regime_result.get("regime", prediction_result.get("regime", "UNKNOWN")))

    narrative = []
    if control == "BUYERS":
        narrative.append("Across the visible window, price has made net upward progress; buyers have the broader-window advantage.")
    elif control == "SELLERS":
        narrative.append("Across the visible window, price has made net downward progress; sellers have the broader-window advantage.")
    else:
        narrative.append("The visible window has made little net progress; neither side has clear broad-window control.")

    if lower_high and lower_low:
        phase = "BEARISH STRUCTURE DEVELOPING"
        narrative.append("Recent close-based pivots show a lower high and a lower low: sellers are progressively gaining ground.")
    elif higher_high and higher_low:
        phase = "BULLISH STRUCTURE DEVELOPING"
        narrative.append("Recent close-based pivots show a higher high and a higher low: buyers are progressively gaining ground.")
    elif lower_high:
        phase = "BEARISH RECOVERY FAILURE / LOWER HIGH"
        narrative.append("The latest detected pivot high is lower than the preceding pivot high; the recovery has not reclaimed prior strength.")
    elif higher_low:
        phase = "BULLISH DEFENCE / HIGHER LOW"
        narrative.append("The latest detected pivot low is higher than the preceding pivot low; buyers are defending at a higher area.")
    else:
        phase = "TRANSITION / UNCONFIRMED"
        narrative.append("The recent pivots do not yet establish a clean higher-high/higher-low or lower-high/lower-low sequence.")

    if "BEAR" in structural_bias:
        narrative.append(f"The validated structural engine reports bearish bias ({structural_bias}).")
    elif "BULL" in structural_bias:
        narrative.append(f"The validated structural engine reports bullish bias ({structural_bias}).")
    else:
        narrative.append(f"The validated structural bias is {structural_bias}; structural direction is not decisive.")
    if latest_event_text and latest_event_text != "No current structural event supplied":
        narrative.append(f"Latest structural event supplied by V2.5: {latest_event_text}.")

    if recent_up > 0.25 * scale:
        narrative.append("The last four candles show short-term upward pressure.")
    elif recent_up < -0.25 * scale:
        narrative.append("The last four candles show short-term downward pressure.")
    else:
        narrative.append("The last four candles show limited directional displacement.")

    # Position within the visible range. Smaller Y is higher price.
    visible_top = min(n(c, "low", n(c, "close")) for c in recent)
    visible_bottom = max(n(c, "high", n(c, "close")) for c in recent)
    visible_span = max(visible_bottom - visible_top, 1.0)
    current_y = closes[-1]
    support_distance = max(0.0, (visible_bottom - current_y) / visible_span)
    resistance_distance = max(0.0, (current_y - visible_top) / visible_span)
    near_support = support_distance <= 0.18
    near_resistance = resistance_distance <= 0.18

    candidate = str(prediction_result.get("prediction", "UNKNOWN")).upper()
    if candidate not in ("UP", "DOWN"):
        candidate = "UNKNOWN"
    candidate_trade = "BUY" if candidate == "UP" else "SELL" if candidate == "DOWN" else "NO TRADE"
    blockers = []
    agreements = 0
    disagreements = 0

    if candidate_trade == "BUY":
        if "BULL" in structural_bias: agreements += 1
        elif "BEAR" in structural_bias: disagreements += 1; blockers.append("Validated structural bias opposes a BUY.")
        if control == "BUYERS": agreements += 1
        elif control == "SELLERS": disagreements += 1; blockers.append("Broader visible price displacement favours sellers.")
        if higher_high or higher_low: agreements += 1
        if lower_high or lower_low: disagreements += 1; blockers.append("Recent pivot structure contains bearish evidence.")
        if near_resistance: disagreements += 1; blockers.append("Price is close to the visible range high/resistance area.")
    elif candidate_trade == "SELL":
        if "BEAR" in structural_bias: agreements += 1
        elif "BULL" in structural_bias: disagreements += 1; blockers.append("Validated structural bias opposes a SELL.")
        if control == "SELLERS": agreements += 1
        elif control == "BUYERS": disagreements += 1; blockers.append("Broader visible price displacement favours buyers.")
        if lower_high or lower_low: agreements += 1
        if higher_high or higher_low: disagreements += 1; blockers.append("Recent pivot structure contains bullish evidence.")
        if near_support: disagreements += 1; blockers.append("Price is close to the visible range low/support area.")

    reliability_score = float(prediction_result.get("reliability_score", 0.0) or 0.0)
    directional_score = abs(float(prediction_result.get("net_score", 0.0) or 0.0))
    confidence_score = max(0.0, min(100.0,
        reliability_score * 0.55 + min(directional_score, 40.0) * 0.65
        + agreements * 5.0 - disagreements * 9.0
    ))

    if regime == "UNSTABLE / HIGH VOLATILITY":
        blockers.append("High-volatility regime: next-candle direction is less dependable.")
    if regime == "RANGING / CHOPPY":
        blockers.append("Choppy regime: directional follow-through is less dependable.")
    if candidate_trade == "NO TRADE":
        blockers.append("The underlying next-candle model did not return a usable direction.")
    if directional_score < 11:
        blockers.append("Directional evidence is weak (below the V3 minimum threshold).")
    if disagreements >= 2:
        blockers.append("Multiple independent evidence groups contradict the candidate direction.")

    # V3 is allowed to abstain. This is intentional; it does not force a trade.
    if (candidate_trade == "NO TRADE" or directional_score < 11 or
        reliability_score < 40 or disagreements >= 2 or
        (regime == "UNSTABLE / HIGH VOLATILITY" and confidence_score < 65)):
        decision = "NO TRADE"
    else:
        decision = candidate_trade

    if decision == "BUY":
        narrative.append("The evidence leans bullish, and no hard V3 abstention rule has been triggered.")
    elif decision == "SELL":
        narrative.append("The evidence leans bearish, and no hard V3 abstention rule has been triggered.")
    else:
        narrative.append("The evidence is too weak or conflicted for a responsible directional call; stand aside.")

    if confidence_score >= 70: confidence_label = "STRONGER EVIDENCE"
    elif confidence_score >= 50: confidence_label = "MODERATE EVIDENCE"
    else: confidence_label = "WEAK EVIDENCE"

    facts = [
        ("Market control", control), ("Narrative phase", phase),
        ("Structural bias", structural_bias), ("Regime", regime),
        ("Bullish candles in last six", up_count),
        ("Bearish candles in last six", down_count),
        ("Evidence agreements", agreements), ("Evidence conflicts", disagreements),
    ]
    return {
        "phase": phase, "control": control, "narrative": narrative,
        "facts": facts, "decision": decision, "candidate": candidate_trade,
        "confidence": confidence_label, "confidence_score": round(confidence_score, 1),
        "blockers": blockers, "agreements": agreements,
        "disagreements": disagreements,
        "support_distance": round(support_distance, 3),
        "resistance_distance": round(resistance_distance, 3),
        "regime": regime,
    }


# ============================================================
# MARKET REGIME DETECTOR + PREDICTION JOURNAL
# ============================================================

PREDICTION_JOURNAL_PATH = Path(__file__).with_name(
    "maluz_prediction_journal.csv"
)

JOURNAL_FIELDS = [
    "prediction_id", "timestamp", "instrument", "timeframe",
    "prediction", "strength", "regime", "trend_efficiency",
    "direction_flip_rate", "relative_latest_range", "actual_outcome",
    "correct"
]


def detect_market_regime(candles):
    """Classify visible price behaviour; this is a heuristic, not proof of a regime."""
    if candles is None or len(candles) < 6:
        return {
            "regime": "INSUFFICIENT DATA",
            "trend_efficiency": 0.0,
            "direction_flip_rate": 0.0,
            "relative_latest_range": 1.0,
            "reason": "At least 6 reconstructed candles are needed for regime classification.",
        }

    recent = candles[-12:]

    def safe_float(value, default=0.0):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    # In screenshot coordinates, lower Y means a higher price.
    closes = [safe_float(c.get("close", 0.0)) for c in recent]
    moves = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    total_path = sum(abs(move) for move in moves)
    net_move = abs(closes[-1] - closes[0])
    efficiency = net_move / total_path if total_path > 0 else 0.0

    directions = []
    for c in recent:
        color = str(c.get("color", "")).upper()
        if color == "GREEN":
            directions.append(1)
        elif color == "RED":
            directions.append(-1)
        else:
            body = safe_float(c.get("body_height", 0.0))
            directions.append(1 if body < 0 else -1 if body > 0 else 0)

    usable_directions = [d for d in directions if d != 0]
    pairs = list(zip(usable_directions, usable_directions[1:]))
    flip_rate = (
        sum(1 for a, b in pairs if a != b) / len(pairs)
        if pairs else 0.0
    )

    ranges = [max(safe_float(c.get("height", 1.0)), 1.0) for c in recent]
    median_range = float(np.median(ranges)) if ranges else 1.0
    relative_latest_range = ranges[-1] / max(median_range, 1.0)
    range_dispersion = float(np.std(ranges) / max(np.mean(ranges), 1.0)) if ranges else 0.0

    if relative_latest_range >= 2.0 or range_dispersion >= 0.85:
        regime = "UNSTABLE / HIGH VOLATILITY"
        reason = "Candle ranges are unusually large or inconsistent relative to recent candles."
    elif efficiency >= 0.45 and flip_rate <= 0.55:
        regime = "TRENDING"
        reason = "Price has made relatively efficient progress with limited direction switching."
    elif efficiency <= 0.25 and flip_rate >= 0.55:
        regime = "RANGING / CHOPPY"
        reason = "Price progress is limited relative to its path and candle direction switches frequently."
    else:
        regime = "TRANSITION / MIXED"
        reason = "Trend efficiency and direction switching do not clearly identify a trend or range."

    return {
        "regime": regime,
        "trend_efficiency": round(efficiency, 3),
        "direction_flip_rate": round(flip_rate, 3),
        "relative_latest_range": round(relative_latest_range, 2),
        "range_dispersion": round(range_dispersion, 3),
        "reason": reason,
    }


def _read_prediction_journal():
    if not PREDICTION_JOURNAL_PATH.exists():
        return pd.DataFrame(columns=JOURNAL_FIELDS)
    try:
        df = pd.read_csv(PREDICTION_JOURNAL_PATH)
        for field in JOURNAL_FIELDS:
            if field not in df.columns:
                df[field] = ""
        return df[JOURNAL_FIELDS]
    except Exception:
        return pd.DataFrame(columns=JOURNAL_FIELDS)


def _append_prediction_record(record):
    file_exists = PREDICTION_JOURNAL_PATH.exists()
    with PREDICTION_JOURNAL_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=JOURNAL_FIELDS)
        if not file_exists or PREDICTION_JOURNAL_PATH.stat().st_size == 0:
            writer.writeheader()
        writer.writerow({field: record.get(field, "") for field in JOURNAL_FIELDS})


def _save_prediction_journal(df):
    df[JOURNAL_FIELDS].to_csv(PREDICTION_JOURNAL_PATH, index=False)


def render_prediction_testing_panel(prediction_result, regime_result, candles):
    """Log point-in-time predictions and manually resolve their next-candle outcomes."""
    st.divider()
    st.subheader("🧪 Prediction Testing & Regime Monitor")
    st.caption(
        "Local CSV journal. Log a prediction before the next candle closes, then resolve it afterward. "
        "The journal does not place trades and does not alter the prediction engine."
    )
    st.caption(f"Journal file used by this running app: {PREDICTION_JOURNAL_PATH}")

    journal = _read_prediction_journal()
    if not journal.empty:
        journal["actual_outcome"] = journal["actual_outcome"].fillna("").astype(str)
        journal["correct"] = journal["correct"].fillna("").astype(str)

    instrument = st.text_input(
        "Instrument / OTC pair (for testing labels)",
        key="maluz_test_instrument",
        placeholder="e.g. EUR/USD OTC"
    )
    timeframe = st.selectbox(
        "Chart timeframe",
        options=["Unknown", "5 seconds", "15 seconds", "30 seconds", "1 minute", "5 minutes", "Other"],
        key="maluz_test_timeframe"
    )

    candle_signature = "|".join(
        f"{c.get('color','?')}:{c.get('open','')}:{c.get('high','')}:{c.get('low','')}:{c.get('close','')}"
        for c in candles[-8:]
    )
    prediction_id = hashlib.sha256(
        (candle_signature + str(instrument) + str(timeframe)).encode("utf-8")
    ).hexdigest()[:12]
    already_logged = (not journal.empty) and prediction_id in journal["prediction_id"].astype(str).values

    log_col1, log_col2 = st.columns([1, 2])
    with log_col1:
        if st.button("➕ Log current prediction", disabled=already_logged, key="maluz_log_prediction"):
            regime_result = regime_result or {}
            _append_prediction_record({
                "prediction_id": prediction_id,
                "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                "instrument": instrument.strip() or "UNSPECIFIED",
                "timeframe": timeframe,
                "prediction": prediction_result.get("prediction", "UNKNOWN"),
                "strength": prediction_result.get("strength", 0),
                "regime": regime_result.get("regime", "UNKNOWN"),
                "trend_efficiency": regime_result.get("trend_efficiency", ""),
                "direction_flip_rate": regime_result.get("direction_flip_rate", ""),
                "relative_latest_range": regime_result.get("relative_latest_range", ""),
                "actual_outcome": "",
                "correct": "",
            })
            st.success(f"Prediction {prediction_id} logged. Resolve it after the next candle closes.")
            st.rerun()
    with log_col2:
        if already_logged:
            st.info("This screenshot sequence is already in the journal. Avoid duplicate logging.")

    journal = _read_prediction_journal()
    if not journal.empty:
        unresolved = journal[journal["actual_outcome"].fillna("").astype(str).str.strip() == ""]
        if not unresolved.empty:
            st.write("**Resolve a prediction after its next candle has closed**")
            unresolved = unresolved.copy()
            unresolved["display"] = unresolved.apply(
                lambda r: f"{r['prediction_id']} | {r['timestamp']} | {r['instrument']} | predicted {r['prediction']} ({r['regime']})",
                axis=1
            )
            # Keep the selected prediction ID separate from the display label so
            # duplicate labels or dataframe index changes cannot update the wrong row.
            pending_options = unresolved["prediction_id"].astype(str).tolist()
            display_by_id = {
                str(row["prediction_id"]): (
                    f"{row['prediction_id']} | {row['timestamp']} | "
                    f"{row['instrument']} | predicted {row['prediction']} ({row['regime']})"
                )
                for _, row in unresolved.iterrows()
            }
            selected_id = st.selectbox(
                "Pending prediction — choose the row you tested",
                options=pending_options,
                format_func=lambda pid: display_by_id.get(str(pid), str(pid)),
                key="maluz_pending_prediction_id"
            )
            actual = st.selectbox(
                "Actual next candle outcome",
                ["UP", "DOWN", "DOJI / TIE", "UNREADABLE"],
                key="maluz_actual_outcome_v2"
            )
            if st.button("Save actual outcome", key="maluz_resolve_prediction_v2"):
                match = journal.index[journal["prediction_id"].astype(str) == str(selected_id)]
                if len(match) != 1:
                    st.error(
                        f"Could not uniquely identify prediction {selected_id}. "
                        "No changes were saved. Refresh the app and try again."
                    )
                else:
                    idx = match[0]
                    predicted = str(journal.loc[idx, "prediction"]).strip().upper()
                    actual_normalized = str(actual).strip().upper()
                    correct = (
                        "" if actual_normalized in ("DOJI / TIE", "UNREADABLE")
                        else str(predicted == actual_normalized)
                    )
                    journal.loc[idx, "actual_outcome"] = actual_normalized
                    journal.loc[idx, "correct"] = correct
                    _save_prediction_journal(journal)
                    # Read the file back to verify persistence before reporting success.
                    verify = _read_prediction_journal()
                    saved = verify[verify["prediction_id"].astype(str) == str(selected_id)]
                    if len(saved) == 1 and str(saved.iloc[0]["actual_outcome"]).strip().upper() == actual_normalized:
                        st.success(
                            f"Saved and verified: {selected_id} — predicted {predicted}, "
                            f"actual {actual_normalized}, correct = {correct or 'not scored'}."
                        )
                        st.rerun()
                    else:
                        st.error(
                            "The app could not verify the saved outcome in its journal file. "
                            f"Journal path: {PREDICTION_JOURNAL_PATH}"
                        )

        resolved = journal[journal["correct"].fillna("").astype(str).isin(["True", "False"])]
        if not resolved.empty:
            correct_flags = resolved["correct"].astype(str).str.lower().eq("true")
            overall_accuracy = 100.0 * float(correct_flags.mean())
            recent = resolved.tail(20)
            recent_flags = recent["correct"].astype(str).str.lower().eq("true")
            recent_accuracy = 100.0 * float(recent_flags.mean())
            m1, m2, m3 = st.columns(3)
            m1.metric("Resolved predictions", len(resolved))
            m2.metric("Overall accuracy", f"{overall_accuracy:.1f}%")
            m3.metric("Last 20 accuracy", f"{recent_accuracy:.1f}%", delta=f"{recent_accuracy - overall_accuracy:+.1f} pp")

            if len(recent) >= 10 and recent_accuracy <= overall_accuracy - 15:
                st.warning(
                    "Recent accuracy is at least 15 percentage points below the overall journal accuracy. "
                    "Treat this as a review flag, not proof of a market-regime change."
                )

            by_regime = resolved.copy()
            by_regime["is_correct"] = by_regime["correct"].astype(str).str.lower().eq("true")
            regime_summary = by_regime.groupby("regime", dropna=False).agg(
                predictions=("is_correct", "size"),
                accuracy_percent=("is_correct", lambda x: round(100.0 * float(x.mean()), 1))
            ).reset_index()
            st.write("**Accuracy by detected regime**")
            st.dataframe(regime_summary, use_container_width=True, hide_index=True)
            st.caption("Regime-level accuracy is descriptive until each regime has enough observations. Do not treat small samples as proof.")

        with st.expander("View prediction journal"):
            st.dataframe(journal, use_container_width=True, hide_index=True)
            st.download_button(
                "Download journal CSV",
                data=journal.to_csv(index=False).encode("utf-8"),
                file_name="maluz_prediction_journal.csv",
                mime="text/csv"
            )
    else:
        st.info("No predictions logged yet. Start logging consecutive screenshots to build a meaningful test set.")


# ============================================================
# STEP 14 — ACTUAL BUY / SELL SIGNAL ENGINE
# ============================================================

signal_result = None

# ------------------------------------------------------------
# ONLY RUN AFTER CANDLE DETECTION
# ------------------------------------------------------------

if (
    "sequence_analysis" in st.session_state
    and
    "candles" in st.session_state
):

    sequence = st.session_state[
        "sequence_analysis"
    ]

    # --------------------------------------------------------
    # RUN SIGNAL ENGINE
    # --------------------------------------------------------

    signal_result = generate_signal(
        sequence,
        setup_analysis
    )

    # --------------------------------------------------------
    # SIGNAL DISPLAY — TOP PANEL
    # --------------------------------------------------------

    signal_value = signal_result[
        "signal"
    ]

    with signal_placeholder.container():

        if signal_value == "BUY":

            st.success(
                "🟢 BUY"
            )

        elif signal_value == "SELL":

            st.error(
                "🔴 SELL"
            )

        else:

            st.warning(
                "⚪ NO SIGNAL"
            )

    # ========================================================
    # SIGNAL DETAILS — TOP PANEL
    # ========================================================

    with signal_details_placeholder.container():

        signal_col1, signal_col2, signal_col3 = st.columns(
            3
        )

        signal_col1.write(
            "**Trigger:** "
            f"`{signal_result['trigger']}`"
        )

        signal_col2.write(
            "**Latest Event:** "
            f"`{signal_result['event']}`"
        )

        event_age_display = (
            f"{signal_result['event_age']} candles"
            if signal_result["event_age"] is not None
            else "— candles"
        )

        signal_col3.write(
            "**Event Age:** "
            f"`{event_age_display}`"
        )

        # ====================================================
        # PATCH 21 — SIGNAL DECISION AUDIT
        # ====================================================

        with st.expander(
            "🔎 Signal decision audit"
        ):

            st.write(
                "**Decision:** "
                f"`{signal_result['decision']}`"
            )

            st.write(
                "**Setup Direction:** "
                f"`{signal_result['direction']}`"
            )

            st.write(
                "**Signal Path:** "
                f"`{signal_result['signal_path']}`"
            )

            st.write(
                "**Structural Confirmation:** "
                f"`{signal_result['structural_confirmation_status']}`"
            )

            st.write(
                "**Latest Structural Event:** "
                f"`{signal_result['event']}`"
            )

            st.write(
                "**Latest Event Age:** "
                f"`{signal_result['event_age']}` "
                "candles"
            )

            st.write(
                "**Confirming Event:** "
                f"`{signal_result['structural_confirming_event'] or 'NONE'}`"
            )

            confirming_age = (
                signal_result[
                    "structural_confirming_event_age"
                ]
            )

            st.write(
                "**Confirming Event Age:** "
                f"`{confirming_age}` "
                "candles"
                if confirming_age is not None
                else
                "**Confirming Event Age:** `UNKNOWN`"
            )

            st.write(
                "**Final Gate:** "
                f"`{'BLOCKED' if signal_result['final_gate_blocked'] else 'PASSED'}`"
            )

            if signal_result[
                "final_gate_blockers"
            ]:

                st.write(
                    "**Final Gate Blockers:**"
                )

                for gate_reason in signal_result[
                    "final_gate_blockers"
                ]:

                    st.write(
                        f"• {gate_reason}"
                    )

            st.write(
                "**Decision Reasons:**"
            )

            for reason in signal_result[
                "reasons"
            ]:

                st.write(
                    f"• {reason}"
                )

        # ====================================================
        # NEXT-CANDLE PREDICTION ENGINE
        # ====================================================
        # This is intentionally independent from the validated
        # BUY / SELL signal engine above.
        # ====================================================

        prediction_result = predict_next_candle(
            st.session_state.get("candles", []),
            sequence,
            setup_analysis
        )

        st.divider()
        st.subheader("🔮 Next Candle Prediction")

        prediction_value = prediction_result["prediction"]
        prediction_strength = prediction_result["strength"]

        pred_col1, pred_col2, pred_col3 = st.columns(3)

        if prediction_value == "UP":
            pred_col1.success("🟢 NEXT CANDLE: UP")
        elif prediction_value == "DOWN":
            pred_col1.error("🔴 NEXT CANDLE: DOWN")
        else:
            pred_col1.warning("⚪ NEXT CANDLE: UNKNOWN")

        pred_col2.metric(
            "Prediction Strength",
            f"{prediction_strength:.1f}/100"
        )

        pred_col3.metric(
            "Directional Score",
            f"{prediction_result['net_score']:+.1f}"
        )

        detail_col1, detail_col2, detail_col3 = st.columns(3)
        detail_col1.metric("Market Reliability", prediction_result.get("reliability", "UNKNOWN"))
        detail_col2.metric("Reversal Risk", prediction_result.get("reversal_risk", "UNKNOWN"))
        detail_col3.metric("Directional Evidence", prediction_result.get("directional_evidence", "UNKNOWN"))

        score_col1, score_col2 = st.columns(2)
        score_col1.metric(
            "Bullish Evidence",
            f"{prediction_result['bullish_score']:.1f}"
        )
        score_col2.metric(
            "Bearish Evidence",
            f"{prediction_result['bearish_score']:.1f}"
        )

        with st.expander("🔬 Prediction evidence", expanded=True):
            st.caption(
                "Prediction Strength is a conservative heuristic score, not a calibrated probability. "
                "It is capped at 78 until testing demonstrates that the score maps to real-world accuracy. "
                "The engine still chooses UP or DOWN when enough candles are available, but a direction is not a guarantee of an edge."
            )
            st.write(f"**Market regime:** {prediction_result.get('regime', 'UNKNOWN')}.")
            st.write(f"**Continuation score:** {prediction_result.get('continuation_score', 0):+.1f} | **Reversal pressure:** {prediction_result.get('reversal_score', 0):+.1f} | **Contradictions:** {prediction_result.get('contradiction_count', 0)}")
            st.write(f"**Reliability assessment:** {prediction_result.get('reliability', 'UNKNOWN')} ({prediction_result.get('reliability_score', 0):.1f}/100). This is a heuristic quality rating, not a probability of winning.")

            for reason in prediction_result["reasons"]:
                st.write(f"• {reason}")

            st.write("**Strongest evidence:**")
            for label, direction_label, score in prediction_result["evidence"]:
                icon = "🟢" if direction_label == "BULLISH" else "🔴"
                st.write(
                    f"{icon} **{label}:** {direction_label} ({score:.1f})"
                )

        # ====================================================
        # MARKET REGIME + OUTCOME TRACKING
        # ====================================================
        regime_result = detect_market_regime(
            st.session_state.get("candles", [])
        )
        st.subheader("📊 Market Regime Detection")
        regime_col1, regime_col2, regime_col3 = st.columns(3)
        regime_col1.metric("Detected Regime", regime_result["regime"])
        regime_col2.metric("Trend Efficiency", f"{regime_result['trend_efficiency']:.3f}")
        regime_col3.metric("Direction Flip Rate", f"{regime_result['direction_flip_rate']:.3f}")
        st.caption(
            regime_result["reason"] +
            f" Relative latest candle range: {regime_result['relative_latest_range']:.2f}x median."
        )

        # V3 HYBRID MARKET INTELLIGENCE: narrative + contradiction-aware decision.
        narrative_result = build_market_narrative(
            st.session_state.get("candles", []),
            sequence,
            setup_analysis,
            prediction_result,
            regime_result,
        )
        st.divider()
        st.subheader("🧠 V3 Market Intelligence — The Market Story")
        st.write(f"**Market phase:** {narrative_result['phase']}")
        st.write(f"**Market control:** {narrative_result['control']}")
        for narrative_line in narrative_result["narrative"]:
            st.write(f"• {narrative_line}")

        v3_col1, v3_col2, v3_col3 = st.columns(3)
        v3_col1.metric("V3 Decision", narrative_result["decision"])
        v3_col2.metric("Evidence Quality", narrative_result["confidence"])
        v3_col3.metric("Evidence Score", f"{narrative_result['confidence_score']:.1f}/100")
        if narrative_result["decision"] == "BUY":
            st.success("V3 directional preference: BUY")
        elif narrative_result["decision"] == "SELL":
            st.error("V3 directional preference: SELL")
        else:
            st.warning("V3 decision: NO TRADE — wait for clearer evidence")
        with st.expander("V3 evidence audit", expanded=True):
            for fact_label, fact_value in narrative_result["facts"]:
                st.write(f"**{fact_label}:** {fact_value}")
            if narrative_result["blockers"]:
                st.write("**Reasons to hesitate / decision blockers:**")
                for blocker in narrative_result["blockers"]:
                    st.write(f"• {blocker}")
            st.caption("V3 evidence score is a heuristic quality score, not a win probability. The narrative layer is deterministic and auditable; it does not use a language model or learn from outcomes yet.")

        render_prediction_testing_panel(
            prediction_result,
            regime_result,
            st.session_state.get("candles", [])
        )

        # ====================================================
        # TOP METRICS
        # ====================================================

        col1, col2, col3, col4 = st.columns(
            4
        )

        col1.metric(
            "Setup Direction",
            setup_analysis[
                "setup_direction"
            ]
        )

        col2.metric(
            "Structural Bias",
            setup_analysis[
                "structural_bias"
            ]
        )

        col3.metric(
            "Candle Alignment",
            setup_analysis[
                "candle_alignment"
            ]
        )

        col4.metric(
            "Confluence Score",
            f"{setup_analysis['confluence_score']:.1f}%"
        )

        st.divider()
        
    # ============================================================
    # BOTTOM OF PAGE — SETUP DIAGNOSTIC DETAILS
    # ============================================================
    
    st.divider()
    
    st.subheader(
        "Setup Diagnostic"
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
    
        st.write(
            "**Structure Status:** "
            f"`{setup_analysis['structure_status']}`"
        )
    
        st.write(
            "**Candle Strength:** "
            f"`{setup_analysis['candle_strength']}`"
        )
    
        st.write(
            "**Structural Event Alignment:** "
            f"`{setup_analysis['event_alignment']}`"
        )
    
    with col2:
    
        st.write(
            "**Rejection Status:** "
            f"`{setup_analysis['rejection_status']}`"
        )
    
        st.write(
            "**Current Candle:** "
            f"`{sequence.get('current_direction', 'UNKNOWN')}`"
        )
    
        st.write(
            "**Detection Confidence:** "
            f"`{sequence.get('current_confidence', 0):.1f}%`"
        )
    
    # ============================================================
    # CANDLE GEOMETRY DEBUG
    # ============================================================
    #
    # Diagnostic only.
    # This does NOT change any trading logic.
    #
    # It exposes the actual candle geometry being used by
    # the setup and entry-trigger logic.
    # ============================================================

    with st.expander(
        "Candle Geometry Debug",
        expanded=True
    ):

        st.write(
            "**Current Direction:**",
            sequence.get(
                "current_direction",
                "UNKNOWN"
            )
        )

        st.write(
            "**Body Percentage:**",
            sequence.get(
                "body_percentage",
                0
            )
        )

        st.write(
            "**Upper Wick Percentage:**",
            sequence.get(
                "upper_wick_percentage",
                0
            )
        )

        st.write(
            "**Lower Wick Percentage:**",
            sequence.get(
                "lower_wick_percentage",
                0
            )
        )

        st.write(
            "**Candle Strength:**",
            setup_analysis.get(
                "candle_strength",
                "UNKNOWN"
            )
        )

        st.write(
            "**Candle Alignment:**",
            setup_analysis.get(
                "candle_alignment",
                "UNKNOWN"
            )
        )

        st.write(
            "**Rejection Status:**",
            setup_analysis.get(
                "rejection_status",
                "UNKNOWN"
            )
        )
    # ============================================================
    # PRICE LOCATION
    # ============================================================
    
    st.divider()
    
    st.write(
        "**Price Location:** "
        f"`{price_location.get('location', 'UNKNOWN')}`"
    )
    
    location_col1, location_col2, location_col3 = st.columns(3)
    
    with location_col1:
    
        resistance = price_location.get(
            "nearest_resistance"
        )
    
        if resistance:
    
            st.write(
                "**Nearest Resistance (chart Y):** "
                f"`{resistance['y']:.1f}`"
            )
    
        else:
    
            st.write(
                "**Nearest Resistance:** `—`"
            )
    
    
    with location_col2:
    
        support = price_location.get(
            "nearest_support"
        )
    
        if support:
    
            st.write(
                "**Nearest Support (chart Y):** "
                f"`{support['y']:.1f}`"
            )
    
        else:
    
            st.write(
                "**Nearest Support:** `—`"
            )
    
    
    with location_col3:
    
        st.write(
            "**Location Quality:** "
            f"`{price_location.get('location_quality', 0):.1f}%`"
        )


    # ============================================================
    # PRICE LOCATION DEBUG
    # ============================================================

    with st.expander(
        "Price Location Debug",
        expanded=True
    ):

        st.write(
            "**Current Close Y:**",
            price_location.get(
                "current_price_y"
            )
        )

        st.write(
            "**Current High Y:**",
            price_location.get(
                "current_high_y"
            )
        )

        st.write(
            "**Current Low Y:**",
            price_location.get(
                "current_low_y"
            )
        )

        st.write(
            "**Previous Close Y:**",
            price_location.get(
                "previous_price_y"
            )
        )

        st.write(
            "**AT Threshold:**",
            price_location.get(
                "at_threshold"
            )
        )

        st.write(
            "**NEAR Threshold:**",
            price_location.get(
                "near_threshold"
            )
        )

        resistance_debug = price_location.get(
            "nearest_resistance"
        )

        support_debug = price_location.get(
            "nearest_support"
        )

        st.write(
            "**Resistance Y:**",
            (
                resistance_debug.get("y")
                if resistance_debug
                else None
            )
        )

        st.write(
            "**Resistance Source:**",
            (
                resistance_debug.get("source")
                if resistance_debug
                else None
            )
        )
        
        st.write(
            "**Support Y:**",
            (
                support_debug.get("y")
                if support_debug
                else None
            )
        )

        st.write(
            "**Touches Resistance:**",
            price_location.get(
                "current_candle_touches_resistance"
            )
        )

        st.write(
            "**Touches Support:**",
            price_location.get(
                "current_candle_touches_support"
            )
        )
        # ============================================================
        # PATCH 22 — BREAKOUT LOCATION DEBUG
        # ============================================================
        
        with st.expander(
            "Breakout / Entry Location Debug",
            expanded=True
        ):
        
            st.write(
                "**Breakout Status:**",
                breakout_location.get(
                    "breakout_status",
                    "UNKNOWN"
                )
            )
        
            st.write(
                "**Breakout Direction:**",
                breakout_location.get(
                    "breakout_direction",
                    "NONE"
                )
            )
        
            st.write(
                "**Breakout Level Y:**",
                breakout_location.get(
                    "breakout_level_y"
                )
            )
        
            st.write(
                "**Breakout Source:**",
                breakout_location.get(
                    "breakout_source"
                )
            )
        
            st.write(
                "**Breakout Distance:**",
                breakout_location.get(
                    "breakout_distance"
                )
            )
        
            st.write(
                "**Breakout Strength:**",
                breakout_location.get(
                    "breakout_strength",
                    "NONE"
                )
            )
        
            st.write(
                "**Breakout Quality:**",
                breakout_location.get(
                    "breakout_quality",
                    "INVALID"
                )
            )
            
            st.write(
                "**Entry Timing:**",
                breakout_location.get(
                    "entry_timing",
                    "UNKNOWN"
                )
            )
            
            st.write(
                "**Entry Timing Score:**",
                breakout_location.get(
                    "entry_timing_score",
                    0
                )
            )
            
            st.write(
                "**Entry Extension:**",
                f"{breakout_location.get(
                    'entry_extension_multiple',
                    0
                ):.2f}x median range"
            )
            
            st.write(
                "**Breakout Quality Score:**",
                breakout_location.get(
                    "breakout_quality_score",
                    0
                )
            )
            
            st.write(
                "**Breakout Candle Body:**",
                f"{breakout_location.get(
                    'breakout_candle_body_percentage',
                    0
                ):.1f}%"
            )
            
            st.write(
                "**Structural Level Valid:**",
                breakout_location.get(
                    "structural_level_valid",
                    False
                )
            )
            st.write(
                "**Raw Breakout Confirmed:**",
                breakout_location.get(
                    "breakout_confirmed",
                    False
                )
            )
            
            st.write(
                "**Structural Breakout Validated:**",
                breakout_location.get(
                    "structural_breakout_validated",
                    False
                )
            )
        
            st.write(
                "**Breakout Confirmation Mode:**",
                breakout_location.get(
                    "breakout_confirmation_mode",
                    "NONE"
                )
            )
            
            confirmation_explanation = (
                breakout_location.get(
                    "breakout_confirmation_explanation",
                    ""
                )
            )
            
            if confirmation_explanation:
            
                st.write(
                    f"• {confirmation_explanation}"
                )
            
            for reason in breakout_location.get(
                "breakout_reasons",
                []
            ):
        
                st.write(
                    f"• {reason}"
                )
    # ------------------------------------------------------------
    # PRICE LOCATION REASONS
    # ------------------------------------------------------------
    
    for reason in price_location.get(
        "reasons",
        []
    ):
    
        st.write(
            f"• {reason}"
        )
    
    # ============================================================
    # SETUP CLASSIFICATION
    # ============================================================

    st.subheader(
        "Setup Classification"
    )

    st.write(
        "**Classification:** "
        f"`{setup_analysis.get('setup_classification', 'UNKNOWN')}`"
    )

    st.write(
        "**Location Effect:** "
        f"`{setup_analysis.get('location_effect', 'UNKNOWN')}`"
    )

    for reason in setup_analysis.get(
        "classification_reasons",
        []
    ):

        st.write(
            f"• {reason}"
        )
    
    # ============================================================
    # ENTRY TRIGGER
    # ============================================================
    
    st.subheader(
        "Entry Trigger"
    )
    
    st.write(
        "**Trigger:** "
        f"`{setup_analysis.get('entry_trigger', 'NO TRIGGER')}`"
    )
    
    st.write(
        "**Trigger Quality:** "
        f"`{setup_analysis.get('trigger_quality', 'NONE')}`"
    )
    
    st.write(
        "**Trigger Score:** "
        f"`{setup_analysis.get('trigger_score', 0)}/100`"
    )
    
    for reason in setup_analysis.get(
        "trigger_reasons",
        []
    ):
    
        st.write(
            f"• {reason}"
        )
    
    # ============================================================
    # PATCH 16 — CONFIRMATION ENGINE
    # ============================================================
    
    st.subheader(
        "Confirmation Engine"
    )
    
    st.write(
        "**Confirmation Status:** "
        f"`{setup_analysis.get('confirmation_status', 'NO CONFIRMATION')}`"
    )
    
    st.write(
        "**Confirmation Quality:** "
        f"`{setup_analysis.get('confirmation_quality', 'NONE')}`"
    )
    
    st.write(
        "**Confirmation Score:** "
        f"`{setup_analysis.get('confirmation_score', 0)}/100`"
    )
    
    for reason in setup_analysis.get(
        "confirmation_reasons",
        []
    ):
    
        st.write(
            f"• {reason}"
        )

    # ============================================================
    # PATCH 17 — STRUCTURAL CONFIRMATION
    # ============================================================
    
    st.subheader(
        "Structural Confirmation"
    )
    
    st.write(
        "**Structural Confirmation Status:** "
        f"`{setup_analysis.get('structural_confirmation_status', 'WAIT — STRUCTURAL DATA INSUFFICIENT')}`"
    )
    
    st.write(
        "**Structural Confirmation Quality:** "
        f"`{setup_analysis.get('structural_confirmation_quality', 'NONE')}`"
    )
    
    st.write(
        "**Structural Confirmation Score:** "
        f"`{setup_analysis.get('structural_confirmation_score', 0)}/100`"
    )
    
    st.write(
        "**Reference Level Y:** "
        f"`{setup_analysis.get('structural_reference_level_y', '—')}`"
    )
    
    st.write(
        "**Reference Level Type:** "
        f"`{setup_analysis.get('structural_reference_level_type', 'NONE')}`"
    )
    
    st.write(
        "**Current Close Y:** "
        f"`{setup_analysis.get('structural_current_close_y', '—')}`"
    )
    
    st.write(
        "**Level Reclaimed:** "
        f"`{setup_analysis.get('structural_level_reclaimed', False)}`"
    )
    
    # ============================================================
    # PATCH 18 — STRUCTURAL EVENT AUDIT
    # ============================================================
    
    latest_structural_event = setup_analysis.get(
        "structural_latest_event"
    )
    
    latest_structural_event_age = setup_analysis.get(
        "structural_latest_event_age"
    )
    
    st.write(
        "**Latest Structural Event:** "
        f"`{latest_structural_event.get('event') if latest_structural_event else 'NONE'}`"
    )
    
    st.write(
        "**Latest Structural Event Age:** "
        f"`{latest_structural_event_age if latest_structural_event_age is not None else 'UNKNOWN'}"
        "`"
    )
    
    confirming_event = setup_analysis.get(
        "structural_confirming_event"
    )
    
    counter_event = setup_analysis.get(
        "structural_counter_event"
    )
    
    st.write(
        "**Counter-Directional Event:** "
        f"`{counter_event.get('event') if counter_event else 'NONE'}`"
    )
    
    st.write(
        "**Confirming Event:** "
        f"`{confirming_event.get('event') if confirming_event else 'NONE'}`"
    )
    
    for reason in setup_analysis.get(
        "structural_confirmation_reasons",
        []
    ):
    
        st.write(
            f"• {reason}"
        )

    # ============================================================
    # FINAL SETUP STATUS
    # ============================================================
    
    st.subheader(
        "Final Setup Status"
    )
    
    final_status = setup_analysis[
        "final_status"
    ]
    
    if final_status.startswith("VALID"):
    
        st.success(
            final_status
        )
    
    elif final_status.startswith("DEVELOPING"):
    
        st.warning(
            final_status
        )
    
    elif final_status.startswith("WAIT"):
    
        st.warning(
            final_status
        )
    
    else:
    
        st.info(
            final_status
        )
    
    
    # ============================================================
    # DIAGNOSTIC REASONING
    # ============================================================
    
    st.subheader(
        "Diagnostic Reasoning"
    )
    
    for reason in setup_analysis[
        "reasons"
    ]:
    
        st.write(
            f"• {reason}"
        )
    
    
    # ============================================================
    # IMPORTANT INTERPRETATION
    # ============================================================
    
    if (
        setup_analysis["candle_alignment"]
        ==
        "COUNTER-DIRECTIONAL"
    ):
    
        st.info(
            "The current candle is moving against the "
            "validated structural direction. This does NOT "
            "by itself invalidate the structure. A structural "
            "reversal requires a confirmed break of the "
            "protected structural level."
        )
        # ========================================================
        # INTERPRETATION GUIDE
        # ========================================================
        
        st.header(
            "🔟 How to Read the Scores"
        )
        
        st.markdown(
            """
        **Geometry Score**
        
        Measures whether the detected object has a
        plausible candle-like shape.
        
        **Colour Confidence**
        
        Measures how strongly the detected pixels support
        the assigned RED or GREEN classification.
        
        **Structure Score**
        
        Measures how well the candle fits the surrounding
        candle sequence in terms of size and spacing.
        
        **Final Confidence**
        
        Weighted combination of:
        
        - Geometry: 40%
        - Colour: 25%
        - Structure: 25%
        - Detection support: 10%
        
        **Spacing**
        
        - **Normal:** spacing is consistent with the local sequence.
        - **Suspicious Gap:** spacing is unusual but not strong enough
          to claim a missing candle.
        - **Possible Missing Candle:** a large gap is supported by
          normal neighbouring spacing.
        
        A "Possible Missing Candle" is still a hypothesis.
        It is NOT treated as an actual candle.
        """
        )
        
        # ========================================================
        # SIGNAL ENGINE NOTE
        # ========================================================
        
        st.caption(
            "BUY / SELL signals are generated only when the validated "
            "structural, candle, confidence and confluence gates agree."
        )
