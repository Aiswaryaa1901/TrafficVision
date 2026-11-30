"""Component for interactive video selection, live playback, YOLO detection, and tracking."""

import os
import tempfile
import time
from pathlib import Path
from typing import Optional, Callable

import cv2
import streamlit as st

from dashboard.config import DEFAULT_VIDEO_PATH, THEME
from dashboard.utils.adapters import VideoStreamProcessor


def render_video_monitor(
    on_telemetry_update: Optional[Callable[[dict], None]] = None,
):
    """Render the video control bar, live video stream frame, and runtime controls."""
    st.markdown(
        f"""
        <div style="background-color: {THEME['card_bg']}; padding: 18px 20px; border-radius: 12px;
                    border: 1px solid {THEME['card_border']}; margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <h3 style="color: {THEME['text_main']}; margin: 0; font-size: 18px; font-weight: 700;">
                    📹 Live Video Surveillance & Tracking-Based Counting
                </h3>
                <span style="font-size: 13px; color: {THEME['accent_cyan']}; background: #0E2A3A; padding: 4px 12px; border-radius: 20px; border: 1px solid #0891B2;">
                    YOLO11n + Persistent Track Counter
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1. Video Source Selection
    source_choice = st.radio(
        "Select Video Input:",
        ["Default Sample Video (sample_data/Traffic1.mp4)", "Upload Custom Video"],
        horizontal=True,
        key="video_source_radio",
    )

    target_video_path = None
    if source_choice == "Default Sample Video (sample_data/Traffic1.mp4)":
        if DEFAULT_VIDEO_PATH.is_file():
            target_video_path = str(DEFAULT_VIDEO_PATH)
            st.caption(f"📁 Using local sample video: `{target_video_path}`")
        else:
            st.error(f"Default video not found at: {DEFAULT_VIDEO_PATH}")
    else:
        uploaded_file = st.file_uploader(
            "Upload Traffic Video (H.264 MP4 / AVI)",
            type=["mp4", "avi", "mov", "mkv"],
            key="custom_video_uploader",
        )
        if uploaded_file is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}")
            tfile.write(uploaded_file.read())
            tfile.flush()
            target_video_path = tfile.name
            st.success(f"Uploaded video ready: `{uploaded_file.name}`")

    # 2. Controls & Performance Settings
    c_ctrl1, c_ctrl2, c_ctrl3, c_ctrl4 = st.columns([1, 1, 1, 2])

    with c_ctrl1:
        start_btn = st.button("▶️ Start Live Stream", use_container_width=True, type="primary")
    with c_ctrl2:
        stop_btn = st.button("⏹️ Stop Stream", use_container_width=True)
    with c_ctrl3:
        frame_skip = st.selectbox(
            "Inference Interval",
            [1, 2, 3],
            index=1,
            help="Process YOLO every N frames for smooth playback speed on CPU",
        )
    with c_ctrl4:
        max_run_frames = st.slider(
            "Frames to Process",
            min_value=50,
            max_value=1500,
            value=400,
            step=50,
            help="Set processing target (e.g. 400 frames for diagnostic validation)",
        )

    # Session State Tracking
    if "stream_running" not in st.session_state:
        st.session_state.stream_running = False

    if start_btn:
        st.session_state.stream_running = True
    if stop_btn:
        st.session_state.stream_running = False

    # 3. Video Viewport & Telemetry Placeholders
    video_placeholder = st.empty()
    status_bar = st.empty()
    debug_container = st.empty()

    if not st.session_state.stream_running:
        if target_video_path and Path(target_video_path).is_file():
            cap_preview = cv2.VideoCapture(target_video_path)
            ret_p, frame_p = cap_preview.read()
            cap_preview.release()
            if ret_p and frame_p is not None:
                frame_p_rgb = cv2.cvtColor(frame_p, cv2.COLOR_BGR2RGB)
                video_placeholder.image(
                    frame_p_rgb,
                    caption="Traffic Camera Feed - Ready. Press 'Start Live Stream' to begin.",
                    use_container_width=True,
                )
            else:
                video_placeholder.info("Video ready to process. Press 'Start Live Stream'.")
        else:
            video_placeholder.info("Please select or upload a video file above.")
        return

    # 4. Stream Loop Execution
    if not target_video_path or not Path(target_video_path).is_file():
        st.error("No valid video selected to play.")
        st.session_state.stream_running = False
        return

    processor = VideoStreamProcessor(
        video_path=target_video_path,
        conf_threshold=0.35,
        iou_threshold=0.45,
        process_every_n_frames=frame_skip,
    )

    try:
        info = processor.open()
        frame_id = 0
        detections = []
        tracked = []
        fps_meter_start = time.time()
        fps_counter = 0
        current_fps = info["fps"]

        while st.session_state.stream_running and frame_id < max_run_frames:
            ret, frame = processor.cap.read()
            if not ret or frame is None:
                status_bar.success("✅ End of video stream reached.")
                break

            frame_id += 1
            fps_counter += 1

            if time.time() - fps_meter_start >= 0.5:
                current_fps = fps_counter / (time.time() - fps_meter_start)
                fps_counter = 0
                fps_meter_start = time.time()

            annotated_rgb, detections, tracked, telemetry = processor.process_frame(
                frame_id, frame, detections, tracked
            )

            telemetry["measured_fps"] = round(current_fps, 1)

            video_placeholder.image(
                annotated_rgb,
                caption=f"Camera 01 (Highway) | Frame: {frame_id}/{min(max_run_frames, info['total_frames'])} | {current_fps:.1f} FPS",
                use_container_width=True,
            )

            if on_telemetry_update:
                on_telemetry_update(telemetry)

            # Live Status Strip
            status_bar.markdown(
                f"""
                <div style="background-color: {THEME['card_bg']}; padding: 10px 18px; border-radius: 8px;
                            border: 1px solid {THEME['card_border']}; font-size: 13px; color: {THEME['text_muted']};">
                    🟢 <b>STREAMING ACTIVE</b> &nbsp;|&nbsp; Frame: <b>{frame_id}/{max_run_frames}</b> &nbsp;|&nbsp;
                    Speed: <b>{current_fps:.1f} FPS</b> &nbsp;|&nbsp;
                    <b>Current Visible</b>: <b style="color:{THEME['accent_cyan']}">{telemetry['current_vehicles_count']}</b> &nbsp;|&nbsp;
                    <b>Cumulative Unique</b>: <b style="color:{THEME['text_main']}">{telemetry['cumulative_unique_count']}</b>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Feature 5 Debugging Display (Real-time telemetry diagnostic)
            debug_container.markdown(
                f"""
                <div style="background-color: #0E1626; padding: 12px 18px; border-radius: 8px; border: 1px solid #1E293B; margin-top: 10px; font-size: 12px;">
                    <div style="color: {THEME['accent_cyan']}; font-weight: 700; margin-bottom: 4px;">🛠️ REAL-TIME TELEMETRY DIAGNOSTIC</div>
                    <div style="color: {THEME['text_muted']};">
                        • <b>Raw YOLO Detections in Frame</b>: {telemetry['raw_detections_count']} &nbsp;|&nbsp;
                        • <b>Active Tracking IDs</b>: {telemetry['active_tracking_ids']} &nbsp;|&nbsp;
                        • <b>Current Vehicles</b>: {telemetry['current_vehicles_count']} &nbsp;|&nbsp;
                        • <b>Cumulative Unique IDs</b>: {telemetry['cumulative_unique_count']}<br>
                        • <b>Current In-Frame Categories</b>: {telemetry['current_categories']}<br>
                        • <b>Cumulative Unique Categories</b>: {telemetry['cumulative_categories']}<br>
                        • <b>Current Lane Distribution</b>: {telemetry['current_lane_counts']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            time.sleep(0.01)

    except Exception as exc:
        st.error(f"Error during video processing: {exc}")
    finally:
        processor.close()
        st.session_state.stream_running = False
