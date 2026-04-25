import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode
import av
import cv2
import pandas as pd
from ultralytics import YOLO
from datetime import datetime
import ocr_utils as ocr

st.set_page_config(page_title="KnightSight Omnidirectional", layout="wide")
st.title("🛡️ KnightSight: Intelligent Multi-Vehicle ANPR")

@st.cache_resource
def load_yolo():
    # v8n is fast and contains 80 classes including cars/bikes
    return YOLO("yolov8n.pt") 

model = load_yolo()

if "logs" not in st.session_state: st.session_state.logs = []
if "last_v_crop" not in st.session_state: st.session_state.last_v_crop = None
if "plate_out" not in st.session_state: st.session_state.plate_out = "READY"

def video_frame_callback(frame):
    img = frame.to_ndarray(format="bgr24")
    
    # 🔍 DETECT: Classes 2:car, 3:motorcycle, 5:bus, 7:truck
    results = model(img, conf=0.30, classes=[2, 3, 5, 7], verbose=False)[0]
    
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls_id = int(box.cls[0])
        # This line fetches the actual name (e.g., 'car') instead of just 'VEHICLE'
        v_type = model.names[cls_id].upper() 
        conf = float(box.conf[0])
        
        # UI: Draw bold boxes with the SPECIFIC type
        color = (0, 255, 127) # Cyber Green
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        cv2.putText(img, f"{v_type} ({conf:.2f})", (x1, y1-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # CROP: Save the vehicle for OCR processing
        st.session_state.last_v_crop = img[y1:y2, x1:x2]

    return av.VideoFrame.from_ndarray(img, format="bgr24")

# UI Layout
c1, c2 = st.columns([2, 1])

with c1:
    webrtc_streamer(
        key="omni-anpr",
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=video_frame_callback,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

with c2:
    st.subheader("🛠️ Recognition Control")
    
    # Visual indicator of detection
    if st.session_state.last_v_crop is not None:
        st.success("🎯 Vehicle Locked")
    else:
        st.info("🔭 Scanning for Targets...")

    if st.button("🔍 SCAN PLATE (ANY ANGLE)", use_container_width=True):
        if st.session_state.last_v_crop is not None:
            with st.spinner("Analyzing Perspective..."):
                text, conf = ocr.get_ocr_result(st.session_state.last_v_crop)
                st.session_state.plate_out = text
                st.session_state.logs.append({
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Number": text,
                    "Conf": f"{conf:.2f}"
                })
        else:
            st.error("No vehicle detected!")

    # Plate Display Card
    st.markdown(f"""
        <div style="background-color:#000; padding:25px; border-radius:12px; border: 2px solid #00FFAA; text-align:center;">
            <p style="color:#888; font-size:12px; margin-bottom:5px;">DETECTION LOG</p>
            <h1 style="color:#00FFAA; font-family:monospace; font-size:40px; margin:0;">{st.session_state.plate_out}</h1>
        </div>
    """, unsafe_allow_html=True)

    if st.session_state.logs:
        st.write("---")
        st.dataframe(pd.DataFrame(st.session_state.logs).iloc[::-1], use_container_width=True)