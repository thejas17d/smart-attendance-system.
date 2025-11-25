import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path
import subprocess
import shlex
import os
import random
import pandas as pd

# -----------------------------
# CONFIG / PATHS
# -----------------------------
ROOT = Path(__file__).resolve().parents[1]      # Joannaproject
SRC_DIR = ROOT / "src"
DATASET = ROOT / "data" / "dataset"
DATA = ROOT / "data"
MODELS = ROOT / "models"
UNKNOWN_DIR = DATA / "unknown"

GROUP = DATA / "group.jpg"
RANDOM_GROUP = DATA / "random_group.jpg"
ATTEND = ROOT / "attendance.csv"

# Public URL for the avocado image
AVOCADO_IMG = "https://cdn-icons-png.flaticon.com/512/184/184558.png"

# -----------------------------
# Helper: run shell command
# -----------------------------
def run_cmd(cmd):
    """Run a shell command and return output"""
    try:
        # Using shell=True for Windows compatibility with simple commands
        proc = subprocess.run(cmd, capture_output=True, text=True, shell=True)
        return proc.returncode, proc.stdout, proc.stderr
    except Exception as e:
        return 1, "", str(e)

# -----------------------------
# UI & CSS
# -----------------------------
st.set_page_config(page_title="Smart Attendance UI", layout="wide", initial_sidebar_state="expanded")

APP_CSS = """
<style>
.card {
  background: rgba(255,255,255,0.05);
  border-radius: 12px;
  padding: 20px;
  margin-bottom: 20px;
  border: 1px solid rgba(255,255,255,0.1);
}
h1 { font-weight: 700 !important; }
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)

# -----------------------------
# Avocado Background
# -----------------------------
with st.sidebar:
    st.header("Controls")
    avocado_on = st.checkbox("Show floating avocados", value=True)
    sparkle_on = st.checkbox("Show sparkle trail", value=True)
    st.markdown("---")
    st.write("**Paths**")
    st.text(f"Dataset: {DATASET}")
    st.text(f"Models: {MODELS}")

if sparkle_on:
    # Inject JS for sparkle trail
    # We use window.parent to attach the event listener to the main Streamlit app window
    sparkle_js = """
    <script>
    (function() {
        const parentDoc = window.parent.document;
        
        // Create style for snowflakes
        if (!parentDoc.getElementById('snowflake-style')) {
            const style = parentDoc.createElement('style');
            style.id = 'snowflake-style';
            style.innerHTML = `
                .snowflake-trail {
                    position: fixed;
                    pointer-events: none;
                    z-index: 999999;
                    font-size: 20px;
                    animation: snowflake-anim 1s forwards;
                }
                @keyframes snowflake-anim {
                    0% { transform: translateY(0) rotate(0deg) scale(1); opacity: 1; }
                    100% { transform: translateY(20px) rotate(180deg) scale(0.5); opacity: 0; }
                }
            `;
            parentDoc.head.appendChild(style);
        }

        function createSnowflake(e) {
            const snowflake = parentDoc.createElement('div');
            snowflake.className = 'snowflake-trail';
            snowflake.innerText = '❄';
            snowflake.style.left = (e.clientX - 10) + 'px';
            snowflake.style.top = (e.clientY - 10) + 'px';
            
            // Random icy colors
            const colors = ['#FFFFFF', '#E0FFFF', '#B0E0E6', '#87CEFA'];
            snowflake.style.color = colors[Math.floor(Math.random() * colors.length)];
            snowflake.style.fontSize = (Math.random() * 10 + 10) + 'px'; // 10px to 20px
            
            parentDoc.body.appendChild(snowflake);
            
            setTimeout(() => {
                snowflake.remove();
            }, 1000);
        }

        parentDoc.addEventListener('mousemove', createSnowflake);
    })();
    </script>
    """
    components.html(sparkle_js, height=0, width=0)

if avocado_on:
    # CSS animation for floating avocados
    floating_html = f"""
<style>
@keyframes floaty {{
  0% {{ transform: translateY(100vh) rotate(0deg); opacity: 0; }}
  10% {{ opacity: 0.2; }}
  90% {{ opacity: 0.2; }}
  100% {{ transform: translateY(-10vh) rotate(360deg); opacity: 0; }}
}}
.avocado-bg {{
  position: fixed; top: 0; left: 0; width: 100%; height: 100%;
  pointer-events: none; z-index: 99999; overflow: hidden;
}}
.avocado {{
  position: absolute;
  font-size: 40px;
  opacity: 0.2;
  user-select: none;
  cursor: default;
}}
</style>
<div class="avocado-bg">
"""
    # Generate some random avocados in HTML
    for i in range(20):
        left = random.randint(0, 95)
        delay = random.uniform(0, 10)
        duration = random.uniform(10, 25)
        size = random.randint(15, 40)
        floating_html += f"""
<div class="avocado" style="left: {left}%; animation: floaty {duration}s linear {delay}s infinite; font-size: {size}px;">🥑</div>
"""
    floating_html += "</div>"
    st.markdown(floating_html, unsafe_allow_html=True)

# -----------------------------
# Main App Logic
# -----------------------------
st.title(" Smart Attendance System")

col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("1. Create Collage")
    if st.button("Create Collage"):
        script = SRC_DIR / "create_collage.py"
        cmd = f"python \"{script}\" --dataset \"{DATASET}\" --out \"{GROUP}\" --per_row 4 --thumb 450"
        st.code(cmd)
        rc, out, err = run_cmd(cmd)
        if rc == 0:
            st.success("Collage created!")
            if GROUP.exists():
                st.image(str(GROUP), use_container_width=True)
        else:
            st.error(f"Error: {err}")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("2. Train Model")
    if st.button("Train SVM"):
        script = SRC_DIR / "train.py"
        cmd = f"python \"{script}\" --dataset \"{DATASET}\" --model_dir \"{MODELS}\""
        st.code(cmd)
        with st.spinner("Training..."):
            rc, out, err = run_cmd(cmd)
        if rc == 0:
            st.success("Training completed!")
            st.text(out)
        else:
            st.error(f"Training failed: {err}")
            st.text(out)
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("3. Inference (Attendance)")
    
    threshold = st.slider("Confidence Threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.05)

    if st.button("Run Attendance on group.jpg"):
        if not GROUP.exists():
            st.error("group.jpg not found.")
        else:
            script = SRC_DIR / "infer.py"
            cmd = f"python \"{script}\" --photo \"{GROUP}\" --model_dir \"{MODELS}\" --out_csv \"{ATTEND}\" --threshold {threshold} --unknown_dir \"{UNKNOWN_DIR}\""
            st.code(cmd)
            with st.spinner("Running inference..."):
                rc, out, err = run_cmd(cmd)
            if rc == 0:
                st.success("Done!")
                st.text(out)
                if ATTEND.exists():
                    try:
                        df = pd.read_csv(ATTEND)
                        st.dataframe(df)
                    except Exception as e:
                        st.error(f"Could not read CSV: {e}")
            else:
                st.error(f"Error: {err}")
    
    if st.button("Run Attendance on Random Group"):
        if not RANDOM_GROUP.exists():
            st.error("random_group.jpg not found. Generate it first!")
        else:
            script = SRC_DIR / "infer.py"
            cmd = f"python \"{script}\" --photo \"{RANDOM_GROUP}\" --model_dir \"{MODELS}\" --out_csv \"{ATTEND}\" --threshold {threshold} --unknown_dir \"{UNKNOWN_DIR}\""
            st.code(cmd)
            with st.spinner("Running inference on random group..."):
                rc, out, err = run_cmd(cmd)
            if rc == 0:
                st.success("Done!")
                st.text(out)
                if ATTEND.exists():
                    try:
                        df = pd.read_csv(ATTEND)
                        st.dataframe(df)
                    except Exception as e:
                        st.error(f"Could not read CSV: {e}")
            else:
                st.error(f"Error: {err}")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("4. Random Group Generator")
    if st.button("Generate Random Group"):
        script = SRC_DIR / "random_group_generator.py"
        cmd = f"python \"{script}\" --dataset \"{DATASET}\" --out \"{RANDOM_GROUP}\""
        st.code(cmd)
        rc, out, err = run_cmd(cmd)
        if rc == 0:
            st.success("Generated!")
            if RANDOM_GROUP.exists():
                st.image(str(RANDOM_GROUP), use_container_width=True)
        else:
            st.error(f"Error: {err}")
    st.markdown('</div>', unsafe_allow_html=True)
