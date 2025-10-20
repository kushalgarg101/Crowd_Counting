import streamlit as st
import requests
import io
from PIL import Image
import time
import os

# ---------- Configuration ----------
DEFAULT_ENDPOINT = os.getenv('DEFAULT_ENDPOINT', 'http://localhost:8000/upload/')
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
REQUEST_TIMEOUT = 60

st.set_page_config(page_title="Crowd Count Estimator", page_icon="𐦂", layout="centered")

# ---------- sidebar ----------
st.title("𐦂𖨆𐀪𖠋 Estimate Crowd Count !!!")
with st.sidebar:
    st.markdown("**How to use**:\n 1. Pick an image. \n 2. Click `Upload & Run`. \n 3. View + download result.")

def _bytes_to_human(n: int):
    for unit in ["bytes", "KB", "MB", "GB"]:
        if n < 1024.0 or unit == "GB":
            return f"{n:0.2f} {unit}"
        n /= 1024.0


def call_inference_api(endpoint: str, file_bytes: bytes, filename: str, content_type: str, api_key: str = "") -> requests.Response:
    """Send multipart/form-data POST to endpoint. Returns requests.Response."""
    files = {
        "file": (filename, io.BytesIO(file_bytes), content_type)
    }
    headers = {"Accept": "image/png"}
    resp = requests.post(endpoint, files=files, headers=headers, timeout=REQUEST_TIMEOUT)
    return resp

# ---------- upload ----------
uploaded = st.file_uploader("Choose an image file", type=["png", "jpg", "jpeg"], accept_multiple_files=False)

if uploaded:
    try:
        raw = uploaded.read()
    except Exception as e:
        st.error(f"Failed to read uploaded file: {e}")
        st.stop()

    size = len(raw)
    st.write(f"File: **{getattr(uploaded, 'name', 'unknown')}** — { _bytes_to_human(size) }")

    if size == 0:
        st.error("Empty file. Please choose a non-empty image.")
        st.stop()

    if size > MAX_UPLOAD_BYTES:
        st.error(f"File is too large. Max allowed: { _bytes_to_human(MAX_UPLOAD_BYTES) }")
        st.stop()

    try:
        preview = Image.open(io.BytesIO(raw))
        st.image(preview, caption="Preview", use_column_width=True)
    except Exception:
        st.warning("Couldn't generate image preview, but will still attempt upload.")

    # Upload button
    if st.button("Upload & Run Inference"):
        with st.spinner("Uploading and waiting for inference..."):
            start = time.time()
            try:
                content_type = getattr(uploaded, "type", "image/png") or "image/png"
                resp = call_inference_api(endpoint=DEFAULT_ENDPOINT, file_bytes=raw, filename=getattr(uploaded, "name", "image.png"), content_type=content_type)
                elapsed = time.time() - start
            except requests.exceptions.RequestException as e:
                st.error(f"Request failed: {e}")
                st.stop()

        st.markdown("---")
        st.write(f"HTTP status: **{resp.status_code}**")
        st.write(f"Elapsed: **{elapsed:0.2f}s**")

        if resp.status_code != 200:
            try:
                text = resp.text
                st.error(f"Server returned error: {text}")
            except Exception:
                st.error("Server returned a non-200 response and the body couldn't be read.")
            st.stop()

        try:
            out_bytes = resp.content
            out_buf = io.BytesIO(out_bytes)
            out_img = Image.open(out_buf)
            st.success("Received processed image from server")
            st.image(out_img, caption="Result", use_column_width=True)

            # download button
            st.download_button(
                label="Download result",
                data=out_bytes,
                file_name="result.png",
                mime="image/png"
            )

        except Exception as e:
            st.error(f"Failed to decode server response as an image: {e}")

else:
    pass