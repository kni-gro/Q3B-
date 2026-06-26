# app.py
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import librosa
import pickle
import gzip
import os
import pandas as pd

from utils import find_peaks, create_hashes, match_song

st.set_page_config(page_title="Zapp tain America", layout="wide")
st.title("🎵 Zapp tain America - Music Identifier")
st.markdown("### EE200 Course Project Q3B")

# ===================== LOAD DATABASE =====================
@st.cache_resource
def load_database():
    db_gz  = "song_database.pkl.gz"
    db_pkl = "song_database.pkl"

    if os.path.exists(db_gz):
        try:
            with gzip.open(db_gz, "rb") as f:
                db = pickle.load(f)
            return db, f"✅ Loaded {len(db)} songs from compressed database"
        except Exception as e:
            return {}, f"❌ GZ load failed: {e}"

    if os.path.exists(db_pkl):
        try:
            with open(db_pkl, "rb") as f:
                db = pickle.load(f)
            return db, f"✅ Loaded {len(db)} songs"
        except Exception as e:
            return {}, f"❌ PKL load failed: {e}"

    return {}, "❌ No database file found. Run build_database.py first."

# ---- Assign database HERE at module level ----
database, db_status_msg = load_database()

if "✅" in db_status_msg:
    st.sidebar.success(db_status_msg)
else:
    st.sidebar.error(db_status_msg)

if len(database) == 0:
    st.error(db_status_msg)
    st.info("👉 Run `python build_database.py` to generate the database, "
            "then place `song_database.pkl.gz` in the same folder as `app.py`.")
    st.stop()

# ===================== SINGLE CLIP MODE =====================
st.header("1. Single Clip Identification")

uploaded_file = st.file_uploader("Upload a short audio clip (wav or mp3)",
                                 type=["wav", "mp3"])

if uploaded_file is not None:
    y, sr = librosa.load(uploaded_file, sr=None)
    st.audio(uploaded_file, format="audio/mp3")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Spectrogram")
        f, t, Sxx = signal.spectrogram(y, fs=sr, nperseg=1024,
                                       noverlap=512, window='hann')
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-10),
                      shading='gouraud', cmap='viridis')
        ax.set_ylabel('Frequency [Hz]')
        ax.set_xlabel('Time [sec]')
        ax.set_title('Spectrogram')
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("Peak Constellation")
        peaks, Sxx_log = find_peaks(Sxx)
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        ax2.imshow(Sxx_log, aspect='auto', origin='lower', cmap='viridis',
                   extent=[t[0], t[-1], f[0], f[-1]])
        if peaks.sum() > 0:
            py, px = np.where(peaks)
            step = max(1, len(py) // 150)
            ax2.scatter(t[px[::step]], f[py[::step]],
                        color='red', s=8, alpha=0.8, label='Peaks')
            ax2.legend()
        ax2.set_ylabel('Frequency [Hz]')
        ax2.set_xlabel('Time [sec]')
        ax2.set_title('Peak Constellation')
        st.pyplot(fig2)
        plt.close(fig2)

    # Offset histogram
    st.subheader("Offset Histogram (match evidence)")
    f_q, t_q, Sxx_q = signal.spectrogram(y, fs=sr, nperseg=1024,
                                          noverlap=512, window='hann')
    peaks_q, _ = find_peaks(Sxx_q)

    from utils import create_hashes
    hashes_q = create_hashes(peaks_q, t_q, f_q)

    # Show histogram for best matching song
    with st.spinner("Matching song..."):
        predicted_song, score = match_song(y, sr, database)

    # Compute offsets for predicted song to plot histogram
    if predicted_song in database:
        song_hashes = database[predicted_song]
        offsets = [hq[2] - hs[2]
                   for hq in hashes_q for hs in song_hashes
                   if hq[0] == hs[0] and hq[1] == hs[1]]
        if offsets:
            fig3, ax3 = plt.subplots(figsize=(10, 3))
            ax3.hist(offsets, bins=60, color='steelblue', edgecolor='white')
            ax3.set_xlabel('Time offset (×0.01 s)')
            ax3.set_ylabel('Hash matches')
            ax3.set_title(f'Offset histogram — matched: {predicted_song}')
            st.pyplot(fig3)
            plt.close(fig3)

    st.success(f"🎵 Predicted Song: **{predicted_song}**")
    st.info(f"Match Score (peak offset count): {score}")

# ===================== BATCH MODE =====================
st.header("2. Batch Processing")

batch_files = st.file_uploader("Upload multiple audio files",
                               type=["wav", "mp3"],
                               accept_multiple_files=True,
                               key="batch")

if batch_files and st.button("🚀 Process All Files"):
    results = []
    progress_bar = st.progress(0)
    status_text  = st.empty()

    for i, file in enumerate(batch_files):
        status_text.text(f"Processing {file.name} ...")
        y, sr = librosa.load(file, sr=None)
        song_name, score = match_song(y, sr, database)
        # Strip extension from filename as per results.csv spec
        base_name = os.path.splitext(file.name)[0]
        results.append({"filename": base_name, "prediction": song_name})
        progress_bar.progress((i + 1) / len(batch_files))

    status_text.text("Done!")
    df  = pd.DataFrame(results)
    csv = df.to_csv(index=False)

    st.success("✅ Batch processing completed!")
    st.dataframe(df)
    st.download_button(
        label="📥 Download results.csv",
        data=csv,
        file_name="results.csv",
        mime="text/csv"
    )

st.sidebar.markdown("---")
st.sidebar.info("Q3B — Signals to Softwares | EE200")