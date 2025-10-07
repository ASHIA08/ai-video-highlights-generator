import streamlit as st
import os
import torch
import librosa
import numpy as np
from transformers import pipeline
import whisper
from moviepy.editor import VideoFileClip

st.set_page_config(page_title="AI Video Highlights Generator", layout="centered")

@st.cache_resource
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    whisper_model = whisper.load_model("tiny").to(device)
    sentiment_pipeline = pipeline("sentiment-analysis")
    emotion_pipeline = pipeline("text-classification", model="bhadresh-savani/distilbert-base-uncased-emotion")
    return whisper_model, sentiment_pipeline, emotion_pipeline, device

whisper_model, sentiment_pipeline, emotion_pipeline, device = load_models()

def detect_highlights(video_path, audio_path):
    result = whisper_model.transcribe(audio_path, fp16=False)
    segments = result["segments"]

    y, sr = librosa.load(audio_path)
    rms = librosa.feature.rms(y=y)[0]
    loudness_peaks = np.where(rms > np.mean(rms) + np.std(rms))[0]
    peak_times = librosa.frames_to_time(loudness_peaks, sr=sr)
    audio_intervals = []
    for t in peak_times:
        if audio_intervals and t - audio_intervals[-1][1] < 1.0:
            audio_intervals[-1] = (audio_intervals[-1][0], t + 1.0)
        else:
            audio_intervals.append((t, t + 1.0))

    excited_segments = []
    for seg in segments:
        text = seg['text']
        sentiment = sentiment_pipeline(text)[0]
        emotion = emotion_pipeline(text)[0]
        if (sentiment['label'] == 'POSITIVE' and sentiment['score'] > 0.7) or \
           emotion['label'] in ['joy', 'surprise', 'anger']:
            excited_segments.append((seg['start'], seg['end']))
    
    def intervals_overlap(a, b):
        return max(0, min(a[1], b[1]) - max(a[0], b[0])) > 0

    signals = [excited_segments, audio_intervals]
    highlight_timestamps = []
    for i in range(len(signals)):
        for interval in signals[i]:
            overlap_count = 1
            for j in range(len(signals)):
                if i != j:
                    if any(intervals_overlap(interval, other) for other in signals[j]):
                        overlap_count += 1
            if overlap_count >= 2:
                highlight_timestamps.append(interval)
    highlight_timestamps = sorted(set(highlight_timestamps))
    merged = []
    for interval in highlight_timestamps:
        if merged and interval[0] <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], interval[1]))
        else:
            merged.append(interval)
    highlight_timestamps = merged
    return highlight_timestamps

st.title("AI-Powered Video Highlights Generator")

uploaded_video = st.file_uploader("Upload your video (.mp4)", type="mp4")

if uploaded_video:
    temp_video_path = "temp_video.mp4"
    with open(temp_video_path, "wb") as f:
        f.write(uploaded_video.read())

    video = VideoFileClip(temp_video_path)
    temp_audio_path = "temp_audio.wav"
    video.audio.write_audiofile(temp_audio_path)

    st.info("Analyzing video for AI-powered highlights. This may take a while...")

    # Do NOT run highlight detection if files missing or deleted (after batch delete)
    if not os.path.exists(temp_video_path) or os.path.getsize(temp_video_path) == 0 or \
       not os.path.exists(temp_audio_path) or os.path.getsize(temp_audio_path) == 0:
        st.error("Video or audio file missing or empty. Please re-upload your video to analyze highlights again.")
        st.stop()
    else:
        highlight_timestamps = detect_highlights(temp_video_path, temp_audio_path)

        if highlight_timestamps:
            st.success(f"Found {len(highlight_timestamps)} highlight intervals:")
            highlight_details = [
                f"Highlight {idx+1}: {start:.2f}-{end:.2f}s (length: {end-start:.2f}s)" 
                for idx, (start, end) in enumerate(highlight_timestamps)
            ]
            if st.button("Select all highlights"):
                selected_indices = list(range(len(highlight_timestamps)))
            else:
                selected_indices = st.multiselect(
                    "Select highlights to export/download:",
                    options=list(range(len(highlight_timestamps))),
                    format_func=lambda idx: highlight_details[idx],
                    default=list(range(len(highlight_timestamps)))
                )

            name_map = {}
            for idx in selected_indices:
                default_name = f"highlight_{idx+1}.mp4"
                name_map[idx] = st.text_input(
                    f"Set file name for Highlight {idx+1}", value=default_name, key=f"name_{idx}"
                )

            output_paths = []
            progress_bar = st.progress(0)
            for c, idx in enumerate(selected_indices):
                start, end = highlight_timestamps[idx]
                st.info(f"Processing Highlight {idx+1} ({start:.2f}-{end:.2f}s)...")
                clip = video.subclip(start, end)
                clip_path = name_map.get(idx, f"highlight_{idx+1}.mp4")
                clip.write_videofile(clip_path, codec="libx264", audio_codec="aac", verbose=False, logger=None)
                output_paths.append(clip_path)
                st.video(clip_path)
                with open(clip_path, "rb") as f:
                    st.download_button(
                        label=f"Download Highlight {idx+1} ({start:.2f}-{end:.2f}s)",
                        data=f,
                        file_name=clip_path
                    )
                progress_bar.progress(int((c + 1) / len(selected_indices) * 100))
            progress_bar.empty()
            st.success("All selected highlights ready for download!")

            # Batch delete option with robust handling
            if st.button("Delete all highlight clips from server"):
                deleted_count = 0
                for p in output_paths:
                    try:
                        os.remove(p)
                        deleted_count += 1
                    except Exception:
                        pass
                st.success(f"{deleted_count} highlight files deleted.")
                st.info("You may need to re-upload your video to start analysis again.")
                st.stop()
        else:
            st.warning("No highlights detected by AI/ML.")
