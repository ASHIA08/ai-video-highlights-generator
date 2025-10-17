import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import streamlit as st
import whisper
from moviepy.editor import VideoFileClip

try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # type: ignore


st.set_page_config(page_title="AI Shorts Generator", layout="wide")


# ---------------------------- Utilities ----------------------------
@st.cache_resource(show_spinner=False)
def load_whisper_model():
    try:
        import torch  # local import to avoid hard dependency in environments without torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"
    # "base" gives better accuracy than tiny with modest cost
    model = whisper.load_model("base")
    if device == "cpu":
        return model  # fp16 not used on cpu
    return model


def parse_timestamp_to_seconds(text: str) -> Optional[float]:
    """Convert hh:mm:ss, mm:ss, or seconds.float into seconds."""
    text = text.strip()
    if not text:
        return None
    # Replace commas with dots if present
    text = text.replace(",", ".")
    # If already a float string
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return float(text)
    # hh:mm:ss or mm:ss
    if re.fullmatch(r"\d{1,2}:\d{1,2}:\d{2}", text):
        h, m, s = text.split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    if re.fullmatch(r"\d{1,2}:\d{2}", text):
        m, s = text.split(":")
        return int(m) * 60 + float(s)
    # Variant like m:ss.ms
    m = re.match(r"^(\d{1,2}):(\d{2})(?:\.(\d+))?$", text)
    if m:
        mm, ss, ms = m.groups()
        base = int(mm) * 60 + int(ss)
        if ms:
            base += float(f"0.{ms}")
        return base
    return None


def format_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def safe_filename(name: str) -> str:
    name = name.strip().replace(" ", "_")
    name = re.sub(r"[^A-Za-z0-9_\-\.]+", "", name)
    return name or "clip"


@dataclass
class HighlightSuggestion:
    start: float
    end: float
    title: str

    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@st.cache_resource(show_spinner=False)
def get_openai_client() -> Optional["OpenAI"]:
    if OpenAI is None:
        return None
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        return OpenAI(api_key=api_key)
    except Exception:
        return None


def extract_audio(video_path: str, audio_path: str) -> None:
    # Ensure file handles are closed promptly
    with VideoFileClip(video_path) as video:
        video.audio.write_audiofile(audio_path, verbose=False, logger=None)


def transcribe_audio(whisper_model, audio_path: str) -> Tuple[List[dict], str]:
    result = whisper_model.transcribe(audio_path, fp16=False, verbose=False)
    segments = result.get("segments", [])
    transcript_text = "\n".join(
        f"[{format_seconds(seg['start'])} - {format_seconds(seg['end'])}] {seg['text'].strip()}"  # type: ignore
        for seg in segments
        if isinstance(seg, dict) and "start" in seg and "end" in seg and "text" in seg
    )
    return segments, transcript_text


def suggest_with_llm(client: "OpenAI", transcript_text: str, max_chars: int = 9000) -> List[HighlightSuggestion]:
    trimmed = transcript_text[:max_chars]
    system = (
        "You are an expert video editor. Pick 3-5 short, powerful clips (15-60s) "
        "that make great YouTube Shorts. Return ONLY lines in the exact format: \n"
        "START - END | TITLE\n"
        "Where START/END are hh:mm:ss or mm:ss."
    )
    user = f"Transcript:\n{trimmed}"
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.7,
        )
        content = resp.choices[0].message.content or ""
    except Exception:
        return []

    suggestions: List[HighlightSuggestion] = []
    # Robust timestamp parsing
    pattern = re.compile(r"(\S+)\s*-\s*(\S+)\s*\|\s*(.+)")
    for line in content.splitlines():
        m = pattern.match(line.strip())
        if not m:
            continue
        raw_start, raw_end, title = m.groups()
        s = parse_timestamp_to_seconds(raw_start)
        e = parse_timestamp_to_seconds(raw_end)
        if s is None or e is None:
            continue
        if e - s < 1.0:
            continue
        suggestions.append(HighlightSuggestion(start=float(s), end=float(e), title=title.strip()))
    return suggestions


def suggest_with_heuristics(segments: List[dict], min_len: float, max_len: float) -> List[HighlightSuggestion]:
    # Simple heuristic: choose segments with longer text density and merge to fit 15-60s
    if not segments:
        return []

    # score = length of text / duration
    scored: List[Tuple[float, float, float, str]] = []  # (score, start, end, text)
    for seg in segments:
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        text = str(seg.get("text", ""))
        dur = max(0.01, end - start)
        score = min(1.0, len(text.strip()) / (dur * 10.0))  # crude density proxy
        scored.append((score, start, end, text))

    scored.sort(key=lambda x: x[0], reverse=True)

    suggestions: List[HighlightSuggestion] = []
    used: List[Tuple[float, float]] = []

    def overlaps(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
        return max(0, min(a[1], b[1]) - max(a[0], b[0])) > 0

    for _, start, end, text in scored:
        # expand window around seg to get within [min_len, max_len]
        center = (start + end) / 2.0
        s = max(0.0, center - min_len / 2)
        e = s + min(max_len, max(min_len, end - start))
        candidate = (s, e)
        if any(overlaps(candidate, u) for u in used):
            continue
        used.append(candidate)
        suggestions.append(HighlightSuggestion(start=s, end=e, title="Highlight"))
        if len(suggestions) >= 4:
            break
    return suggestions


def clamp_suggestions(suggestions: List[HighlightSuggestion], video_duration: float,
                      min_len: float = 15.0, max_len: float = 60.0) -> List[HighlightSuggestion]:
    clamped: List[HighlightSuggestion] = []
    for s in suggestions:
        start = max(0.0, min(float(s.start), max(0.0, video_duration - 1.0)))
        end = max(start + min_len, min(float(s.end), video_duration))
        # Ensure within max length
        if end - start > max_len:
            end = start + max_len
        title = s.title.strip() or "Highlight"
        clamped.append(HighlightSuggestion(start=start, end=end, title=title))
    return clamped


def generate_clip(video_path: str, out_path: str, start: float, end: float) -> None:
    # Open the source video inside a context manager to avoid leaked handles
    with VideoFileClip(video_path) as video:
        clip = video.subclip(max(0, start), max(0, end))
        clip.write_videofile(out_path, codec="libx264", audio_codec="aac", verbose=False, logger=None)


def init_state():
    if "temp_dir" not in st.session_state:
        st.session_state.temp_dir = tempfile.mkdtemp(prefix="ai_shorts_")
    if "video_path" not in st.session_state:
        st.session_state.video_path = None
    if "audio_path" not in st.session_state:
        st.session_state.audio_path = None
    if "segments" not in st.session_state:
        st.session_state.segments = []
    if "transcript_text" not in st.session_state:
        st.session_state.transcript_text = ""
    if "suggestions" not in st.session_state:
        st.session_state.suggestions = []  # List[HighlightSuggestion]
    if "clips" not in st.session_state:
        st.session_state.clips = []  # List[dict]
    if "regen_counter" not in st.session_state:
        st.session_state.regen_counter = 0


# ---------------------------- UI ----------------------------
st.title("🎬 AI Shorts Generator")
st.write("Upload a long video; AI will transcribe, find highlight moments, and auto-generate short clips.")

init_state()

col_left, col_right = st.columns([2, 1])

with col_left:
    uploaded = st.file_uploader("Upload MP4 video", type=["mp4"], accept_multiple_files=False)

    if uploaded is not None:
        # Clean previous session temp files when a new upload occurs
        if st.session_state.video_path:
            try:
                old_dir = os.path.dirname(st.session_state.video_path)
                if os.path.isdir(old_dir):
                    shutil.rmtree(old_dir, ignore_errors=True)
            except Exception:
                pass
        st.session_state.temp_dir = tempfile.mkdtemp(prefix="ai_shorts_")
        video_path = os.path.join(st.session_state.temp_dir, safe_filename(uploaded.name))
        with open(video_path, "wb") as f:
            f.write(uploaded.read())
        st.session_state.video_path = video_path
        st.session_state.audio_path = os.path.join(st.session_state.temp_dir, "audio.wav")
        st.session_state.segments = []
        st.session_state.transcript_text = ""
        st.session_state.suggestions = []
        st.session_state.clips = []

with col_left:
    if st.session_state.video_path:
        st.video(st.session_state.video_path)

with col_right:
    st.markdown("**Controls**")
    regen_all = st.button("🔄 Regenerate suggestions", help="Re-run AI to propose new highlights")
    clear_all = st.button("🗑️ Clear generated clips", help="Remove all generated clips from disk")

    if clear_all and st.session_state.clips:
        removed = 0
        for c in list(st.session_state.clips):
            try:
                if os.path.exists(c["path"]):
                    os.remove(c["path"])
                removed += 1
            except Exception:
                pass
        st.session_state.clips = []
        st.success(f"Removed {removed} clips from disk.")


if st.session_state.video_path:
    # 1) Extract audio and transcribe
    whisper_model = load_whisper_model()
    if not os.path.exists(st.session_state.audio_path):
        with st.spinner("🔊 Extracting audio..."):
            extract_audio(st.session_state.video_path, st.session_state.audio_path)

    if not st.session_state.segments:
        with st.spinner("🔍 Transcribing with Whisper (this may take a while)..."):
            segments, transcript_text = transcribe_audio(whisper_model, st.session_state.audio_path)
            st.session_state.segments = segments
            st.session_state.transcript_text = transcript_text

    # 2) Suggest highlights
    need_new_suggestions = (not st.session_state.suggestions) or regen_all
    if need_new_suggestions:
        st.session_state.regen_counter += 1
        suggestions: List[HighlightSuggestion] = []
        client = get_openai_client()
        if client is not None:
            with st.spinner("✨ Finding highlight-worthy moments with AI..."):
                suggestions = suggest_with_llm(client, st.session_state.transcript_text)
        if not suggestions:
            with st.spinner("✨ Using heuristics to propose highlights..."):
                suggestions = suggest_with_heuristics(st.session_state.segments, 15.0, 60.0)

        # Clamp and dedupe overlaps
        try:
            video = VideoFileClip(st.session_state.video_path)
            duration = float(video.duration)
        finally:
            try:
                video.close()
            except Exception:
                pass
        suggestions = clamp_suggestions(suggestions, duration)

        # Keep unique by time range
        uniq = []
        seen = set()
        for s in suggestions:
            key = (round(s.start, 2), round(s.end, 2))
            if key not in seen and s.duration() >= 5.0:
                seen.add(key)
                uniq.append(s)
        st.session_state.suggestions = uniq[:5]

    # 3) Auto-generate short clips for all suggestions if not yet created
    newly_created = 0
    for i, sug in enumerate(st.session_state.suggestions):
        out_name = safe_filename(f"{sug.title or 'Highlight'}_{i+1}.mp4")
        out_path = os.path.join(st.session_state.temp_dir, out_name)
        already = next((c for c in st.session_state.clips if c.get("idx") == i), None)
        if already and os.path.exists(already["path"]):
            continue
        with st.spinner(f"🎞️ Generating clip {i+1}: {format_seconds(sug.start)} - {format_seconds(sug.end)}"):
            try:
                generate_clip(st.session_state.video_path, out_path, sug.start, sug.end)
                st.session_state.clips.append({
                    "idx": i,
                    "path": out_path,
                    "title": sug.title,
                    "start": sug.start,
                    "end": sug.end,
                })
                newly_created += 1
            except Exception as e:
                st.warning(f"Skipping failed clip {i+1}: {e}")

    if newly_created:
        st.success(f"✅ Generated {newly_created} short clips!")

    # 4) Display and manage generated clips
    if st.session_state.clips:
        for clip in sorted(st.session_state.clips, key=lambda c: c["idx"]):
            i = clip["idx"]
            title = clip.get("title") or f"Short {i+1}"
            st.subheader(f"🎞️ {title}")
            st.caption(f"{format_seconds(clip['start'])} - {format_seconds(clip['end'])}  (≈ {int(clip['end']-clip['start'])}s)")
            st.video(clip["path"])

            cols = st.columns([3, 1, 1, 1])
            with cols[0]:
                new_name = st.text_input(
                    f"Rename Short {i+1}",
                    value=safe_filename(title),
                    key=f"name_{i}_{st.session_state.regen_counter}",
                )
            with cols[1]:
                # Download uses the current name as presented
                with open(clip["path"], "rb") as f:
                    st.download_button("⬇️ Download", f, file_name=f"{new_name}.mp4", mime="video/mp4", key=f"dl_{i}")

            with cols[2]:
                if st.button("🗑️ Delete", key=f"del_{i}"):
                    try:
                        if os.path.exists(clip["path"]):
                            os.remove(clip["path"])
                    except Exception:
                        pass
                    st.session_state.clips = [c for c in st.session_state.clips if c.get("idx") != i]
                    st.experimental_rerun()

            with cols[3]:
                if st.button("🔄 Regenerate", key=f"regen_{i}", help="Re-run AI and recreate all clips"):
                    st.session_state.suggestions = []
                    st.session_state.clips = []
                    st.experimental_rerun()

            # Apply rename on disk when different
            base_dir = os.path.dirname(clip["path"])
            desired_path = os.path.join(base_dir, f"{safe_filename(new_name)}.mp4")
            if desired_path != clip["path"] and st.button("Apply rename", key=f"apply_{i}"):
                try:
                    os.rename(clip["path"], desired_path)
                    clip["path"] = desired_path
                    clip["title"] = new_name
                    st.success("Renamed.")
                except Exception as e:
                    st.warning(f"Rename failed: {e}")

    # Cleanup button
    if st.button("♻️ Reset (clear session)"):
        try:
            if os.path.isdir(st.session_state.temp_dir):
                shutil.rmtree(st.session_state.temp_dir, ignore_errors=True)
        except Exception:
            pass
        for k in ["temp_dir", "video_path", "audio_path", "segments", "transcript_text", "suggestions", "clips", "regen_counter"]:
            if k in st.session_state:
                del st.session_state[k]
        st.experimental_rerun()

