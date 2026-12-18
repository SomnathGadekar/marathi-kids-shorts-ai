import datetime
import hashlib
import json
import os
import re
import wave
from diffusers import AutoPipelineForText2Image, DPMSolverMultistepScheduler
import google.generativeai as genai
from moviepy.editor import (
    AudioFileClip,
    CompositeVideoClip,
    ImageClip,
    VideoClip,
    concatenate_videoclips,
)
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import streamlit as st
import torch

if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS

# --- 1. PAGE SETUP ---
st.set_page_config(
    page_title="Marathi Kids Shorts 3D AI", page_icon="🎬", layout="centered"
)
st.title("🎬 लहान मुलांसाठी 3D बोधकथा कार्टून मेकर")
st.write("१००% मोफत — एकच रेकॉर्डिंग, आपोआप कट होणारी शांतता आणि दररोज नवीन 3D लूक!")

# --- 2. DAILY VARIETY PRESETS ---
DAILY_3D_LOOKS = [
    (
        "Morning Golden Village",
        "feature-film 3D CGI kids animation, warm golden morning sunlight, lush green Indian countryside, soft subsurface skin and fur shading, crisp global illumination, shallow depth of field, ultra-clean 3D render",
    ),
    (
        "Vibrant Tropical Forest",
        "high-budget 3D animated movie frame, bright emerald jungle with colorful flowers and sparkling water, soft bounce lighting, detailed fur and feather textures, expressive glossy 3D eyes, crystal-clear render",
    ),
    (
        "Sunny Riverbank Adventure",
        "modern 3D CGI family film animation, bright turquoise sky, shimmering clear river reflections, smooth rounded 3D character modeling, rich tactile textures, cheerful vivid colors, sharp focus",
    ),
    (
        "Cozy Sunset Courtyard",
        "cinematic 3D animated short film style, warm amber and peach sunset rim lighting, charming courtyard and banyan trees, finely sculpted 3D characters, natural soft shadows, clean detailed textures",
    ),
    (
        "Fresh Monsoon Garden",
        "feature-quality 3D CGI animation after light rain, glistening leaves and tiny water droplets, bright sky clearing with rainbow glow, expressive adorable 3D characters, crisp studio lighting",
    ),
]

today = datetime.date.today()
day_index = today.toordinal() % len(DAILY_3D_LOOKS)
look_names = [item[0] for item in DAILY_3D_LOOKS]

# --- 3. SIDEBAR SETTINGS ---
st.sidebar.header("⚙️ सेटिंग्ज")
gemini_api_key = st.sidebar.text_input(
    "तुमची Gemini API Key टाका", type="password"
)
gemini_model_name = st.sidebar.text_input(
    "Gemini मॉडेल नाव",
    value="gemini-3.5-flash-lite",
)

selected_look_name = st.sidebar.selectbox(
    "आजची 3D थीम (दररोज आपोआप बदलते):",
    look_names,
    index=day_index,
)
art_style = dict(DAILY_3D_LOOKS)[selected_look_name]

auto_daily_seed = st.sidebar.checkbox(
    "दररोज आणि प्रत्येक नवीन गोष्टीसाठी नवीन लूक ठेवा",
    value=True,
)
manual_seed = st.sidebar.number_input(
    "मॅन्युअल सीड (वरील पर्याय बंद असल्यास)",
    min_value=1,
    max_value=999999,
    value=4242,
)
keep_pause_sec = st.sidebar.slider(
    "ओळींमधील श्वासाचा छोटा गॅप (सेकंद)",
    min_value=0.05,
    max_value=0.35,
    value=0.12,
    step=0.01,
)


def compute_story_seed(lines_list):
    if not auto_daily_seed:
        return int(manual_seed)
    key = f"{today.isoformat()}|{'|'.join(lines_list)}".encode("utf-8")
    return (int(hashlib.sha256(key).hexdigest()[:8], 16) % 900000) + 1000


# --- 4. LOAD MODEL ---
@st.cache_resource
def load_cartoon_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = AutoPipelineForText2Image.from_pretrained(
        "Lykon/dreamshaper-xl-v2-turbo",
        torch_dtype=dtype,
        variant="fp16" if device == "cuda" else None,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        use_karras_sigmas=True,
        algorithm_type="sde-dpmsolver++",
    )
    pipe.enable_attention_slicing()
    pipe = pipe.to(device)
    return pipe, device


# --- HELPER 1: REMOVE ALL SILENCE GAPS + SPLIT BY LINES ---
def compress_and_split_full_audio(
    input_wav,
    output_wav,
    story_lines,
    min_silence_sec=0.32,
    keep_gap_sec=0.12,
):
    n_lines = len(story_lines)
    with wave.open(input_wav, "rb") as wf:
        fps = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw_frames = wf.readframes(wf.getnframes())

    if sampwidth != 2 or fps <= 0 or len(raw_frames) == 0:
        with open(input_wav, "rb") as src, open(output_wav, "wb") as dst:
            dst.write(src.read())
        clip = AudioFileClip(output_wav)
        total = max(clip.duration, 0.8 * max(n_lines, 1))
        clip.close()
        return [total / max(n_lines, 1)] * max(n_lines, 1)

    pcm = np.frombuffer(raw_frames, dtype=np.int16)
    samples = pcm.reshape(-1, n_channels) if n_channels > 1 else pcm[:, None]
    mono = np.max(np.abs(samples.astype(np.float32) / 32768.0), axis=1)

    win = max(int(fps * 0.03), 1)
    n_wins = len(mono) // win
    if n_wins == 0:
        with open(input_wav, "rb") as src, open(output_wav, "wb") as dst:
            dst.write(src.read())
        clip = AudioFileClip(output_wav)
        total = max(clip.duration, 0.8)
        clip.close()
        return [total / max(n_lines, 1)] * max(n_lines, 1)

    env = np.max(mono[: n_wins * win].reshape(n_wins, win), axis=1)
    max_env = float(np.max(env))
    thresh = max(max_env * 0.045, 0.015) if max_env > 0 else 0.015
    voiced = env > thresh

    speech_runs = []
    start = None
    for idx, is_voice in enumerate(voiced):
        if is_voice and start is None:
            start = idx
        elif not is_voice and start is not None:
            speech_runs.append((start * win, idx * win))
            start = None
    if start is not None:
        speech_runs.append((start * win, len(samples)))

    if not speech_runs:
        speech_runs = [(0, len(samples))]

    min_sil_samples = int(min_silence_sec * fps)
    merged = [list(speech_runs[0])]
    for s_idx, e_idx in speech_runs[1:]:
        if s_idx - merged[-1][1] < min_sil_samples:
            merged[-1][1] = e_idx
        else:
            merged.append([s_idx, e_idx])

    half_gap = max(int((keep_gap_sec / 2.0) * fps), 1)
    fade_len = min(int(0.012 * fps), half_gap)
    out_chunks = []
    pause_positions_sec = []
    out_sample_count = 0

    for idx, (s_idx, e_idx) in enumerate(merged):
        pad_l = (
            min(half_gap, s_idx)
            if idx == 0
            else min(half_gap, s_idx - merged[idx - 1][1])
        )
        pad_r = (
            min(half_gap, len(samples) - e_idx)
            if idx == len(merged) - 1
            else min(half_gap, merged[idx + 1][0] - e_idx)
        )
        chunk = samples[s_idx - pad_l : e_idx + pad_r].astype(np.float32).copy()

        if fade_len > 1 and len(chunk) > fade_len * 2:
            ramp_in = np.linspace(0.0, 1.0, fade_len)[:, None]
            ramp_out = np.linspace(1.0, 0.0, fade_len)[:, None]
            chunk[:fade_len] *= ramp_in
            chunk[-fade_len:] *= ramp_out

        out_chunks.append(np.clip(chunk, -32768, 32767).astype(np.int16))
        out_sample_count += len(chunk)
        if idx < len(merged) - 1:
            pause_positions_sec.append(out_sample_count / float(fps))

    tight_audio = np.concatenate(out_chunks, axis=0)
    with wave.open(output_wav, "wb") as out_wf:
        out_wf.setnchannels(n_channels)
        out_wf.setsampwidth(2)
        out_wf.setframerate(fps)
        out_wf.writeframes(tight_audio.tobytes())

    total_duration = max(len(tight_audio) / float(fps), 0.8)
    if n_lines <= 1:
        return [total_duration]

    char_counts = [max(len(line), 1) for line in story_lines]
    total_chars = sum(char_counts)
    ideal_cuts = []
    acc = 0
    for c in char_counts[:-1]:
        acc += c
        ideal_cuts.append(total_duration * (acc / total_chars))

    used = []
    for target in ideal_cuts:
        candidates = [
            p
            for p in pause_positions_sec
            if abs(p - target) <= max(1.6, total_duration / (n_lines * 1.4))
            and (not used or p > used[-1] + 0.4)
        ]
        if candidates:
            best = min(candidates, key=lambda p: abs(p - target))
            used.append(best)
        else:
            fallback = max(target, (used[-1] + 0.4) if used else 0.4)
            used.append(min(fallback, total_duration - 0.4))

    bounds = [0.0] + used + [total_duration]
    return [max(bounds[k + 1] - bounds[k], 0.6) for k in range(n_lines)]


# --- HELPER 2: SMOOTH 3D CAMERA MOTION ---
def make_3d_camera_clip(image_path, duration, scene_index, out_w=1080, out_h=1920):
    base_img = Image.open(image_path).convert("RGB")
    work_w, work_h = int(out_w * 1.18), int(out_h * 1.18)
    base_img = base_img.resize((work_w, work_h), Image.Resampling.LANCZOS)
    mode = scene_index % 4

    def make_frame(t):
        progress = min(max(t / max(duration, 0.1), 0.0), 1.0)
        ease = progress * progress * (3.0 - 2.0 * progress)

        if mode == 0:
            scale = 1.0 + 0.12 * ease
            pan_x, pan_y = 0.0, -0.02 * ease
        elif mode == 1:
            scale = 1.12 - 0.10 * ease
            pan_x, pan_y = -0.025 + 0.05 * ease, 0.0
        elif mode == 2:
            scale = 1.03 + 0.09 * ease
            pan_x, pan_y = 0.025 - 0.05 * ease, -0.015 * ease
        else:
            scale = 1.08 - 0.06 * ease
            pan_x, pan_y = 0.015 * ease, 0.02 - 0.04 * ease

        crop_w = int(work_w / scale)
        crop_h = int(work_h / scale)
        max_dx = work_w - crop_w
        max_dy = work_h - crop_h

        left = int(max(0, min(max_dx, (max_dx / 2) + pan_x * work_w)))
        top = int(max(0, min(max_dy, (max_dy / 2) + pan_y * work_h)))

        cropped = base_img.crop((left, top, left + crop_w, top + crop_h))
        resized = cropped.resize((out_w, out_h), Image.Resampling.LANCZOS)
        return np.array(resized)

    return VideoClip(make_frame, duration=duration)


# --- HELPER 3: MARATHI SUBTITLES ---
def create_marathi_subtitle_image(text, output_path, width=1080, height=1920):
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    font_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "NotoSansDevanagari-Bold.ttf"
    )
    if os.path.exists(font_path):
        font = ImageFont.truetype(font_path, 54)
    elif os.path.exists("NotoSansDevanagari-Bold.ttf"):
        font = ImageFont.truetype("NotoSansDevanagari-Bold.ttf", 54)
    else:
        raise FileNotFoundError(
            "NotoSansDevanagari-Bold.ttf ही फॉन्ट फाईल app.py च्या फोल्डरमध्ये सापडली नाही."
        )

    words = text.split()
    lines = []
    current_line = ""
    for word in words:
        test_line = f"{current_line} {word}".strip()
        bbox = draw.textbbox((0, 0), test_line, font=font)
        if (bbox[2] - bbox[0]) <= 880:
            current_line = test_line
        else:
            if current_line:
                lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)

    line_height = 75
    total_text_height = len(lines) * line_height
    box_padding = 30
    box_top = 1400
    box_bottom = box_top + total_text_height + (box_padding * 2)

    draw.rounded_rectangle(
        [(60, box_top), (width - 60, box_bottom)],
        radius=25,
        fill=(0, 0, 0, 180),
    )

    y = box_top + box_padding
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        text_w = bbox[2] - bbox[0]
        x = (width - text_w) // 2
        draw.text(
            (x, y),
            line,
            font=font,
            fill=(255, 235, 59, 255),
            stroke_width=3,
            stroke_fill=(0, 0, 0, 255),
        )
        y += line_height

    img.save(output_path)


def parse_storyboard(raw_text, expected_len, fallback_style):
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and isinstance(parsed.get("scenes"), list):
            char_sheet = str(parsed.get("characters", "")).strip()
            scenes = [str(s) for s in parsed["scenes"]]
            return char_sheet, scenes
    except Exception:
        pass
    return "", [
        f"expressive cute 3D animated character in a bright scenic setting, {fallback_style}"
        for _ in range(expected_len)
    ]


# --- 5. STORY SCRIPT INPUT ---
st.subheader("पायरी १: गोष्टीच्या ओळी टाका (किंवा AI कडून नवीन गोष्ट घ्या)")

if "story_text" not in st.session_state:
    st.session_state.story_text = (
        "एका नदीकाठी एक छोटी मुंगी पाण्यात बुडत होती.\n"
        "झाडावर बसलेल्या कबुतराने ते पाहिले आणि पाण्यात एक पान टाकले.\n"
        "मुंगी त्या पानावर चढली आणि तिचा जीव वाचला.\n"
        "काही दिवसांनी एका शिकाऱ्याने कबुतरावर नेम धरला, तेव्हा मुंगीने त्याच्या पायाला जोरात चावा घेतला.\n"
        "तात्पर्य: आपण इतरांना केलेली मदत कधी ना कधी आपल्याला नक्की परत मिळते."
    )

if st.button("✨ AI कडून नवीन ५ ओळींची बोधकथा तयार करा"):
    if not gemini_api_key:
        st.warning("⚠️ कृपया आधी डाव्या बाजूला Gemini API Key टाका!")
    else:
        try:
            genai.configure(api_key=gemini_api_key)
            gemini = genai.GenerativeModel(gemini_model_name)
            res = gemini.generate_content(
                "Write a brand new, unique 5-line Marathi moral story (बोधकथा) for small kids. "
                "Use fresh animal or child characters and a distinct outdoor setting. "
                "Each line must describe a clear visual action, and the 5th line must start with 'तात्पर्य:'. "
                "Return ONLY the 5 lines in pure Marathi without numbering or extra text."
            )
            st.session_state.story_text = res.text.strip()
            st.rerun()
        except Exception as e:
            st.error(f"गोष्ट तयार करताना एरर आला: {e}")

script_input = st.text_area(
    "प्रत्येक ओळ वेगळ्या ओळीवर ठेवा (४ ते ६ ओळी उत्तम):",
    value=st.session_state.story_text,
    height=170,
)
st.session_state.story_text = script_input
lines = [line.strip() for line in script_input.split("\n") if line.strip()]

# --- 6. SINGLE VOICE RECORDER ---
st.subheader("पायरी २: संपूर्ण गोष्ट एकाच वेळी रेकॉर्ड करा 🎙️")
st.info("वरच्या सर्व ओळी एकदाच सलग वाचा — सुरुवात, मधील आणि शेवटच्या लांब शांत जागा कोड आपोआप कट करेल.")

full_audio_val = st.audio_input("🎙️ संपूर्ण गोष्ट एकदाच रेकॉर्ड करा", key="full_story_mic")

# --- 7. GENERATE FINAL 3D VIDEO ---
if st.button("🚀 स्वच्छ 3D कार्टून व्हिडिओ तयार करा"):
    if not gemini_api_key:
        st.error("⚠️ कृपया डाव्या बाजूला तुमची Gemini API Key टाका!")
    elif not lines:
        st.error("⚠️ कृपया किमान १ ओळ टाका!")
    elif not full_audio_val:
        st.error("⚠️ कृपया आधी संपूर्ण गोष्टीचा आवाज एकाच वेळी माइकवर रेकॉर्ड करा!")
    elif not torch.cuda.is_available():
        st.error("⚠️ यासाठी Google Colab मध्ये T4 GPU सुरू असणे आवश्यक आहे.")
    else:
        with st.spinner("स्वच्छ 3D CGI मॉडेल सुरू होत आहे..."):
            img_pipe, device = load_cartoon_model()

        genai.configure(api_key=gemini_api_key)
        gemini = genai.GenerativeModel(gemini_model_name)

        os.makedirs("scenes", exist_ok=True)
        raw_audio_path = "scenes/full_voice_raw.wav"
        tight_audio_path = "scenes/full_voice_tight.wav"
        with open(raw_audio_path, "wb") as f:
            f.write(full_audio_val.getvalue())

        scene_durations = compress_and_split_full_audio(
            raw_audio_path,
            tight_audio_path,
            lines,
            min_silence_sec=0.32,
            keep_gap_sec=float(keep_pause_sec),
        )
        tight_voice = AudioFileClip(tight_audio_path)

        st.info("१/२: पात्रांचे एकसारखे 3D रूप आणि वेगवेगळ्या अँगलचे सीन्स तयार होत आहेत...")
        storyboard_req = f"""
        You are a feature-film 3D animation director. Read these {len(lines)} Marathi story lines:
        {json.dumps(lines, ensure_ascii=False)}

        Return ONLY valid JSON with two keys:
        1. "characters": One concise English description defining the exact fixed 3D proportions, fur/skin/feather colors, and distinct outfits/accessories of every recurring character so they stay identical across all scenes of this story.
        2. "scenes": A JSON array of {len(lines)} English visual prompts (20-28 words each). Vary the camera shot across lines (e.g., wide establishing shot, medium action shot, expressive close-up, over-the-shoulder shot, uplifting final shot) with realistic 3D depth, lighting, and clear facial emotion. No text, letters, speech bubbles, or watermarks.
        """
        response = gemini.generate_content(
            storyboard_req,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json"
            ),
        )
        char_sheet, scene_prompts = parse_storyboard(
            response.text, len(lines), art_style
        )

        story_seed = compute_story_seed(lines)
        clips = []
        opened_clips = [tight_voice]
        progress_bar = st.progress(0)

        try:
            for i, line in enumerate(lines):
                duration = scene_durations[i]
                scene_desc = (
                    scene_prompts[i]
                    if i < len(scene_prompts)
                    else "expressive 3D cartoon animals in a sunlit forest"
                )
                full_prompt = f"{art_style}. {char_sheet}. {scene_desc}"

                generator = torch.Generator(device=device).manual_seed(story_seed)
                image = img_pipe(
                    prompt=full_prompt,
                    negative_prompt=(
                        "2d, flat illustration, line art, sketch, comic panel,"
                        " blurry, lowres, plastic doll, uncanny valley, deformed face,"
                        " extra limbs, ugly, dark, scary, text, letters,"
                        " speech bubble, watermark, signature, cropped head"
                    ),
                    width=768,
                    height=1344,
                    num_inference_steps=8,
                    guidance_scale=2.0,
                    generator=generator,
                ).images[0]

                img_path = f"scenes/frame_{i}.png"
                image.save(img_path)

                motion_clip = make_3d_camera_clip(img_path, duration, i)
                opened_clips.append(motion_clip)

                sub_path = f"scenes/sub_{i}.png"
                create_marathi_subtitle_image(line, sub_path)
                sub_clip = ImageClip(sub_path).set_duration(duration)
                opened_clips.append(sub_clip)

                scene_clip = CompositeVideoClip([motion_clip, sub_clip])
                clips.append(scene_clip)
                opened_clips.append(scene_clip)

                progress_bar.progress((i + 1) / len(lines))

            st.info("२/२: सर्व 3D सीन्स आणि शांतता कट केलेला आवाज एकत्र होत आहे...")
            video_track = concatenate_videoclips(clips, method="compose")
            final_duration = min(video_track.duration, tight_voice.duration)
            final_video = video_track.subclip(0, final_duration).set_audio(
                tight_voice.subclip(0, final_duration)
            )
            output_video_path = "marathi_kids_short.mp4"
            final_video.write_videofile(
                output_video_path,
                fps=24,
                codec="libx264",
                audio_codec="aac",
                preset="ultrafast",
            )
            final_video.close()
            video_track.close()

            st.success(f"✅ तुमचा 3D मराठी बोधकथा व्हिडिओ तयार आहे! (थीम: {selected_look_name})")
            with open(output_video_path, "rb") as vf:
                video_bytes = vf.read()
            st.video(video_bytes)
            st.download_button(
                label="📥 फायनल 3D व्हिडिओ डाउनलोड करा (MP4)",
                data=video_bytes,
                file_name="marathi_kids_short.mp4",
                mime="video/mp4",
            )
        finally:
            for c in opened_clips:
                try:
                    c.close()
                except Exception:
                    pass
