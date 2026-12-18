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
st.write("१००% मोफत — स्वच्छ 3D CGI लूक आणि दररोज नवीन व्हिज्युअल व्हरायटीसह!")

# --- 2. DAILY VARIETY PRESETS (AUTOMATICALLY CHANGES EVERY DAY) ---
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


def compute_story_seed(lines_list):
    if not auto_daily_seed:
        return int(manual_seed)
    key = f"{today.isoformat()}|{'|'.join(lines_list)}".encode("utf-8")
    return (int(hashlib.sha256(key).hexdigest()[:8], 16) % 900000) + 1000


# --- 4. LOAD FAST 3D-CAPABLE SDXL TURBO MODEL (FREE ON COLAB T4) ---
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


# --- HELPER 1: AUTO-TRIM SILENCE ---
def trim_audio_silence(audio_path, audio_clip, pad_start=0.05, pad_end=0.10):
    try:
        with wave.open(audio_path, "rb") as wf:
            fps = wf.getframerate()
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
            if sampwidth == 2:
                arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                if n_channels > 1:
                    arr = arr.reshape(-1, n_channels)
                    amp = np.max(np.abs(arr), axis=1)
                else:
                    amp = np.abs(arr)
                max_amp = np.max(amp)
                if max_amp > 0:
                    threshold = max(max_amp * 0.04, 0.015)
                    non_silent = np.where(amp > threshold)[0]
                    if len(non_silent) > 0:
                        start_t = max(0.0, (non_silent[0] / fps) - pad_start)
                        end_t = min(audio_clip.duration, (non_silent[-1] / fps) + pad_end)
                        if end_t - start_t > 0.3:
                            return audio_clip.subclip(start_t, end_t)
    except Exception:
        pass
    return audio_clip


# --- HELPER 2: SMOOTH 3D CAMERA MOTION (VARIED PER SCENE) ---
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

# --- 6. VOICE RECORDER ---
st.subheader("पायरी २: प्रत्येक ओळीचा आवाज इथेच रेकॉर्ड करा 🎙️")
st.info("प्रत्येक ओळीखालील माइक बटण दाबून ती ओळ बोला आणि थांबवा.")

recorded_audios = {}
for idx, line in enumerate(lines):
    st.markdown(f"**ओळ {idx+1}:** {line}")
    audio_val = st.audio_input(f"🎙️ ओळ {idx+1} रेकॉर्ड करा", key=f"mic_{idx}")
    if audio_val:
        recorded_audios[idx] = audio_val
    st.divider()

# --- 7. GENERATE FINAL 3D VIDEO ---
if st.button("🚀 स्वच्छ 3D कार्टून व्हिडिओ तयार करा"):
    if not gemini_api_key:
        st.error("⚠️ कृपया डाव्या बाजूला तुमची Gemini API Key टाका!")
    elif not lines:
        st.error("⚠️ कृपया किमान १ ओळ टाका!")
    elif len(recorded_audios) < len(lines):
        st.error(
            f"⚠️ कृपया सर्व {len(lines)} ओळींचा आवाज माइकवर रेकॉर्ड करा! (सध्या {len(recorded_audios)} ओळी रेकॉर्ड झाल्या आहेत)."
        )
    elif not torch.cuda.is_available():
        st.error("⚠️ यासाठी Google Colab मध्ये T4 GPU सुरू असणे आवश्यक आहे.")
    else:
        with st.spinner("स्वच्छ 3D CGI मॉडेल सुरू होत आहे..."):
            img_pipe, device = load_cartoon_model()

        genai.configure(api_key=gemini_api_key)
        gemini = genai.GenerativeModel(gemini_model_name)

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
        os.makedirs("scenes", exist_ok=True)
        clips = []
        opened_clips = []
        progress_bar = st.progress(0)

        try:
            for i, line in enumerate(lines):
                audio_path = f"scenes/voice_{i}.wav"
                with open(audio_path, "wb") as f:
                    f.write(recorded_audios[i].getvalue())

                raw_voice = AudioFileClip(audio_path)
                opened_clips.append(raw_voice)
                voice_clip = trim_audio_silence(audio_path, raw_voice)
                duration = max(voice_clip.duration, 0.8)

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

                scene_clip = CompositeVideoClip([motion_clip, sub_clip]).set_audio(
                    voice_clip
                )
                if i > 0:
                    scene_clip = scene_clip.crossfadein(0.25)
                clips.append(scene_clip)
                opened_clips.append(scene_clip)

                progress_bar.progress((i + 1) / len(lines))

            st.info("२/२: सर्व 3D सीन्स स्मूथ ट्रान्झिशनसह एकत्र होत आहेत...")
            final_video = concatenate_videoclips(clips, method="compose", padding=-0.25)
            output_video_path = "marathi_kids_short.mp4"
            final_video.write_videofile(
                output_video_path,
                fps=24,
                codec="libx264",
                audio_codec="aac",
                preset="ultrafast",
            )
            final_video.close()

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
