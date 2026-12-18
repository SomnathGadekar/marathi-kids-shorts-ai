import json
import os
import re
import wave
from diffusers import AnimateDiffPipeline, DDIMScheduler, MotionAdapter
from diffusers.utils import export_to_video
import google.generativeai as genai
import moviepy.video.fx.all as vfx
from moviepy.editor import (
    AudioFileClip,
    CompositeVideoClip,
    ImageClip,
    VideoFileClip,
    concatenate_videoclips,
)
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import streamlit as st
import torch

# Pillow 10+ compatibility fix for MoviePy resize()
if not hasattr(Image, "ANTIALIAS"):
  Image.ANTIALIAS = Image.Resampling.LANCZOS

# --- 1. PAGE SETUP ---
st.set_page_config(
    page_title="Marathi Kids Shorts AI", page_icon="🎬", layout="centered"
)
st.title("🎬 लहान मुलांसाठी बोधकथा ॲनिमेटेड व्हिडिओ मेकर")
st.write(
    "आता स्थिर फोटोंऐवजी पात्रे हालचाल करणारे खरे AI कार्टून व्हिडिओ तयार करा!"
)

# --- 2. SIDEBAR SETTINGS ---
st.sidebar.header("⚙️ सेटिंग्ज")
gemini_api_key = st.sidebar.text_input(
    "तुमची Gemini API Key टाका", type="password"
)
gemini_model_name = st.sidebar.text_input(
    "Gemini मॉडेल नाव",
    value="gemini-2.5-flash",
    help="गरज असल्यास तुमच्या API key ला सपोर्ट करणारे मॉडेल नाव इथे बदला.",
)

art_style = st.sidebar.selectbox(
    "ॲनिमेशन स्टाईल निवडा (दररोज बदला):",
    [
        (
            "3D Pixar Disney cute cartoon animation, vibrant colors, expressive"
            " characters, cinematic lighting"
        ),
        (
            "Indian traditional watercolor children storybook animation, warm"
            " bright colors, detailed art"
        ),
        (
            "Cute 2D vector flat animation style for kids, bright cheerful"
            " colors, clean lines"
        ),
        (
            "Claymation stop-motion cute character animation, soft studio"
            " lighting, detailed texture"
        ),
    ],
)


# --- 3. LOAD REAL VIDEO ANIMATION MODEL (ANIMATEDIFF + DREAMSHAPER-8) ---
@st.cache_resource
def load_video_model():
  device = "cuda" if torch.cuda.is_available() else "cpu"
  dtype = torch.float16 if device == "cuda" else torch.float32
  adapter = MotionAdapter.from_pretrained(
      "guoyww/animatediff-motion-adapter-v1-5-2", torch_dtype=dtype
  )
  pipe = AnimateDiffPipeline.from_pretrained(
      "Lykon/dreamshaper-8",
      motion_adapter=adapter,
      torch_dtype=dtype,
      safety_checker=None,
  )
  pipe.scheduler = DDIMScheduler.from_pretrained(
      "Lykon/dreamshaper-8",
      subfolder="scheduler",
      clip_sample=False,
      timestep_spacing="linspace",
      beta_schedule="linear",
      steps_offset=1,
  )
  pipe.vae.enable_slicing()
  pipe = pipe.to(device)
  return pipe


# --- HELPER 1: AUTO-TRIM SILENCE USING PURE PYTHON WAVE ---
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


# --- HELPER 2: RENDER MARATHI SUBTITLES USING PILLOW ---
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
      fill=(0, 0, 0, 175),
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


def parse_json_array(raw_text, expected_len, fallback_style):
  cleaned = raw_text.strip()
  cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
  cleaned = re.sub(r"\s*```$", "", cleaned)
  try:
    parsed = json.loads(cleaned)
    if isinstance(parsed, list):
      return [str(item) for item in parsed]
  except Exception:
    pass
  return [
      f"Cute cartoon character moving happily, {fallback_style}"
      for _ in range(expected_len)
  ]


# --- 4. STORY SCRIPT INPUT & AUTO-GENERATOR ---
st.subheader("पायरी १: गोष्टीच्या ओळी टाका (किंवा AI कडून नवीन गोष्ट घ्या)")

if "story_text" not in st.session_state:
  st.session_state.story_text = (
      "एका नदीकाठी एक छोटी मुंगी पाण्यात बुडत होती.\n"
      "झाडावर बसलेल्या कबुतराने ते पाहिले आणि पाण्यात एक पान टाकले.\n"
      "मुंगी त्या पानावर चढली आणि तिचा जीव वाचला.\n"
      "काही दिवसांनी एका शिकाऱ्याने कबुतरावर नेम धरला, तेव्हा मुंगीने त्याच्या पायाला जोरात चावा"
      " घेतला.\n"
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
          "Write a brand new, simple 5-line Marathi moral story (बोधकथा) for"
          " small kids. Each line must describe a clear visual action with"
          " animals or kids, and the 5th line must start with 'तात्पर्य:'. Return"
          " ONLY the 5 lines in pure Marathi without numbering or extra text."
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

# --- 5. LINE-BY-LINE VOICE RECORDER ---
st.subheader("पायरी २: प्रत्येक ओळीचा आवाज इथेच रेकॉर्ड करा 🎙️")
st.info(
    "प्रत्येक ओळीखालील माइक (Mic) बटण दाबून ती ओळ बोला आणि थांबवा (मधला गॅप आपोआप कट होईल)."
)

recorded_audios = {}
for idx, line in enumerate(lines):
  st.markdown(f"**ओळ {idx+1}:** {line}")
  audio_val = st.audio_input(f"🎙️ ओळ {idx+1} रेकॉर्ड करा", key=f"mic_{idx}")
  if audio_val:
    recorded_audios[idx] = audio_val
  st.divider()

# --- 6. GENERATE FINAL REAL-MOTION VIDEO ---
if st.button("🚀 खरा ॲनिमेटेड व्हिडिओ तयार करा"):
  if not gemini_api_key:
    st.error("⚠️ कृपया डाव्या बाजूला तुमची Gemini API Key टाका!")
  elif not lines:
    st.error("⚠️ कृपया किमान १ ओळ टाका!")
  elif len(recorded_audios) < len(lines):
    st.error(
        f"⚠️ कृपया सर्व {len(lines)} ओळींचा आवाज माइकवर रेकॉर्ड करा! (सध्या"
        f" {len(recorded_audios)} ओळी रेकॉर्ड झाल्या आहेत)."
    )
  elif not torch.cuda.is_available():
    st.error(
        "⚠️ AnimateDiff व्हिडिओ जनरेशनसाठी CUDA GPU आवश्यक आहे (उदा. Google Colab T4)."
    )
  else:
    with st.spinner("AnimateDiff व्हिडिओ मॉडेल सुरू होत आहे..."):
      video_pipe = load_video_model()
      genai.configure(api_key=gemini_api_key)
      gemini = genai.GenerativeModel(gemini_model_name)

    st.info(
        "१/२: प्रत्येक ओळीसाठी हालचाल करणारे (Motion) AI व्हिडिओ क्लिप्स तयार होत आहेत..."
    )
    prompt_req = f"""
        You are an expert 3D/2D animation director. Read these {len(lines)} Marathi story lines:
        {json.dumps(lines, ensure_ascii=False)}

        Write {len(lines)} English text-to-video animation prompts (18-25 words each).
        RULES:
        1. Describe continuous physical movement and action (e.g., swimming, flying, walking, leaves falling, water rippling) for THAT specific line.
        2. Depict ONLY the exact characters mentioned in that line.
        3. Style: {art_style}.
        4. No text, letters, or watermarks.
        Return ONLY a valid JSON array of {len(lines)} strings.
        """
    response = gemini.generate_content(
        prompt_req,
        generation_config=genai.GenerationConfig(
            response_mime_type="application/json"
        ),
    )
    video_prompts = parse_json_array(response.text, len(lines), art_style)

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
        duration = max(voice_clip.duration, 0.5)

        vid_prompt = (
            video_prompts[i]
            if i < len(video_prompts)
            else f"Cute cartoon character moving happily, {art_style}"
        )

        output = video_pipe(
            prompt=vid_prompt,
            negative_prompt=(
                "static, frozen, blurry, watermark, text, deformed, ugly,"
                " extra limbs, dark, scary"
            ),
            num_frames=16,
            width=384,
            height=672,
            num_inference_steps=20,
            guidance_scale=7.5,
        )
        frames = output.frames[0]

        smooth_frames = frames + frames[::-1][1:-1]
        raw_vid_path = f"scenes/anim_{i}.mp4"
        export_to_video(smooth_frames, raw_vid_path, fps=8)

        anim_clip = VideoFileClip(raw_vid_path).resize((1080, 1920))
        opened_clips.append(anim_clip)
        anim_clip = anim_clip.fx(vfx.loop, duration=duration)

        sub_path = f"scenes/sub_{i}.png"
        create_marathi_subtitle_image(line, sub_path)

        sub_clip = ImageClip(sub_path).set_duration(duration)
        opened_clips.append(sub_clip)

        scene_clip = CompositeVideoClip([anim_clip, sub_clip]).set_audio(
            voice_clip
        )
        clips.append(scene_clip)
        opened_clips.append(scene_clip)

        progress_bar.progress((i + 1) / len(lines))

      st.info(
          "२/२: सर्व सीन्स आणि आवाज एकत्र करून फायनल YouTube Short तयार होत आहे..."
      )
      final_video = concatenate_videoclips(clips, method="compose")
      output_video_path = "marathi_kids_short.mp4"
      final_video.write_videofile(
          output_video_path,
          fps=24,
          codec="libx264",
          audio_codec="aac",
          preset="ultrafast",
      )
      final_video.close()

      st.success("✅ तुमचा मराठी बोधकथा ॲनिमेटेड व्हिडिओ तयार आहे!")
      with open(output_video_path, "rb") as vf:
        video_bytes = vf.read()
      st.video(video_bytes)
      st.download_button(
          label="📥 फायनल व्हिडिओ डाउनलोड करा (MP4)",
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
