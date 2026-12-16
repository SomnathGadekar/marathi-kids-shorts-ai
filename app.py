import streamlit as st
import whisper
import google.generativeai as genai
import torch
from diffusers import StableDiffusionPipeline
from moviepy.editor import ImageClip, AudioFileClip, TextClip, CompositeVideoClip, concatenate_videoclips
import os
import json
import random

# --- 1. PAGE SETUP ---
st.set_page_config(page_title="Marathi Kids Shorts AI", page_icon="🎬", layout="centered")
st.title("🎬 लहान मुलांसाठी बोधकथा Shorts मेकर")
st.write("तुमचा आवाज आणि स्क्रिप्ट टाका — प्रसंगानुसार अचूक AI ॲनिमेशन व्हिडिओ तयार करा!")

# --- 2. SIDEBAR SETTINGS ---
st.sidebar.header("⚙️ सेटिंग्ज")
gemini_api_key = st.sidebar.text_input("तुमची Gemini API Key टाका", type="password")

art_style = st.sidebar.selectbox(
    "ॲनिमेशन स्टाईल निवडा (दररोज नवीन निवडा):",
    [
        "3D Pixar Disney cute cartoon illustration, vibrant colors, expressive characters, soft cinematic lighting",
        "Indian traditional watercolor children storybook illustration, warm bright colors, detailed background",
        "Cute 2D vector flat animation style for kids, bright cheerful colors, clean lines",
        "Claymation stop-motion cute character style, soft studio lighting, detailed texture"
    ]
)

# --- 3. LOAD AI MODELS (CACHED) ---
@st.cache_resource
def load_models():
    whisper_model = whisper.load_model("base")
    # DreamShaper-8 produces much better kid-friendly illustrations than basic SD 1.5
    pipe = StableDiffusionPipeline.from_pretrained(
        "Lykon/dreamshaper-8",
        torch_dtype=torch.float16,
        safety_checker=None
    ).to("cuda")
    return whisper_model, pipe

# --- 4. USER INPUTS ---
audio_file = st.file_uploader(
    "१. तुमचा रेकॉर्ड केलेला आवाज निवडा", 
    type=["mp3", "wav", "m4a", "mpeg", "ogg", "opus", "aac"]
)
custom_script = st.text_area(
    "२. अचूक मराठी स्क्रिप्ट (प्रत्येक ओळ नवीन ओळीवर टाका):", 
    height=180,
    placeholder="एका सुंदर जंगलात एक छोटासा पक्षी राहत होता.\nएकदा जंगलात अचानक आग लागली..."
)

if st.button("🚀 अचूक रेडीमेड व्हिडिओ तयार करा"):
    if not audio_file or not gemini_api_key:
        st.error("⚠️ कृपया ऑडिओ फाईल आणि तुमची Gemini API Key दोन्ही द्या!")
    else:
        with st.spinner("उच्च दर्जाचे AI मॉडेल्स लोड होत आहेत (पहिल्यांदा २ मिनिटे लागतील)..."):
            whisper_model, sd_pipe = load_models()
            genai.configure(api_key=gemini_api_key)
            gemini = genai.GenerativeModel('gemini-3.5-flash-lite')

        with open("input_audio.mp3", "wb") as f:
            f.write(audio_file.read())

        original_audio = AudioFileClip("input_audio.mp3")
        total_duration = original_audio.duration

        # --- STEP 1: ACCURATE AUDIO-TO-SCRIPT TIMING ALIGNMENT ---
        st.info("१/३: आवाजाचा वेग आणि स्क्रिप्टच्या ओळी अचूक जुळवल्या जात आहेत...")
        result = whisper_model.transcribe("input_audio.mp3", language="mr", word_timestamps=True)
        
        custom_lines = [line.strip() for line in custom_script.split('\n') if line.strip()] if custom_script else []
        scenes_data = []

        if custom_lines:
            # Find when actual speech starts and ends in the audio
            segments = result.get("segments", [])
            speech_start = segments[0]["start"] if segments else 0.0
            speech_end = segments[-1]["end"] if segments else total_duration
            active_duration = max(speech_end - speech_start, 1.0)

            # Distribute time proportionally based on length of each Marathi sentence
            total_chars = sum(len(line) for line in custom_lines)
            current_time = 0.0

            for idx, line in enumerate(custom_lines):
                if idx == len(custom_lines) - 1:
                    dur = total_duration - current_time
                else:
                    proportion = len(line) / total_chars
                    dur = active_duration * proportion
                    if idx == 0:
                        dur += speech_start
                scenes_data.append({"text": line, "duration": max(dur, 1.0)})
                current_time += dur
        else:
            # Fallback if no script pasted: merge very short segments
            for seg in result.get("segments", []):
                dur = seg["end"] - seg["start"]
                if scenes_data and dur < 1.5:
                    scenes_data[-1]["text"] += " " + seg["text"].strip()
                    scenes_data[-1]["duration"] += dur
                else:
                    scenes_data.append({"text": seg["text"].strip(), "duration": max(dur, 1.0)})

        # --- STEP 2: FULL-STORY CONTEXT PROMPTS FROM GEMINI ---
        st.info("२/३: पूर्ण कथेचा संदर्भ घेऊन प्रसंगानुसार AI चित्रे व ॲनिमेशन तयार होत आहे...")
        story_lines_list = [s["text"] for s in scenes_data]
        
        prompt_req = f"""
        You are an expert children's book illustrator. Read this complete Marathi story (list of {len(story_lines_list)} scenes) so you understand the full context and keep characters consistent across every scene:
        {json.dumps(story_lines_list, ensure_ascii=False)}

        For EACH of the {len(story_lines_list)} scenes, write a clear, detailed English image prompt (15-22 words) showing the exact action and characters in that specific line.
        Style for all scenes: {art_style}.
        Do NOT include any text, letters, or watermarks in the image.
        Return ONLY a valid JSON array of {len(story_lines_list)} strings.
        """
        
        response = gemini.generate_content(
            prompt_req,
            generation_config=genai.GenerationConfig(response_mime_type="application/json")
        )
        image_prompts = json.loads(response.text)

        # --- STEP 3: GENERATE IMAGES & SMOOTH CENTER-LOCKED ANIMATION ---
        clips = []
        os.makedirs("scenes", exist_ok=True)
        progress_bar = st.progress(0)

        for i, scene in enumerate(scenes_data):
            marathi_text = scene["text"]
            duration = scene["duration"]
            img_prompt = image_prompts[i] if i < len(image_prompts) else f"Cute children cartoon illustration, {art_style}"

            # Generate vertical image (576x1024 -> exact 9:16 ratio)
            image = sd_pipe(
                img_prompt,
                negative_prompt="text, watermark, blurry, deformed, ugly, extra limbs, two heads, scary, dark",
                height=1024,
                width=576,
                num_inference_steps=25
            ).images[0]
            
            img_path = f"scenes/scene_{i}.png"
            image.save(img_path)

            # Smooth Center-Locked Zoom (Always >= 1.0x so NO black edges appear)
            base_clip = ImageClip(img_path).set_duration(duration).resize((1080, 1920))
            if i % 2 == 0:
                # Smooth Zoom In (1.00 -> 1.12)
                anim_clip = base_clip.resize(lambda t, d=duration: 1.0 + 0.12 * (t / d))
            else:
                # Smooth Zoom Out (1.12 -> 1.00)
                anim_clip = base_clip.resize(lambda t, d=duration: 1.12 - 0.12 * (t / d))

            anim_clip = anim_clip.set_position(('center', 'center'))

            # Clean Marathi Subtitles with dark background box for easy reading
            txt_clip = TextClip(
                marathi_text,
                fontsize=52,
                color='yellow',
                bg_color='rgba(0,0,0,0.6)',
                font='NotoSansDevanagari-Bold.ttf',
                method='caption',
                size=(940, None)
            ).set_position(('center', 1420)).set_duration(duration)

            scene_clip = CompositeVideoClip([anim_clip, txt_clip], size=(1080, 1920))
            clips.append(scene_clip)
            progress_bar.progress((i + 1) / len(scenes_data))

        # --- STEP 4: MERGE & EXPORT ---
        st.info("३/३: आवाज आणि नवीन ॲनिमेशन एकत्र करून अंतिम व्हिडिओ तयार होत आहे...")
        final_video = concatenate_videoclips(clips, method="compose")
        final_video = final_video.set_audio(original_audio)

        output_filename = "ready_marathi_short.mp4"
        final_video.write_videofile(output_filename, fps=24, codec="libx264", audio_codec="aac")

        st.success("🎉 तुमचा नवीन अचूक व्हिडिओ तयार आहे!")
        st.video(output_filename)

        with open(output_filename, "rb") as file:
            st.download_button(
                label="📥 तयार झालेला व्हिडिओ डाउनलोड करा (.mp4)",
                data=file,
                file_name="marathi_bodhkatha_short.mp4",
                mime="video/mp4"
            )
