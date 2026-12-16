import streamlit as st
import whisper
import google.generativeai as genai
import torch
from diffusers import StableDiffusionPipeline
from moviepy.editor import ImageClip, AudioFileClip, TextClip, CompositeVideoClip, concatenate_videoclips
import os
import random

# --- 1. PAGE SETUP ---
st.set_page_config(page_title="Marathi Kids Shorts AI", page_icon="🎬", layout="centered")
st.title("🎬 लहान मुलांसाठी बोधकथा Shorts मेकर")
st.write("तुमचा आवाज अपलोड करा आणि प्रसंगानुसार AI ॲनिमेटेड व्हिडिओ तयार करा!")

# --- 2. SIDEBAR SETTINGS ---
st.sidebar.header("⚙️ सेटिंग्ज")
gemini_api_key = st.sidebar.text_input("तुमची नवीन Gemini API Key टाका", type="password")

art_style = st.sidebar.selectbox(
    "ॲनिमेशन स्टाईल निवडा (दररोज नवीन निवडा):",
    [
        "3D Pixar Disney cute cartoon style, vibrant colors, soft lighting",
        "Indian traditional watercolor storybook illustration, warm colors",
        "Cute 2D vector flat animation style for kids, bright and cheerful",
        "Claymation stop-motion cute character style, detailed texture"
    ]
)

# --- 3. LOAD AI MODELS (CACHED) ---
@st.cache_resource
def load_models():
    whisper_model = whisper.load_model("base")
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", 
        torch_dtype=torch.float16
    ).to("cuda")
    return whisper_model, pipe

# --- 4. USER INPUTS ---
audio_file = st.file_uploader("१. तुमचा रेकॉर्ड केलेला आवाज निवडा (.mp3 / .wav / .m4a)", type=["mp3", "wav", "m4a""mp3", "wav", "m4a", "mpeg", "ogg", "opus", "aac"])
custom_script = st.text_area(
    "२. अचूक मराठी स्क्रिप्ट (ऐच्छिक - Optional):", 
    placeholder="जर तुम्हाला व्हिडिओवर अगदी शुद्ध मराठी शब्द हवे असतील, तर तुमची गोष्ट इथे पेस्ट करा. रिकामे सोडल्यास AI आवाजावरून आपोआप शब्द घेईल."
)

if st.button("🚀 रेडीमेड व्हिडिओ तयार करा"):
    if not audio_file or not gemini_api_key:
        st.error("⚠️ कृपया ऑडिओ फाईल आणि तुमची नवीन Gemini API Key दोन्ही द्या!")
    else:
        with st.spinner("AI मॉडेल्स सुरू होत आहेत (पहिल्यांदा १ मिनिट लागेल)..."):
            whisper_model, sd_pipe = load_models()
            genai.configure(api_key=gemini_api_key)
            gemini = genai.GenerativeModel('gemini-3.5-flash-lite')


        with open("input_audio.mp3", "wb") as f:
            f.write(audio_file.read())

        # Step 1: Timestamps from Audio
        st.info("१/३: आवाजाचे प्रसंगानुसार तुकडे (Timestamps) केले जात आहेत...")
        result = whisper_model.transcribe("input_audio.mp3", language="mr")
        segments = result["segments"]

        # Align custom script lines if provided
        custom_lines = [line.strip() for line in custom_script.split('\n') if line.strip()] if custom_script else []

        clips = []
        os.makedirs("scenes", exist_ok=True)

        # Step 2: Generate Visuals & Motion Animation
        st.info("२/३: प्रत्येक प्रसंगासाठी AI कार्टून चित्रे आणि ॲनिमेशन तयार होत आहे...")
        progress_bar = st.progress(0)

        for i, seg in enumerate(segments):
            duration = seg["end"] - seg["start"]
            if duration < 0.8:
                continue

            # Use custom line if available, else Whisper transcription
            marathi_text = custom_lines[i] if i < len(custom_lines) else seg["text"].strip()

            # Gemini translates Marathi context into a safe, kid-friendly English prompt
            prompt_req = (
                f"Create a short, kid-friendly English image prompt (max 15 words) depicting this Marathi story scene: "
                f"'{marathi_text}'. Style: {art_style}. No text in image. Return only the prompt."
            )
            img_prompt = gemini.generate_content(prompt_req).text.strip()

            # Generate Vertical Image
            image = sd_pipe(img_prompt, height=1024, width=576).images[0]
            img_path = f"scenes/scene_{i}.png"
            image.save(img_path)

            # Dynamic Ken Burns Animation (Zoom In / Zoom Out)
            img_clip = ImageClip(img_path).set_duration(duration).resize((1080, 1920))
            zoom_factor = random.choice([0.05, -0.05])
            img_clip = img_clip.resize(lambda t: 1 + zoom_factor * (t / duration))

            # Marathi Subtitles
            txt_clip = TextClip(
                marathi_text,
                fontsize=55,
                color='yellow',
                font='NotoSansDevanagari-Bold.ttf',
                stroke_color='black',
                stroke_width=2,
                method='caption',
                size=(920, None)
            ).set_position(('center', 1420)).set_duration(duration)

            scene_clip = CompositeVideoClip([img_clip, txt_clip], size=(1080, 1920))
            clips.append(scene_clip)
            progress_bar.progress((i + 1) / len(segments))

        # Step 3: Merge & Export
        st.info("३/३: आवाज आणि ॲनिमेशन एकत्र करून अंतिम व्हिडिओ तयार होत आहे...")
        final_video = concatenate_videoclips(clips, method="compose")
        original_audio = AudioFileClip("input_audio.mp3")
        final_video = final_video.set_audio(original_audio)

        output_filename = "ready_marathi_short.mp4"
        final_video.write_videofile(output_filename, fps=24, codec="libx264", audio_codec="aac")

        st.success("🎉 तुमचा व्हिडिओ पूर्णपणे तयार आहे!")
        st.video(output_filename)

        # Direct Download Button
        with open(output_filename, "rb") as file:
            st.download_button(
                label="📥 तयार झालेला व्हिडिओ डाउनलोड करा (.mp4)",
                data=file,
                file_name="marathi_bodhkatha_short.mp4",
                mime="video/mp4"
            )
