import streamlit as st
import whisper
import google.generativeai as genai
import torch
from diffusers import AutoPipelineForText2Image
from moviepy.editor import ImageClip, AudioFileClip, TextClip, CompositeVideoClip, concatenate_videoclips
import os
import json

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
        "3D Pixar Disney cute cartoon illustration, vibrant colors, expressive characters, cinematic lighting",
        "Indian traditional watercolor children storybook illustration, warm bright colors, detailed art",
        "Cute 2D vector flat animation style for kids, bright cheerful colors, clean lines",
        "Claymation stop-motion cute character style, soft studio lighting, detailed texture"
    ]
)

# --- 3. LOAD AI MODELS (CACHED) ---
@st.cache_resource
def load_models():
    whisper_model = whisper.load_model("base")
    # SDXL-Turbo understands complex actions (like water in beak, running animals) much better & faster
    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sdxl-turbo",
        torch_dtype=torch.float16,
        variant="fp16"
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
    placeholder="एका सुंदर जंगलात एक छोटासा पक्षी राहत होता.\nएकदा जंगलात अचानक आग लागली आणि सगळे प्राणी घाबरून पळू लागले..."
)

if st.button("🚀 अचूक रेडीमेड व्हिडिओ तयार करा"):
    if not audio_file or not gemini_api_key:
        st.error("⚠️ कृपया ऑडिओ फाईल आणि तुमची Gemini API Key दोन्ही द्या!")
    else:
        with st.spinner("उच्च दर्जाचे SDXL-Turbo मॉडेल लोड होत आहे (पहिल्यांदा २ मिनिटे लागतील)..."):
            whisper_model, sd_pipe = load_models()
            genai.configure(api_key=gemini_api_key)
            gemini = genai.GenerativeModel('gemini-3.5-flash-lite')

        with open("input_audio.mp3", "wb") as f:
            f.write(audio_file.read())

        original_audio = AudioFileClip("input_audio.mp3")
        total_duration = original_audio.duration

        # --- STEP 1: EXACT WORD-LEVEL TIMESTAMP ALIGNMENT ---
        st.info("१/३: प्रत्येक शब्दाच्या अचूक वेळेनुसार सीन टायमिंग जुळवले जात आहे...")
        result = whisper_model.transcribe("input_audio.mp3", language="mr", word_timestamps=True)
        
        # Collect every spoken word with its exact start & end timestamp
        all_words = []
        for seg in result.get("segments", []):
            if "words" in seg:
                all_words.extend(seg["words"])

        custom_lines = [line.strip() for line in custom_script.split('\n') if line.strip()] if custom_script else []
        scenes_data = []

        if custom_lines and all_words:
            line_word_counts = [max(len(line.split()), 1) for line in custom_lines]
            total_script_words = sum(line_word_counts)
            total_spoken_words = len(all_words)

            prev_end_time = 0.0
            cum_words = 0

            for idx, line in enumerate(custom_lines):
                cum_words += line_word_counts[idx]
                if idx == len(custom_lines) - 1:
                    end_time = total_duration
                else:
                    # Find exact spoken word boundary where this line finishes
                    word_idx = min(int((cum_words / total_script_words) * total_spoken_words) - 1, total_spoken_words - 1)
                    word_idx = max(word_idx, 0)
                    end_time = all_words[word_idx]["end"]
                    # Include half of the pause after the sentence so transition feels natural
                    if word_idx + 1 < total_spoken_words:
                        next_start = all_words[word_idx + 1]["start"]
                        end_time = (end_time + next_start) / 2.0

                dur = max(end_time - prev_end_time, 1.0)
                scenes_data.append({"text": line, "duration": dur})
                prev_end_time += dur
        elif custom_lines:
            # Fallback if word timestamps unavailable
            dur_per_line = total_duration / len(custom_lines)
            for line in custom_lines:
                scenes_data.append({"text": line, "duration": dur_per_line})
        else:
            for seg in result.get("segments", []):
                dur = max(seg["end"] - seg["start"], 1.0)
                scenes_data.append({"text": seg["text"].strip(), "duration": dur})

        # --- STEP 2: STRICT SCENE-BY-SCENE ACTION PROMPTS ---
        st.info("२/३: प्रत्येक ओळीतील नेमक्या कृतीनुसार AI चित्रे तयार होत आहेत...")
        story_lines_list = [s["text"] for s in scenes_data]
        
        prompt_req = f"""
        You are an expert children's book storyboard artist. Read these {len(story_lines_list)} Marathi story lines:
        {json.dumps(story_lines_list, ensure_ascii=False)}

        Write {len(story_lines_list)} highly specific English image prompts (18-25 words each).
        CRITICAL RULES:
        1. ONLY depict the exact subjects and physical action mentioned in THAT specific line. Do NOT put the main character in a scene if that line is about other animals or characters!
        2. Make physical actions visually obvious and close-up (for example: if a bird carries water in its beak, describe "close-up of a cute little blue bird holding a glowing blue water droplet inside its open beak, flying above forest fire flames"; if animals are running away, describe "deer, rabbits, and a baby elephant running in panic away from a burning forest fire").
        3. Style for all scenes: {art_style}.
        4. No text, letters, or words inside the image.
        Return ONLY a valid JSON array of {len(story_lines_list)} strings.
        """
        
        response = gemini.generate_content(
            prompt_req,
            generation_config=genai.GenerationConfig(response_mime_type="application/json")
        )
        image_prompts = json.loads(response.text)

        # --- STEP 3: GENERATE CRISP ACTION IMAGES & SMOOTH ANIMATION ---
        clips = []
        os.makedirs("scenes", exist_ok=True)
        progress_bar = st.progress(0)

        for i, scene in enumerate(scenes_data):
            marathi_text = scene["text"]
            duration = scene["duration"]
            img_prompt = image_prompts[i] if i < len(image_prompts) else f"Cute children cartoon illustration, {art_style}"

            # SDXL-Turbo generates accurate action images in 4 steps (guidance_scale=0.0)
            image = sd_pipe(
                prompt=img_prompt,
                height=1024,
                width=576,
                num_inference_steps=4,
                guidance_scale=0.0
            ).images[0]
            
            img_path = f"scenes/scene_{i}.png"
            image.save(img_path)

            # Smooth Center-Locked Zoom Animation
            base_clip = ImageClip(img_path).set_duration(duration).resize((1080, 1920))
            if i % 2 == 0:
                anim_clip = base_clip.resize(lambda t, d=duration: 1.0 + 0.12 * (t / d))
            else:
                anim_clip = base_clip.resize(lambda t, d=duration: 1.12 - 0.12 * (t / d))

            anim_clip = anim_clip.set_position(('center', 'center'))

            # Clean Marathi Subtitles
            txt_clip = TextClip(
                marathi_text,
                fontsize=52,
                color='yellow',
                bg_color='rgba(0,0,0,0.65)',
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
