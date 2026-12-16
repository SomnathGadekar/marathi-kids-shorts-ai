import streamlit as st
import google.generativeai as genai
import torch
from diffusers import AutoPipelineForText2Image
from moviepy.editor import ImageClip, AudioFileClip, CompositeVideoClip, concatenate_videoclips
from PIL import Image, ImageDraw, ImageFont
import os
import json

# --- 1. PAGE SETUP ---
st.set_page_config(page_title="Marathi Kids Shorts AI", page_icon="🎬", layout="centered")
st.title("🎬 लहान मुलांसाठी बोधकथा Shorts मेकर")
st.write("प्रत्येक ओळीसमोर माइक दाबून तुमचा आवाज रेकॉर्ड करा आणि अचूक व्हिडिओ बनवा!")

# --- 2. SIDEBAR SETTINGS ---
st.sidebar.header("⚙️ सेटिंग्ज")
gemini_api_key = st.sidebar.text_input("तुमची Gemini API Key टाका", type="password")

art_style = st.sidebar.selectbox(
    "ॲनिमेशन स्टाईल निवडा (दररोज बदला):",
    [
        "3D Pixar Disney cute cartoon illustration, vibrant colors, expressive characters, cinematic lighting",
        "Indian traditional watercolor children storybook illustration, warm bright colors, detailed art",
        "Cute 2D vector flat animation style for kids, bright cheerful colors, clean lines",
        "Claymation stop-motion cute character style, soft studio lighting, detailed texture"
    ]
)

# --- 3. LOAD IMAGE AI MODEL (CACHED) ---
@st.cache_resource
def load_image_model():
    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sdxl-turbo",
        torch_dtype=torch.float16,
        variant="fp16"
    ).to("cuda")
    return pipe

# --- HELPER: RENDER PERFECT MARATHI SUBTITLES USING PILLOW ---
def create_marathi_subtitle_image(text, output_path, width=1080, height=1920):
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype("NotoSansDevanagari-Bold.ttf", 54)

    # Word-wrap text cleanly so it fits inside 900px width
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

    # Draw semi-transparent dark rounded box behind subtitles
    draw.rounded_rectangle(
        [(60, box_top), (width - 60, box_bottom)],
        radius=25,
        fill=(0, 0, 0, 175)
    )

    # Draw crisp yellow Marathi text with black outline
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
            stroke_fill=(0, 0, 0, 255)
        )
        y += line_height

    img.save(output_path)

# --- 4. STORY SCRIPT INPUT & AUTO-GENERATOR ---
st.subheader("पायरी १: गोष्टीच्या ओळी टाका (किंवा AI कडून नवीन गोष्ट घ्या)")

if "story_text" not in st.session_state:
    st.session_state.story_text = (
        "एका तळ्याकाठी एक छोटा बेडूक आणि एक कासव मित्र होते.\n"
        "उन्हाळ्यात तळ्याचे पाणी पूर्ण आटले आणि दोघांनाही तहान लागली.\n"
        "ते दोघे मिळून जंगलात एका खोल विहिरीजवळ पोहोचले.\n"
        "कासवाने विचार करून विहिरीत न उडी मारता बाहेरच्या पाटातून पाणी पिले.\n"
        "तात्पर्य: कोणतेही काम करण्यापूर्वी त्याचा परिणाम नक्की विचारात घ्यावा."
    )

if st.button("✨ AI कडून नवीन ५ ओळींची बोधकथा तयार करा"):
    if not gemini_api_key:
        st.warning("⚠️ कृपया आधी डाव्या बाजूला Gemini API Key टाका!")
    else:
        genai.configure(api_key=gemini_api_key)
        gemini = genai.GenerativeModel('gemini-3.5-flash-lite')
        res = gemini.generate_content(
            "Write a brand new, simple 5-line Marathi moral story (बोधकथा) for small kids. "
            "Each line must describe a clear visual scene with animals or kids, and the 5th line must start with 'तात्पर्य:'. "
            "Return ONLY the 5 lines in pure Marathi without numbering or extra text."
        )
        st.session_state.story_text = res.text.strip()

script_input = st.text_area(
    "प्रत्येक ओळ वेगळ्या ओळीवर ठेवा (४ ते ६ ओळी उत्तम):",
    value=st.session_state.story_text,
    height=170
)

lines = [line.strip() for line in script_input.split('\n') if line.strip()]

# --- 5. LINE-BY-LINE VOICE RECORDER ---
st.subheader("पायरी २: प्रत्येक ओळीचा आवाज इथेच रेकॉर्ड करा 🎙️")
st.info("प्रत्येक ओळीखालील माइक (Mic) बटण दाबून ती ओळ बोला आणि थांबवा.")

recorded_audios = {}
for idx, line in enumerate(lines):
    st.markdown(f"**ओळ {idx+1}:** {line}")
    audio_val = st.audio_input(f"🎙️ ओळ {idx+1} रेकॉर्ड करा", key=f"mic_{idx}")
    if audio_val:
        recorded_audios[idx] = audio_val
    st.divider()

# --- 6. GENERATE FINAL VIDEO ---
if st.button("🚀 रेडीमेड व्हिडिओ तयार करा"):
    if not gemini_api_key:
        st.error("⚠️ कृपया डाव्या बाजूला तुमची Gemini API Key टाका!")
    elif len(recorded_audios) < len(lines):
        st.error(f"⚠️ कृपया सर्व {len(lines)} ओळींचा आवाज माइकवर रेकॉर्ड करा! (सध्या {len(recorded_audios)} ओळी रेकॉर्ड झाल्या आहेत).")
    else:
        with st.spinner("AI इमेज मॉडेल सुरू होत आहे..."):
            sd_pipe = load_image_model()
            genai.configure(api_key=gemini_api_key)
            gemini = genai.GenerativeModel('gemini-3.5-flash-lite')

        # Generate exact visual prompts from Gemini
        st.info("१/२: प्रत्येक ओळीतील नेमक्या कृतीनुसार AI चित्रे तयार होत आहेत...")
        prompt_req = f"""
        You are an expert children's book illustrator. Read these {len(lines)} Marathi story lines:
        {json.dumps(lines, ensure_ascii=False)}

        Write {len(lines)} highly specific English image prompts (18-25 words each).
        RULES:
        1. Depict ONLY the exact characters and physical action described in THAT specific line.
        2. Make the action very clear and expressive for small kids.
        3. Style: {art_style}.
        4. No text, letters, or watermarks inside the image.
        Return ONLY a valid JSON array of {len(lines)} strings.
        """
        response = gemini.generate_content(
            prompt_req,
            generation_config=genai.GenerationConfig(response_mime_type="application/json")
        )
        image_prompts = json.loads(response.text)

        os.makedirs("scenes", exist_ok=True)
        clips = []
        progress_bar = st.progress(0)

        for i, line in enumerate(lines):
            # Save recorded voice for this exact line
            audio_path = f"scenes/voice_{i}.wav"
            with open(audio_path, "wb") as f:
                f.write(recorded_audios[i].read())

            voice_clip = AudioFileClip(audio_path)
            duration = voice_clip.duration

            # Generate visual for this exact line
            img_prompt = image_prompts[i] if i < len(image_prompts) else f"Cute children cartoon illustration, {art_style}"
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

            # Render 100% pure Marathi subtitle PNG
            sub_path = f"scenes/sub_{i}.png"
            create_marathi_subtitle_image(line, sub_path)
            sub_clip = ImageClip(sub_path).set_duration(duration)

            # Combine image, subtitles, and exact voice clip
            scene_clip = CompositeVideoClip([anim_clip, sub_clip], size=(1080, 1920)).set_audio(voice_clip)
            clips.append(scene_clip)
            progress_bar.progress((i + 1) / len(lines))

        st.info("२/२: सर्व सीन्स जोडून अंतिम व्हिडिओ तयार होत आहे...")
        final_video = concatenate_videoclips(clips, method="compose")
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
