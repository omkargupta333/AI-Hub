# music.py

import os
import gradio as gr
from dotenv import load_dotenv
from transformers import pipeline
import torch
import numpy as np

load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN", None)

# Auth dictionary for HF token
auth = {"use_auth_token": HF_TOKEN} if HF_TOKEN else {}

VOICE_MODELS = [
    "suno/bark-small",
    "facebook/mms-tts-eng"
]
MUSIC_MODELS = [
    "facebook/musicgen-small",
    "facebook/musicgen-medium"
]

PRESET_PROMPTS = [
    "Chill lofi beat with vinyl crackle",
    "Energetic EDM festival anthem",
    "Cinematic orchestral score with strings and brass",
    "Relaxing ambient music with nature sounds",
    "Jazz quartet with saxophone solo",
    "Aggressive rock with electric guitars and drums",
    "Dreamy synth-pop with female vocals"
]

# Cache the pipelines so they're loaded once
tts_pipelines = {}
music_pipelines = {}

def get_tts_pipeline(model_name):
    if model_name not in tts_pipelines:
        tts_pipelines[model_name] = pipeline(
            task="text-to-speech",
            model=model_name,
            **auth,
            device=0 if torch.cuda.is_available() else -1
        )
    return tts_pipelines[model_name]

def get_music_pipeline(model_name):
    if model_name not in music_pipelines:
        music_pipelines[model_name] = pipeline(
            task="text-to-audio",
            model=model_name,
            **auth,
            device=0 if torch.cuda.is_available() else -1
        )
    return music_pipelines[model_name]

def call_tts(text, model_name):
    pipe = get_tts_pipeline(model_name)
    output = pipe(text)

    # output["audio"] can be either a np.ndarray or a file path string
    audio_data = output["audio"]
    sampling_rate = output.get("sampling_rate", 16000)  # default 16kHz if missing

    # If audio_data is a path (string), just return path (Gradio handles it)
    if isinstance(audio_data, str):
        return audio_data

    # If audio_data is list, convert to numpy array
    if isinstance(audio_data, list):
        audio_data = np.array(audio_data)

    # Return tuple (samples, sampling_rate)
    return (audio_data, sampling_rate)

def call_music(text, model_name, max_tokens):
    pipe = get_music_pipeline(model_name)
    output = pipe(text, forward_params={"max_new_tokens": max_tokens})

    # output["audio"] is typically a list of audio arrays; take first
    audio_list = output["audio"]
    sampling_rate = output.get("sampling_rate", 16000)

    if not audio_list:
        # Return None or empty audio if generation failed
        return None

    audio_data = audio_list[0]

    # If audio_data is list, convert to numpy array
    if isinstance(audio_data, list):
        audio_data = np.array(audio_data)

    return (audio_data, sampling_rate)

def music_tab():
    with gr.Column():
        gr.Markdown("## Free Voice and Music Generation using Hugging Face Models")

        with gr.Tab("Voice Synthesis"):
            text_in = gr.Textbox(label="Text to Speak", lines=3, value="Hello, world!")
            voice_model = gr.Dropdown(label="Voice Model", choices=VOICE_MODELS, value=VOICE_MODELS[0])
            tts_button = gr.Button("Generate Voice")
            tts_audio = gr.Audio(label="Audio Output")
            tts_button.click(fn=call_tts, inputs=[text_in, voice_model], outputs=tts_audio)

        with gr.Tab("Text to Music"):
            gr.Markdown("### Choose a preset prompt or write your own music description")

            preset_prompt = gr.Dropdown(label="Preset Prompt", choices=[""] + PRESET_PROMPTS, value="")
            custom_prompt = gr.Textbox(label="Custom Prompt (optional)", lines=2)
            music_model = gr.Dropdown(label="Music Model", choices=MUSIC_MODELS, value=MUSIC_MODELS[0])
            length_input = gr.Slider(label="Max New Tokens", minimum=256, maximum=2048, step=256, value=512)
            music_button = gr.Button("Generate Music")
            music_audio = gr.Audio(label="Music Audio Output")

            def merged_prompt(preset, custom):
                return custom.strip() if custom.strip() else preset

            music_button.click(
                fn=lambda p, c, m, l: call_music(merged_prompt(p, c), m, l),
                inputs=[preset_prompt, custom_prompt, music_model, length_input],
                outputs=music_audio
            )
