import os
import requests
from PIL import Image
from io import BytesIO
import base64
from dotenv import load_dotenv
import gradio as gr

# Load environment variables
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")

# === API Model Configurations ===

# Hugging Face Models
HF_MODELS = {
    "FLUX.1 Schnell (Open Source ✅)": "black-forest-labs/FLUX.1-schnell",
    "FLUX.1 Dev ": "black-forest-labs/FLUX.1-dev",
    "Stable Diffusion XL": "stabilityai/stable-diffusion-xl-base-1.0",
    "Stable Diffusion 3.5 Large": "stabilityai/stable-diffusion-3.5-large"
}

# OpenAI Models (placeholder)
OPENAI_MODELS = {
    "DALL·E 3": "dall-e-3",
    "DALL·E 2": "dall-e-2"
}

# Gemini Models (placeholder)
GEMINI_MODELS = {
    "Gemini Vision Pro": "gemini-vision-pro"
}

ALL_IMAGE_APIS = {
    "Hugging Face": HF_MODELS,
    "OpenAI": OPENAI_MODELS,
    "Gemini": GEMINI_MODELS
}

# === Image Generation Functions ===

def generate_image(prompt, api, model_label):
    if api == "Hugging Face":
        if not HF_TOKEN:
            return "❌ HF_TOKEN not set in environment."

        model_id = ALL_IMAGE_APIS[api].get(model_label)
        if not model_id:
            return "❌ Invalid model selected for Hugging Face."

        headers = {
            "Authorization": f"Bearer {HF_TOKEN}",
            "Content-Type": "application/json"
        }

        payload = {
            "inputs": prompt,
            "parameters": {
                "width": 512,
                "height": 512,
                "guidance_scale": 7.5,
                "num_inference_steps": 50
            }
        }

        response = requests.post(
            f"https://api-inference.huggingface.co/models/{model_id}",
            headers=headers,
            json=payload
        )

        if response.status_code == 200:
            try:
                return Image.open(BytesIO(response.content))
            except Exception:
                try:
                    response_json = response.json()
                    if isinstance(response_json, list) and 'generated_image' in response_json[0]:
                        img_b64 = response_json[0]['generated_image'].split(",")[1]
                    elif isinstance(response_json, dict) and 'images' in response_json:
                        img_b64 = response_json['images'][0].split(",")[1]
                    else:
                        return "❌ Unexpected response format from Hugging Face API."

                    img_data = base64.b64decode(img_b64)
                    return Image.open(BytesIO(img_data))
                except Exception as e:
                    return f"❌ Error decoding image fallback: {str(e)}"
        else:
            try:
                error = response.json().get("error", "Unknown error")
            except:
                error = f"Status code: {response.status_code}"
            return f"❌ Hugging Face API Error: {error}"

    elif api == "OpenAI":
        return "❌ OpenAI image generation not implemented yet."

    elif api == "Gemini":
        return "❌ Gemini image generation not implemented yet."

    else:
        return "❌ Unknown API selected."


# === Gradio UI ===

def image_tab():
    with gr.Column():
        gr.Markdown("## 🖼️ Image Generation")

        with gr.Row():
            prompt_input = gr.Textbox(
                label="Prompt",
                placeholder="e.g. A fantasy landscape with glowing mushrooms",
                lines=4
            )

            with gr.Column():
                api_dropdown = gr.Dropdown(
                    label="Select API",
                    choices=list(ALL_IMAGE_APIS.keys()),
                    value="Hugging Face"
                )
                model_dropdown = gr.Dropdown(
                    label="Select Model",
                    choices=list(HF_MODELS.keys()),
                    value=list(HF_MODELS.keys())[0]
                )

        generate_button = gr.Button("Generate Image")
        image_output = gr.Image(type="pil", label="Generated Image")

        def update_model_choices(selected_api):
            models = list(ALL_IMAGE_APIS[selected_api].keys())
            return gr.update(choices=models, value=models[0] if models else None)

        api_dropdown.change(update_model_choices, inputs=api_dropdown, outputs=model_dropdown)

        generate_button.click(
            fn=generate_image,
            inputs=[prompt_input, api_dropdown, model_dropdown],
            outputs=image_output
        )


# For standalone testing
if __name__ == "__main__":
    with gr.Blocks() as demo:
        image_tab()
    demo.launch()
