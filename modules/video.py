import os
import gradio as gr
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
import openai
import requests

# Load environment variables
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
RUNWAY_API_KEY = os.getenv("RUNWAY_API_KEY")
SYNTHESIA_API_KEY = os.getenv("SYNTHESIA_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")  # placeholder if needed

# Initialize clients
hf_client = InferenceClient(api_key=HF_TOKEN) if HF_TOKEN else None
if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

# Model registry
model_registry = {
    "Hugging Face": {
        "Tencent HunyuanVideo": "tencent/HunyuanVideo",
        "Genmo Mochi-1 Preview": "genmo/mochi-1-preview",
        "Zai-org CogVideoX-5b": "zai-org/CogVideoX-5b",
        "Wan-AI Wan2.1-T2V-1.3B": "Wan-AI/Wan2.1-T2V-1.3B",
    },
    "OpenAI": {
        "Sora": "sora"
    },
    "Google": {
        "Veo2": "veo2",
        "Veo3": "veo3"
    },
    "RunwayML Gen-2": {
        "Runway Gen-2": "runwayml-gen2"
    },
    "Synthesia IRIS": {
        "Synthesia IRIS": "synthesia-iris"
    }
}

def generate_video(prompt, selected_api, selected_model, duration):
    try:
        if selected_api == "Hugging Face":
            if not hf_client:
                return None, "Missing Hugging Face token in environment."
            model_id = model_registry[selected_api][selected_model]
            # Assuming Hugging Face has this method available
            video_url = hf_client.text_to_video(prompt, model=model_id)
            return video_url, ""

        elif selected_api == "OpenAI":
            if not OPENAI_API_KEY:
                return None, "Missing OpenAI API key in environment."
            # Example OpenAI call - assuming video generation endpoint exists
            # Adjust accordingly to actual OpenAI video generation API
            response = openai.ChatCompletion.create(
                model="gpt-4o-video",  # placeholder model name
                messages=[
                    {"role": "system", "content": "Generate a video from prompt."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1024
            )
            # Assume response includes video URL in choices[0].message.content
            video_url = response['choices'][0]['message']['content']
            return video_url, ""

        elif selected_api == "Google":
            if not GOOGLE_API_KEY:
                return None, "Missing Google API key in environment."
            # Placeholder for Google API call
            # Replace with actual API call and parameters
            return None, "Google API video generation not yet implemented."

        elif selected_api == "RunwayML Gen-2":
            if not RUNWAY_API_KEY:
                return None, "Missing RunwayML API key in environment."
            url = "https://api.runwayml.com/v1/gen2"
            headers = {"Authorization": f"Bearer {RUNWAY_API_KEY}"}
            json_data = {"prompt": prompt, "duration": duration}
            resp = requests.post(url, headers=headers, json=json_data)
            if resp.status_code == 200:
                data = resp.json()
                video_url = data.get("video_url") or data.get("url")
                return video_url, ""
            else:
                return None, f"RunwayML API error: {resp.text}"

        elif selected_api == "Synthesia IRIS":
            if not SYNTHESIA_API_KEY:
                return None, "Missing Synthesia API key in environment."
            # Placeholder for Synthesia API call
            url = "https://api.synthesia.io/v1/videos"
            headers = {"Authorization": f"Bearer {SYNTHESIA_API_KEY}"}
            json_data = {"prompt": prompt, "duration": duration}
            resp = requests.post(url, headers=headers, json=json_data)
            if resp.status_code == 200:
                data = resp.json()
                video_url = data.get("video_url") or data.get("url")
                return video_url, ""
            else:
                return None, f"Synthesia API error: {resp.text}"

        else:
            return None, f"API '{selected_api}' not supported."
    except Exception as e:
        return None, f"Error: {str(e)}"

def video_tab():
    with gr.Row():
        with gr.Column(scale=1):
            prompt_input = gr.Textbox(
                label="Enter your prompt",
                lines=5,
                value="A golden retriever surfing on ocean waves at sunset",
                interactive=True,
            )

        with gr.Column(scale=1):
            api_dropdown = gr.Dropdown(
                choices=list(model_registry.keys()),
                label="Select API",
                value="Hugging Face"
            )
            model_dropdown = gr.Dropdown(
                label="Select Model",
                interactive=True
            )
            duration_input = gr.Number(
                value=4,
                label="Duration (seconds)",
                minimum=1,
                maximum=30
            )

    generate_button = gr.Button("🎬 Generate Video")

    with gr.Column():
        video_output = gr.Video(label="Generated Video")
        error_output = gr.Textbox(visible=False)

    def update_models(selected_api):
        models = list(model_registry[selected_api].keys())
        default_model = models[0] if models else None
        return gr.update(choices=models, value=default_model)

    api_dropdown.change(fn=update_models, inputs=api_dropdown, outputs=model_dropdown)

    generate_button.click(
        fn=generate_video,
        inputs=[prompt_input, api_dropdown, model_dropdown, duration_input],
        outputs=[video_output, error_output]
    )

    return gr.Column([
        gr.Row([
            gr.Column([prompt_input], scale=1),
            gr.Column([api_dropdown, model_dropdown, duration_input], scale=1),
        ]),
        generate_button,
        video_output,
        error_output,
    ])

if __name__ == "__main__":
    demo = gr.Blocks()
    with demo:
        video_tab()
    demo.launch()
