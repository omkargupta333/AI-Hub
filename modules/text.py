import os
import gradio as gr
import requests
from dotenv import load_dotenv
import google.generativeai as genai
import openai

# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Define model list
MODELS = {
    "Groq": {
        "LLaMA 3.1 70B Instruct": "llama3-70b-8192",
        "LLaMA 3.1 8B Instruct": "llama3-8b-8192",
        "Mixtral 8x7B": "mixtral-8x7b-32768",
        "Gemma 7B IT": "gemma-7b-it",
    },
    "Google Vertex AI": {
        "gemini-2.5-flash-lite": "gemini-2.5-flash-lite",
        "gemini-2.5-flash-lite-06-17": "gemini-2.5-flash-lite-06-17",
        "gemma-1.0-12b-it": "gemma-1.0-12b-it",
        "gemma-1.0-27b-it": "gemma-1.0-27b-it",
    },
    "OpenAI": {
        "GPT-4": "gpt-4",
        "GPT-4-0314": "gpt-4-0314",
        "GPT-3.5 Turbo": "gpt-3.5-turbo",
        "Code-Davinci-002": "code-davinci-002",
        "Code-Cushman-001": "code-cushman-001"
    }
}

def generate_text(prompt, api, model_name, temperature):
    if api == "Groq":
        if not GROQ_API_KEY:
            return "❌ GROQ_API_KEY is not set in the environment."

        model_id = MODELS["Groq"].get(model_name)
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature
        }

        try:
            response = requests.post(url, headers=headers, json=payload)
            if response.status_code == 200:
                return response.json()["choices"][0]["message"]["content"]
            else:
                return f"❌ Error from Groq API: {response.status_code} {response.text}"
        except Exception as e:
            return f"❌ Exception calling Groq API: {e}"

    elif api == "Google Vertex AI":
        if not GOOGLE_API_KEY:
            return "❌ GOOGLE_API_KEY is not set in the environment."

        try:
            # Configure Google API key
            genai.configure(api_key=GOOGLE_API_KEY)
            model_id = MODELS["Google Vertex AI"].get(model_name)
            model = genai.GenerativeModel(model_id)

            # Start chat with temperature parameter
            chat = model.start_chat(parameters={"temperature": temperature})

            # Send prompt message
            response = chat.send_message(prompt)
            return response.text

        except Exception as e:
            return f"❌ Exception calling Google Gemini API: {e}"

    elif api == "OpenAI":
        if not OPENAI_API_KEY:
            return "❌ OPENAI_API_KEY is not set in the environment."

        model_id = MODELS["OpenAI"].get(model_name)
        if not model_id:
            return "❌ Invalid OpenAI model selected."

        openai.api_key = OPENAI_API_KEY

        try:
            # Chat-based models start with "gpt-"
            if model_id.startswith("gpt-"):
                response = openai.ChatCompletion.create(
                    model=model_id,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=temperature,
                )
                return response.choices[0].message.content

            else:
                # Completion style models like code-davinci-002
                response = openai.Completion.create(
                    model=model_id,
                    prompt=prompt,
                    temperature=temperature,
                    max_tokens=1024,
                    stop=None,
                )
                return response.choices[0].text.strip()

        except Exception as e:
            return f"❌ Exception calling OpenAI API: {e}"

    else:
        return "❌ Unknown API provider."


# --- Gradio UI tab for text generation ---
def text_tab():
    with gr.Column():
        gr.Markdown("## 📝 Text Generation AI")

        with gr.Row():
            # Left side: Prompt input textbox
            prompt_input = gr.Textbox(label="Prompt", placeholder="e.g. Write a story about AI in 2050", lines=4)

            # Right side: API, Model, Temperature stacked vertically
            with gr.Column(scale=1, min_width=250):
                api_dropdown = gr.Dropdown(
                    label="Select API",
                    choices=list(MODELS.keys()),
                    value="Groq"
                )
                model_dropdown = gr.Dropdown(
                    label="Select Model",
                    choices=list(MODELS["Groq"].keys()),
                    value="LLaMA 3.1 70B Instruct"
                )
                temperature = gr.Slider(
                    label="Temperature",
                    minimum=0.1,
                    maximum=1.5,
                    value=0.7,
                    step=0.1
                )

        output_box = gr.Textbox(label="Generated Text", lines=8)

        def update_model_dropdown(api_name):
            return gr.update(choices=list(MODELS[api_name].keys()), value=list(MODELS[api_name].keys())[0])

        api_dropdown.change(fn=update_model_dropdown, inputs=api_dropdown, outputs=model_dropdown)

        generate_button = gr.Button("🚀 Generate")

        generate_button.click(
            fn=generate_text,
            inputs=[prompt_input, api_dropdown, model_dropdown, temperature],
            outputs=output_box
        )


# For standalone testing
if __name__ == "__main__":
    with gr.Blocks() as demo:
        text_tab()
    demo.launch()
