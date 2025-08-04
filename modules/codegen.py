# codegen.py

import os
import requests
from dotenv import load_dotenv
import gradio as gr
import openai

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Groq LLaMA code models
GROQ_MODELS = {
    "LLaMA 3.1 70B Instruct": "llama3-70b-8192",
    "LLaMA 3.1 8B Instruct": "llama3-8b-8192",
    "Mixtral 8x7B": "mixtral-8x7b-32768",
    "Gemma 7B IT": "gemma-7b-it",
}

# OpenRouter code models
OPENROUTER_MODELS = {
    "CodeLlama 34B Instruct": "codellama/CodeLlama-34B-Instruct-hf",
    "Phind CodeLlama 34B v2": "Phind/Phind-CodeLlama-34B-v2",
    "DeepSeek Coder 6.7B Instruct": "deepseek-ai/deepseek-coder-6.7b-instruct",
    "WizardCoder 15B v1.0": "WizardLM/WizardCoder-15B-V1.0",
    "OpenChat 7B": "openchat/openchat-7b"
}

# OpenAI models for code generation
OPENAI_MODELS = {
    "GPT-4": "gpt-4",
    "GPT-4-0314": "gpt-4-0314",
    "GPT-3.5 Turbo": "gpt-3.5-turbo",
    "Code-Davinci-002": "code-davinci-002",
    "Code-Cushman-001": "code-cushman-001"
}

ALL_APIS = {
    "Groq": GROQ_MODELS,
    "OpenRouter": OPENROUTER_MODELS,
    "OpenAI": OPENAI_MODELS,
}

def generate_code(prompt, api, model_name, temperature):
    if api == "Groq":
        if not GROQ_API_KEY:
            return "❌ GROQ_API_KEY not set in environment."

        model_id = GROQ_MODELS.get(model_name)
        if not model_id:
            return "❌ Invalid model selected for Groq."

        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": prompt}
            ],
            "temperature": temperature
        }

        try:
            response = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload)
            if response.status_code == 200:
                return response.json()["choices"][0]["message"]["content"]
            else:
                return f"❌ Groq API error: {response.status_code} {response.text}"
        except Exception as e:
            return f"❌ Exception calling Groq API: {e}"

    elif api == "OpenRouter":
        if not OPENROUTER_API_KEY:
            return "❌ OPENROUTER_API_KEY not set in environment."

        model_id = OPENROUTER_MODELS.get(model_name)
        if not model_id:
            return "❌ Invalid model selected for OpenRouter."

        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://openrouter.ai/",
            "X-Title": "CodeGenApp"
        }
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": prompt}
            ],
            "temperature": temperature
        }

        try:
            response = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload)
            if response.status_code == 200:
                return response.json()["choices"][0]["message"]["content"]
            else:
                return f"❌ OpenRouter API error: {response.status_code} {response.text}"
        except Exception as e:
            return f"❌ Exception calling OpenRouter API: {e}"

    elif api == "OpenAI":
        if not OPENAI_API_KEY:
            return "❌ OPENAI_API_KEY not set in environment."

        model_id = OPENAI_MODELS.get(model_name)
        if not model_id:
            return "❌ Invalid model selected for OpenAI."

        openai.api_key = OPENAI_API_KEY

        try:
            # For chat-based models:
            if model_id.startswith("gpt-"):
                response = openai.ChatCompletion.create(
                    model=model_id,
                    messages=[
                        {"role": "system", "content": "You are a helpful coding assistant."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=temperature
                )
                return response.choices[0].message.content
            else:
                # For completion-style models (like code-davinci-002)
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
        return "❌ Unknown API selected."

# Gradio UI for code generation tab
def code_tab():
    with gr.Column():
        gr.Markdown("## Code Generation")

        with gr.Row():
            prompt_input = gr.Textbox(label="Prompt", placeholder="Write a Python function to merge two dictionaries.", lines=4)
            with gr.Column():
                api_dropdown = gr.Dropdown(label="Select API", choices=list(ALL_APIS.keys()), value="Groq")
                model_dropdown = gr.Dropdown(label="Select Model", choices=list(GROQ_MODELS.keys()), value="LLaMA 3.1 70B Instruct")
                temperature = gr.Slider(label="Temperature", minimum=0.1, maximum=1.5, value=0.7, step=0.1)

        output_box = gr.Textbox(label="Generated Code", lines=12)

        def update_model_choices(api_name):
            models = list(ALL_APIS.get(api_name, {}).keys())
            return gr.update(choices=models, value=models[0] if models else None)

        api_dropdown.change(update_model_choices, inputs=api_dropdown, outputs=model_dropdown)

        generate_button = gr.Button("Generate")

        generate_button.click(
            fn=generate_code,
            inputs=[prompt_input, api_dropdown, model_dropdown, temperature],
            outputs=output_box
        )

# For standalone testing
if __name__ == "__main__":
    with gr.Blocks() as demo:
        code_tab()
    demo.launch()
