import gradio as gr  # type: ignore
from modules.image import image_tab
from modules.text import text_tab
from modules.codegen import code_tab
from modules.video import video_tab
from modules.music import music_tab  

def create_app():
    with gr.Blocks() as demo:
        gr.Markdown(" AI Multi‑Modal Application")

        # === Tabs ===
        with gr.Tab("Image Generation"):
            image_tab()

        with gr.Tab("Text Generation"):
            text_tab()

        with gr.Tab("Code Generation"):
            code_tab()

        with gr.Tab("Video Generation"):
            video_tab()

        with gr.Tab("Music Generation"):
            music_tab()

    return demo

if __name__ == "__main__":
    app = create_app()
    app.launch(share=True)
