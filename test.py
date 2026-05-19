import gradio as gr
import ollama

def caption_image(image):
    response = ollama.chat(
        model='qwen3.5:cloud',  # ✅ cloud model
        messages=[
            {
                'role': 'user',
                'content': 'Describe this image in one sentence.',
                'images': [image]
            }
        ]
    )
    return response['message']['content']


iface = gr.Interface(
    fn=caption_image,
    inputs=gr.Image(type="filepath"),
    outputs="text",
    title="🧠 Image Captioning (Ollama Cloud)"
)

iface.launch()