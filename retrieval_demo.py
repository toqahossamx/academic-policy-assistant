import gradio as gr
from retrieval.experiment_view import retrieval_experiment_view

with gr.Blocks() as demo:
    retrieval_experiment_view()

demo.launch()