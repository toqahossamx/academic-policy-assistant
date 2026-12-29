def retrieval_experiment_view(guard=None):
    import gradio as gr
    from retrieval.api import retrieve

    gr.Markdown("## Retrieval test")
    query = gr.Textbox(label="Student question")
    rerank = gr.Checkbox(value=True, label="Use reranker")
    cutoff = gr.Slider(-10, 5, value=-6, step=1, label="Cut-off score")
    button = gr.Button("Retrieve")
    output = gr.JSON(label="Result")

    def run(question, use_reranker, min_score, request: gr.Request = None):
        if guard:  # hiding the tab does not stop a student from calling this
            guard(request)
        if not question.strip():
            return {"error": "Type a question first."}
        try:
            return retrieve(question, 1500,
                            min_score=min_score if use_reranker else None)
        except Exception as error:
            return {"error": f"Search failed: {error}"}

    button.click(run, inputs=[query, rerank, cutoff], outputs=output)