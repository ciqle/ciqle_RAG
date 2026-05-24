"""Gradio web UI for the Confluence RAG system."""
import gradio as gr

from src.rag.chain import RAGChain

_chain: RAGChain | None = None


def _get_chain() -> RAGChain:
    global _chain
    if _chain is None:
        _chain = RAGChain()
    return _chain


def _rag_query(question: str, top_k: int) -> tuple[str, list[list]]:
    """Call RAGChain.query and return (answer, sources_table)."""
    if not question.strip():
        return "请输入问题。", []
    try:
        response = _get_chain().query(question, top_k=int(top_k))
        sources_table = [
            [s["title"], s["url"], round(s["score"], 4)]
            for s in response.sources
        ]
        return response.answer, sources_table
    except Exception as exc:
        return f"❌ 错误: {exc}", []


def _vector_search(question: str, top_k: int) -> list[list]:
    """Call RAGChain.search_only and return results table."""
    if not question.strip():
        return []
    try:
        results = _get_chain().search_only(question, top_k=int(top_k))
        return [
            [r.title, r.url, round(r.score, 4), r.text[:200]]
            for r in results
        ]
    except Exception as exc:
        return [[f"❌ 错误: {exc}", "", 0.0, ""]]


def create_demo() -> gr.Blocks:
    """Build and return the Gradio Blocks application."""
    with gr.Blocks(title="Confluence RAG") as demo:
        gr.Markdown("# 📚 Confluence RAG 系统")

        with gr.Tab("RAG 问答"):
            with gr.Row():
                with gr.Column(scale=3):
                    q_input = gr.Textbox(
                        label="问题",
                        placeholder="请输入您的问题…",
                        lines=2,
                    )
                with gr.Column(scale=1):
                    q_topk = gr.Slider(
                        minimum=1, maximum=10, value=5, step=1,
                        label="Top-K",
                    )
            q_btn = gr.Button("提交", variant="primary")
            q_answer = gr.Textbox(label="回答", lines=6, interactive=False)
            q_sources = gr.Dataframe(
                headers=["Title", "URL", "Score"],
                label="来源",
                interactive=False,
            )
            q_btn.click(
                fn=_rag_query,
                inputs=[q_input, q_topk],
                outputs=[q_answer, q_sources],
                show_progress=True,
            )

        with gr.Tab("向量搜索"):
            with gr.Row():
                with gr.Column(scale=3):
                    s_input = gr.Textbox(
                        label="搜索词",
                        placeholder="请输入搜索词…",
                        lines=2,
                    )
                with gr.Column(scale=1):
                    s_topk = gr.Slider(
                        minimum=1, maximum=20, value=10, step=1,
                        label="Top-K",
                    )
            s_btn = gr.Button("搜索", variant="primary")
            s_results = gr.Dataframe(
                headers=["Title", "URL", "Score", "Preview"],
                label="搜索结果",
                interactive=False,
            )
            s_btn.click(
                fn=_vector_search,
                inputs=[s_input, s_topk],
                outputs=[s_results],
                show_progress=True,
            )

    return demo


def launch_demo(share: bool = False, port: int = 7860) -> None:
    """Launch the Gradio demo on the given port."""
    demo = create_demo()
    demo.launch(server_port=port, share=share)
