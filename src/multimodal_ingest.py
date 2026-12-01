import os, base64, cohere
import pdfplumber
from dotenv import load_dotenv

load_dotenv()
co = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY"))

def extract_layout_markdown(pdf_path: str, page_num: int = 0) -> str:
    """Reconstructs structured Markdown tables instead of flat pypdf strings."""
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_num]
        tables = page.extract_tables()
        md_blocks = [page.extract_text(layout=True) or ""]
        for tbl in tables:
            header = "| " + " | ".join(cell or "" for cell in tbl[0]) + " |"
            sep = "| " + " | ".join("---" for _ in tbl[0]) + " |"
            rows = ["| " + " | ".join(cell or "" for cell in r) + " |" for r in tbl[1:]]
            md_blocks.append("\n".join([header, sep, *rows]))
        return "\n\n".join(md_blocks)

def embed_multimodal_page(image_path: str):
    """Generates a unified vision-language embedding via Cohere embed-v4.0."""
    with open(image_path, "rb") as img_f:
        b64_img = base64.b64encode(img_f.read()).decode("utf-8")
    data_uri = f"data:image/png;base64,{b64_img}"

    res = co.embed(
        model="embed-v4.0",
        input_type="image",
        images=[data_uri],
        embedding_types=["float"]
    )
    return res.embeddings.float_[0]

def answer_financial_query(query: str, md_context: str, page_png_uri: str) -> str:
    """Queries Cohere Command A with both structured Markdown table & page image."""
    res = co.chat(
        model="command-a-03-2025",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": f"Structured Table Context:\n{md_context}\n\nQuestion: {query}"},
                {"type": "image_url", "image_url": {"url": page_png_uri}}
            ]
        }],
        temperature=0.0
    )
    return res.message.content[0].text