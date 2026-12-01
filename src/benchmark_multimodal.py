import os, cohere
from dotenv import load_dotenv

load_dotenv()
co = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY"))

if __name__ == "__main__":
    md_doc = open("data/aurelia_10q_page14.md").read()
    q = "What was Aurelia Capital's Q3 2026 Cloud Infra ARR and GAAP Operating Margin?"
    res = co.chat(
        model="command-a-03-2025",
        messages=[{"role": "user", "content": f"Context:\n{md_doc}\n\nQuestion: {q}"}],
        temperature=0.0
    )
    print("ANSWER:", res.message.content[0].text)
