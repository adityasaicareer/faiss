from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from fastapi.middleware.cors import CORSMiddleware

app=FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
model = SentenceTransformer("all-MiniLM-L6-v2")

class TextInput(BaseModel):
    text: str

@app.post("/embed")
def embed_text(data: TextInput):
    print(f"Received {data.text}")
    embeding=model.encode(data.text)
    return {
        "text":data.text,
        "length":len(embeding),
        "embeding":embeding.tolist()
    }

@app.get("/")
def homepage():
    return "This is a Home page"