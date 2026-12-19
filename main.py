
import os
import json

from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel
import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq
from dotenv import load_dotenv
from ultralytics import YOLO

from PIL import Image
from io import BytesIO

# ==========================================
# 1. CONFIGURATION GROQ
# ==========================================

load_dotenv()

groq_client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "qwen/qwen3.8-27b"
)


# Fonction commune pour envoyer un prompt à Groq
def ask_groq(prompt: str) -> str:

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=4096
    )

    return response.choices[0].message.content


# ==========================================
# 2. CHARGEMENT DU MODELE YOLO
# ==========================================

yolo_model = YOLO(
    r"C:\Users\Hp\runs\detect\train-3\weights\best.pt"
)


# ==========================================
# 3. CONFIGURATION CHROMADB
# ==========================================

chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="documents_db"
)


# ==========================================
# 4. MODELE D'EMBEDDING
# ==========================================

embedding_model = SentenceTransformer(
    "BAAI/bge-m3"
)


# ==========================================
# 5. CONFIGURATION FASTAPI
# ==========================================

app = FastAPI()


class AnalyzeRequest(BaseModel):
    text: str


class SearchRequest(BaseModel):
    question: str


class RiskRequest(BaseModel):
    text: str


splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=30
)


# ==========================================
# 6. ACCUEIL
# ==========================================

@app.get("/")
def Acceuil():
    return {
        "message": "Bienvenue chez FastAPI"
    }


# ==========================================
# 7. ANALYSE SIMPLE
# ==========================================

@app.post("/api/ai/analyze")
def analyze(request: AnalyzeRequest):

    return {
        "message": "Text recu",
        "text": request.text
    }


# ==========================================
# 8. UPLOAD ET INDEXATION PDF
# ==========================================

@app.post("/api/ai/upload")
async def upload(
    file: UploadFile = File(...),
    document_id: int = Form(...)
):

    content = await file.read()

    document = pymupdf.open(
        stream=content,
        filetype="pdf"
    )
    

    pages = []

    for page_number, page in enumerate(document, start=1):

        page_text = page.get_text()

        if page_text.strip():
            pages.append({
                "page": page_number,
                "text": page_text
            })

    chunks = []

    for page in pages:

        chunks_page = splitter.split_text(page["text"])

        for chunk in chunks_page:
            chunks.append({
                "page": page["page"],
                "chunk": chunk
            })

    texts = [
        chunk["chunk"]
        for chunk in chunks
    ]

    if not texts:
        document.close()
        return {
            "filename": file.filename,
            "message": "Aucun texte exploitable trouvé dans le PDF",
            "number_of_chunks": 0
        }

    embedding = embedding_model.encode(texts)

    metadatas = [
        {
            "page": chunk["page"],
            "filename": file.filename,
            "document_id": document_id
        }
        for chunk in chunks
    ]

    ids = [
        f"{file.filename}_{document_id}_{i}"
        for i in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embedding.tolist(),
        metadatas=metadatas
    )

    document.close()

    return {
        "filename": file.filename,
        "number_of_chunks": len(chunks),
        "number_of_embedding": len(embedding),
        "metadatas": metadatas
    }


# ==========================================
# 9. RECHERCHE DOCUMENTAIRE (RAG)
# ==========================================

@app.post("/api/ai/search")
def search(request: SearchRequest):

    question_embedding = embedding_model.encode(
        [request.question]
    )

    results = collection.query(
        query_embeddings=question_embedding.tolist(),
        n_results=3
    )

    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]

    context = "\n\n".join(
        f"{chunks[i]}\nSource: {metadatas[i]['filename']} page: {metadatas[i]['page']}"
        for i in range(len(chunks))
    )

    prompt = f"""
Tu es un assistant spécialisé dans les projets BTP.

Réponds à la question uniquement à partir des informations
présentes dans le contexte fourni.

Si l'information n'est pas présente dans le contexte,
dis que l'information n'a pas été trouvée.

Contexte :
{context}

Question :
{request.question}
"""

    # APPEL GROQ
    response = ask_groq(prompt)

    return {
        "question": request.question,
        "answer": response,
        "metadata": metadatas
    }


# ==========================================
# 10. ANALYSE DES RISQUES
# ==========================================

@app.post("/api/ai/analyzer")
def analyze_risk(document_id: int):

    result = collection.get(
        where={"document_id": document_id}
    )

    chunks = result["documents"]
    metadatas = result["metadatas"]

    context = "\n\n".join(
        f"{chunks[i]}\nSource: {metadatas[i]['filename']} page: {metadatas[i]['page']}"
        for i in range(len(chunks))
    )

    prompt = f"""
Tu es un expert en analyse des risques dans les projets BTP.

Ta mission est d'analyser le document fourni ci-dessous et
d'identifier uniquement les risques réellement présents dans son contenu.

Ne déduis pas de risques qui ne sont pas justifiés par le texte.

Pour chaque risque identifié, indique :

- title
- type
- severity
- description
- suggested_action
- source
- page

IMPORTANT :

Pour "source", utilise uniquement le nom du fichier indiqué dans le contexte.

Pour "page", utilise uniquement le numéro de page indiqué dans le contexte.

Ne jamais inventer une source ou un numéro de page.

Chaque risque doit être associé à la page où l'information justifiant
ce risque apparaît.

Les valeurs possibles pour severity sont :
LOW, MEDIUM, HIGH.

Retourne UNIQUEMENT un JSON valide.
Ne mets aucun texte avant ou après le JSON.
Ne mets pas de ```json.

Format obligatoire :

{{
    "risks": [
        {{
            "title": "...",
            "type": "...",
            "severity": "HIGH",
            "description": "...",
            "suggested_action": "...",
            "source": "...",
            "page": 3
        }}
    ]
}}

Si aucun risque n'est identifié, retourne :

{{
    "risks": []
}}

Voici le contenu du document à analyser :

{context}
"""

    # APPEL GROQ
    content = ask_groq(prompt)

    content = content.replace("```json", "")
    content = content.replace("```", "")
    content = content.strip()

    results = json.loads(content)

    return {
        "analysis": results
    }


# ==========================================
# 11. DETECTION DES INCOHERENCES
# ==========================================

@app.post("/api/ai/incoherance")
def analyze_incoherence(
    document1_id: int,
    document2_id: int
):

    result1 = collection.get(
        where={"document_id": document1_id}
    )

    result2 = collection.get(
        where={"document_id": document2_id}
    )

    texts1 = result1["documents"]
    texts2 = result2["documents"]

    metadatas1 = result1["metadatas"]
    metadatas2 = result2["metadatas"]

    context1 = "\n\n".join(
        f"Texte : {texts1[i]} "
        f"Source : {metadatas1[i]['filename']} "
        f"Page : {metadatas1[i]['page']}"
        for i in range(len(texts1))
    )

    context2 = "\n\n".join(
        f"Texte : {texts2[i]} "
        f"Source : {metadatas2[i]['filename']} "
        f"Page : {metadatas2[i]['page']}"
        for i in range(len(texts2))
    )

    prompt = f"""
Tu es un expert en analyse documentaire dans les projets BTP.

Ta mission est de comparer les deux documents fournis et de détecter
les incohérences entre leurs informations.

Une incohérence peut être par exemple :
- une date différente
- une quantité différente
- un prix différent
- un délai différent
- une spécification technique différente
- une valeur différente
- deux informations qui se contredisent
- une information incompatible entre les deux documents

IMPORTANT :

Une information présente dans un seul document mais absente de l'autre
n'est PAS forcément une incohérence.

Tu dois signaler uniquement les contradictions réellement présentes
entre les deux documents.

Pour chaque incohérence trouvée, indique :

- title : titre court de l'incohérence
- type : type d'incohérence
- severity : niveau de gravité
- description : explication claire de la contradiction
- suggested_action : action recommandée
- sources : les sources des deux informations contradictoires

Les valeurs possibles pour severity sont :
LOW, MEDIUM, HIGH.

IMPORTANT POUR LES SOURCES :

Tu dois utiliser uniquement les fichiers et pages présents dans
le contexte fourni.

Ne jamais inventer un nom de fichier.

Ne jamais inventer un numéro de page.

Pour chaque incohérence, indique les deux sources qui montrent
la contradiction.

Retourne UNIQUEMENT un JSON valide.

Ne mets aucun texte avant ou après le JSON.

Ne mets pas de ```json.

Format obligatoire :

{{
    "incoherences": [
        {{
            "title": "...",
            "type": "...",
            "severity": "HIGH",
            "description": "...",
            "suggested_action": "...",
            "sources": [
                {{
                    "filename": "...",
                    "page": 1
                }},
                {{
                    "filename": "...",
                    "page": 2
                }}
            ]
        }}
    ]
}}

Si aucune incohérence n'est trouvée, retourne :

{{
    "incoherences": []
}}

DOCUMENT 1 :

{context1}

DOCUMENT 2 :

{context2}
"""

    # APPEL GROQ
    res1 = ask_groq(prompt)

    res1 = res1.replace("```json", "")
    res1 = res1.replace("```", "")
    res1 = res1.strip()

    res = json.loads(res1)

    return {
        "analysis": res
    }


# ==========================================
# 12. CHAT IA
# ==========================================

@app.post("/api/ai/chat")
def chat(request: SearchRequest):

    # APPEL GROQ
    response = ask_groq(request.question)

    return {
        "question": request.question,
        "answer": response
    }

@app.post("/api/yolo")
def Obj_detection(file : UploadFile= File(...)):

    class_names=[]
    #lire le contenu binaire du fichier
    content = file.file.read()
    
    #transforme donnees binaire en fichier dans memoire et use Image pour manipuler limage
    image = Image.open(BytesIO(content)).convert("RGB")
    results = yolo_model(image, conf=0.05)

    for result in results:

     print("detections : ")

     for box in result.boxes:
        class_id=int(box.cls[0])
        confidence=float(box.conf[0])
        
        class_name=result.names[class_id]

        print("class_name : ",class_name, " confidence : ",confidence)
        class_names.append(class_name)
     result.save()
    prompt=f"""
            Tu es un expert en sécurité et prévention des risques sur les chantiers de construction (BTP).

    Je vais te fournir une liste de classes détectées par un modèle YOLO lors de l'analyse d'une photo de chantier.

    Ta mission est d'identifier UNIQUEMENT les classes qui représentent un risque ou un problème de sécurité.

    Règles obligatoires :
    - Génère un avertissement uniquement pour les classes indiquant une absence ou un défaut d'équipement de protection individuelle (EPI), par exemple : no_helmet, no_safety_vest, no_gloves, no_boots.
    - Ne génère aucun avertissement pour les équipements présents et correctement détectés, comme helmet, safety_vest, gloves, boots.
    - Ignore également les classes générales comme person.
    - Pour chaque classe représentant un risque, explique le danger potentiel et donne une recommandation concrète.
    - Ne génère qu'un seul avertissement par classe distincte.
    - N'invente jamais une classe ou un risque qui ne figure pas dans la liste.
    - Si aucune classe dangereuse n'est détectée, indique : "Aucun risque de sécurité identifié parmi les classes détectées."

    Retourne uniquement les avertissements sous forme de chaînes de caractères en français.
    Ne retourne ni JSON, ni Markdown, ni introduction, ni conclusion.

    Classes détectées :
    {class_names}
    """
    print(yolo_model.names)
    response=ask_groq(prompt)
    
    return{
        "Listes d'avertissements : ":response
    }
    


     