import os
from pathlib import Path
from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    load_index_from_storage,
    Settings
)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.readers.file import PDFReader
import logging
import shutil
from pydantic import BaseModel

# Configuration des chemins
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "docs")
INDEX_DIR = os.path.join(BASE_DIR, "index")
OLLAMA_MODEL = "gemma:2b"

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QuestionRequest(BaseModel):
    question: str

def initialize_environment():
    """Vérifie que l'environnement est correctement configuré"""
    logger.info("\n" + "="*50)
    logger.info("🔍 Vérification de l'environnement")
    logger.info("="*50)
    
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(INDEX_DIR, exist_ok=True)
    logger.info(f"📁 Dossier docs: {DATA_DIR}")
    logger.info(f"📁 Dossier index: {INDEX_DIR}")
    
    if not any(Path(DATA_DIR).iterdir()):
        raise ValueError(f"Aucun fichier trouvé dans {DATA_DIR}")

def get_index():
    try:
        # Configuration du LLM
        llm = Ollama(
            model=OLLAMA_MODEL,
            temperature=0.1,
            num_ctx=1024,
            request_timeout=180.0
        )
        
        # Configuration des embeddings
        Settings.llm = llm
        Settings.embed_model = OllamaEmbedding(
            model_name=OLLAMA_MODEL,
            embed_batch_size=1
        )
        
        # Chargement ou création de l'index
        if Path(INDEX_DIR).exists() and any(Path(INDEX_DIR).iterdir()):
            logger.info("🔁 Chargement de l'index existant...")
            storage_context = StorageContext.from_defaults(persist_dir=INDEX_DIR)
            return load_index_from_storage(storage_context)
        else:
            logger.info("🛠 Création d'un nouvel index...")
            
            # Lecture du document PDF
            pdf_path = next(Path(DATA_DIR).glob("*.pdf"), None)
            if not pdf_path:
                raise ValueError("Aucun fichier PDF trouvé dans le dossier docs/")
                
            documents = PDFReader().load_data(file=pdf_path)
            index = VectorStoreIndex.from_documents(
                documents,
                show_progress=True
            )
            index.storage_context.persist(persist_dir=INDEX_DIR)
            return index
            
    except Exception as e:
        logger.error(f"❌ Erreur lors de la création de l'index: {str(e)}")
        raise

# Initialisation
try:
    initialize_environment()
    
    # Nettoyage de l'index existant si nécessaire
    if Path(INDEX_DIR).exists():
        shutil.rmtree(INDEX_DIR)
        os.makedirs(INDEX_DIR)
    
    index = get_index()
    query_engine = index.as_query_engine()
    logger.info("\n✅ Service prêt à recevoir des requêtes!")
    
except Exception as e:
    logger.error(f"\n🔥 Échec de l'initialisation: {str(e)}")
    logger.info("Solutions possibles:")
    logger.info(f"1. Vérifiez que le modèle {OLLAMA_MODEL} est installé (ollama pull {OLLAMA_MODEL})")
    logger.info("2. Placez au moins un fichier PDF dans le dossier docs/")
    logger.info("3. Vérifiez les permissions des dossiers")
    exit(1)

@app.post("/chat")
async def chat(data: QuestionRequest = Body(...)):
    try:
        question = data.question
        logger.info(f"Question reçue : {question}")

        if not question:
            raise HTTPException(status_code=400, detail="Aucune question fournie")
            
        response = query_engine.query(question)
        return {"response": str(response)}
        
    except Exception as e:
        logger.error(f"Erreur lors du traitement: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    logger.info("\n🌍 Démarrage du serveur: http://localhost:8000")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
        workers=1
    )
