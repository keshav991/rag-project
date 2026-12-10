#load pdf
#split into chunks
#create the embeddings
#store the chroma
import sqlite3
import json
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
load_dotenv()


def migrate_chroma_configuration(persist_directory: str) -> bool:
    """
    Migration function to fix the '_type' KeyError in ChromaDB collection configurations.

    This is a data-preserving fix - it only updates the configuration metadata
    in the SQLite database without touching the actual vectors and documents.
    """
    db_path = os.path.join(persist_directory, "chroma.sqlite3")

    if not os.path.exists(db_path):
        return True  # No database to migrate

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    try:
        cursor.execute('SELECT id, name, config_json_str FROM collections')
        collections = cursor.fetchall()

        for collection_id, name, config_json_str in collections:
            try:
                config = json.loads(config_json_str)
            except json.JSONDecodeError:
                config = {}

            if '_type' not in config:
                print(f"Migrating collection '{name}' configuration...")

                new_config = {
                    "_type": "CollectionConfigurationInternal",
                    "hnsw_configuration": {
                        "_type": "HNSWConfigurationInternal",
                        "space": "l2",
                        "ef_construction": 100,
                        "ef_search": 100,
                        "M": 16,
                        "num_threads": 20,
                        "batch_size": 100,
                        "sync_threshold": 1000,
                        "resize_factor": 1.2
                    }
                }

                cursor.execute(
                    'UPDATE collections SET config_json_str = ? WHERE id = ?',
                    (json.dumps(new_config), collection_id)
                )

        conn.commit()
        return True

    except Exception as e:
        conn.rollback()
        print(f"Migration failed: {e}")
        return False
    finally:
        conn.close()


# Run migration before creating/updating the database
if os.path.exists("chroma_db"):
    migrate_chroma_configuration("chroma_db")

#load pdf
data = PyPDFLoader("document loaders/deeplearning.pdf")
docs = data.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = splitter.split_documents(docs)
embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embeddings_model,
    persist_directory="chroma_db"
)