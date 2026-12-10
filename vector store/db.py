import os
import sqlite3
import json
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

# Define paths
PERSIST_DIRECTORY = "chroma_db"
COLLECTION_NAME = "langchain"


def migrate_chroma_configuration(persist_directory: str) -> bool:
    """
    Migration function to fix the '_type' KeyError in ChromaDB collection configurations.

    This is a data-preserving fix - it only updates the configuration metadata
    in the SQLite database without touching the actual vectors and documents.

    This handles the case where older versions of ChromaDB stored collection
    configurations without the '_type' field, which newer versions expect.

    Args:
        persist_directory: Path to the ChromaDB persistence directory

    Returns:
        True if migration was successful or no migration needed, False otherwise
    """
    db_path = os.path.join(persist_directory, "chroma.sqlite3")

    if not os.path.exists(db_path):
        return True  # No database to migrate

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    try:
        # Get all collections
        cursor.execute('SELECT id, name, config_json_str FROM collections')
        collections = cursor.fetchall()

        migrated_count = 0
        for collection_id, name, config_json_str in collections:
            try:
                config = json.loads(config_json_str)
            except json.JSONDecodeError:
                config = {}

            # Check if '_type' is missing
            if '_type' not in config:
                print(f"Migrating collection '{name}' configuration...")

                # Build proper configuration with defaults
                # This matches the CollectionConfigurationInternal structure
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

                # Update the configuration in the database
                cursor.execute(
                    'UPDATE collections SET config_json_str = ? WHERE id = ?',
                    (json.dumps(new_config), collection_id)
                )
                migrated_count += 1

        conn.commit()

        if migrated_count > 0:
            print(f"Migrated {migrated_count} collection configuration(s)")

        return True

    except Exception as e:
        conn.rollback()
        print(f"Migration failed: {e}")
        return False
    finally:
        conn.close()


def ensure_chroma_db_compatibility():
    """
    Ensure ChromaDB database is compatible with current version.
    Runs migration if needed (data-preserving operation).
    """
    if os.path.exists(PERSIST_DIRECTORY):
        migrate_chroma_configuration(PERSIST_DIRECTORY)


# Run migration at startup to ensure database compatibility
# This must happen before any ChromaDB operations
ensure_chroma_db_compatibility()

# Use the Hugging Face embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory=PERSIST_DIRECTORY,
    embedding_function=embedding_model
)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

# Replace ChatMistralAI with ChatGroq
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

# prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
    ]
)

print("Rag system created ")

print("press 0 to exit ")

while True:
    query = input("You : ")
    if query == "0":
        break

    docs = retriever.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    response = llm.invoke(final_prompt)

    print(f"\n AI: {response.content}")