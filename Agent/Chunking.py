import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI , OpenAIEmbeddings
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
import re
import json
from typing import List, Dict, Any, Literal, Union
import hashlib
import fitz  # PyMuPDF
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser


load_dotenv()
# --- Configuration ---

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY environment variable not set.")

llm = ChatOpenAI( model="o3" )
json_llm = ChatOpenAI( temperature=0, model="gpt-4o", model_kwargs={"response_format": {"type": "json_object"}} )

# Initialize embeddings model
embeddings_model = OpenAIEmbeddings(model='text-embedding-3-small')

# ==============================================================================
# PART 1: ROBUST STRUCTURAL DEFINITIONS
# ==============================================================================
class TextBlock(BaseModel):
    block_type: Literal["text"] = "text"
    content: str = Field(..., description="The full text content of the block.")

class TableBlock(BaseModel):
    block_type: Literal["table"] = "table"
    markdown_content: str = Field(..., description="The complete table formatted as a Markdown string.")
    caption: str = Field(default="", description="An optional caption associated with the table.")

class ImageCaptionBlock(BaseModel):
    block_type: Literal["image_caption"] = "image_caption"
    caption: str = Field(..., description="The text of the image caption.")

class DocumentStructure(BaseModel):
    document_title: str = Field(..., description="The main title of the document.")
    blocks: List[Union[TextBlock, TableBlock, ImageCaptionBlock]] = Field(..., description="A list of all structural blocks in the document.")

# ==============================================================================
# PART 2: MASTER STRUCTURING AGENT
# ==============================================================================
def structure_document_agent(raw_text: str) -> Dict:

    global g_metadata
    g_metadata = extract_keywords_json(raw_text)

    print("--- Running Master Document Structuring Agent (This may take a moment)... ---")
    parser_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are an expert document analysis system. Your task is to parse raw text and convert it into a structured JSON object according to the provided schema. Preserve all content and headings (with their markdown prefixes like '##'). Your entire output must be only the JSON object.\n\nJSON Schema: {schema}"),
            ("human", "Please process the following document content:\n\n---\n\n{document_text}"),
        ]
    )
    chain = parser_prompt | json_llm | JsonOutputParser()
    return chain.invoke({
        "schema": json.dumps(DocumentStructure.model_json_schema(), indent=2),
        "document_text": raw_text
    })

# ==============================================================================
# PART 3: SPECIALIZED WORKER AGENTS
# ==============================================================================
def create_base_metadata(source_doc: str, title: str, path: List[str]) -> Dict[str, Any]:
    """
    Crée les métadonnées de base compatibles avec ChromaDB.
    Convertit les listes et dictionnaires en chaînes JSON.
    """
    return {
        "document_source": source_doc, 
        "document_title": title, 
        "hierarchical_path": json.dumps(path),
        "hierarchical_path_readable": " > ".join(path),
        "data_type": "", 
        "content_specific": "{}",
        "source_filename": os.path.basename(source_doc)
    }

def extract_keywords_json(text: str) -> str:
    """
    Calls the LLM to extract keywords from `text` and returns them
    as a JSON-encoded array of strings.
    """
    # 1. Build the prompt
    kw_prompt = ChatPromptTemplate.from_template(
         "You are a data analysis expert. Extract the key words "
         "extract the most important informations that we need to indentify a unique file and not confuse it with another "
         "from the following content and return them as a JSON array of strings:\n\n{content}"
    )
    chain = kw_prompt | llm | StrOutputParser()

    # 2. Invoke the LLM
    raw = chain.invoke({"content": text})

    # 3. Try to parse valid JSON array
    try:
        keywords = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: split on commas/newlines
        parts = re.split(r"[,\n]+", raw)
        keywords = [p.strip() for p in parts if p.strip()]

    # 4. Return as JSON string
    return json.dumps(keywords)
    
    
def process_text_block(block: TextBlock, base_meta: Dict) -> List[Dict]:
    print("---Running text block agent ---")
    if not block.content.strip(): 
        return []
    
    keywords=extract_keywords_json(block.content)
    if keywords:
        print("keywords found")
    metadata = {**base_meta, "data_type": "Text","content_specific": g_metadata}

    return [{"text": block.content, "metadata": metadata}]

def summarize_table_agent(table_md: str, caption: str, base_meta: Dict) -> Dict:
    print("--- Running Table Summarizer Agent ---")
    summarizer_prompt = ChatPromptTemplate.from_template('You are a Data Analysis expert. Write a concise, one-paragraph summary of the key information in the following Markdown table. Use the caption as context.\n\nTable Caption: {caption}\n\nTable:\n---\n{table}')
    chain = summarizer_prompt | llm | StrOutputParser()
    summary = chain.invoke({"table": table_md, "caption": caption or "N/A"})
    meta = {**base_meta, "data_type": "Table Summary"}
    content_specific = {"original_caption": caption}
    meta["content_specific"] = json.dumps(content_specific)
    return {"text": summary, "metadata": meta}

def process_table_block(block: TableBlock, base_meta: Dict) -> List[Dict]:
    chunks = []
    
    # Get the summary from the summarizer agent
    summary_result = summarize_table_agent(block.markdown_content, block.caption, base_meta)
    summary_text = summary_result["text"]
    
    # Extract keywords from the summary
    keywords = extract_keywords_json(summary_text)
    
    # Add the updated summary to chunks
    chunks.append(summary_result)
    
    # Create the full table chunk with keywords in metadata
    full_table_meta = {**base_meta, "data_type": "Table", "content_specific": g_metadata }
    chunks.append({"text": block.markdown_content, "metadata": full_table_meta})
    
    return chunks

def process_image_caption_block(block: ImageCaptionBlock, base_meta: Dict) -> List[Dict]:
    keywords=extract_keywords_json(block.caption)
    metadata = {**base_meta, "data_type": "Image Caption","content_specific": keywords}
    return [{"text": block.caption, "metadata": metadata}]

# ==============================================================================
# PART 4: TOP-LEVEL ORCHESTRATOR
# ==============================================================================
def get_text_from_source(file_path: str) -> str:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    print(f"--- Reading content from {file_path} ---")
    if file_path.lower().endswith(".pdf"):
        with fitz.open(file_path) as doc:
            return "".join(page.get_text("text", sort=True) for page in doc)
    elif file_path.lower().endswith(".txt"):
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    else:
        raise ValueError("Unsupported file type. Please use .pdf or .txt")

def advanced_agentic_chunker(file_path: str, global_chunk_counter: Dict[str, int] = None) -> List[Dict[str, Any]]:
    if global_chunk_counter is None:
        global_chunk_counter = {"counter": 0}
        
    raw_text = get_text_from_source(file_path)
    if not raw_text.strip():
        return []

    structured_document_dict = structure_document_agent(raw_text)
    try:
        structured_document = DocumentStructure(**structured_document_dict)
    except Exception as e:
        print(f"Error: Failed to validate structured document. Error: {e}")
        return []

    all_chunks = []
    current_path = []
    header_pattern = re.compile(r"^(#{1,6})\s(.+)")

    print("\n--- Processing structured blocks with corrected hierarchy logic... ---")
    for block in structured_document.blocks:
        if isinstance(block, TextBlock):
            header_match = header_pattern.match(block.content.strip())
            if header_match:
                level = len(header_match.group(1))
                header_text = header_match.group(2).strip()
                current_path = current_path[:level - 1]
                current_path.append(header_text)

        base_meta = create_base_metadata(
            source_doc=file_path,
            title=structured_document.document_title,
            path=current_path
        )

        if isinstance(block, TextBlock):
            all_chunks.extend(process_text_block(block, base_meta))
        elif isinstance(block, TableBlock):
            all_chunks.extend(process_table_block(block, base_meta))
        elif isinstance(block, ImageCaptionBlock):
            all_chunks.extend(process_image_caption_block(block, base_meta))

    print("\n--- Finalizing and de-duplicating chunks... ---")
    unique_chunks = {}
    for chunk in all_chunks:
        content_hash = hashlib.md5(chunk['text'].encode('utf-8')).hexdigest()
        if content_hash not in unique_chunks:
            unique_chunks[content_hash] = chunk

    final_clean_chunks = list(unique_chunks.values())

    base_filename = os.path.splitext(os.path.basename(file_path))[0]
    for chunk in final_clean_chunks:
        chunk['id'] = f"{base_filename}_{global_chunk_counter['counter']}"
        global_chunk_counter['counter'] += 1

    print(f"--- Finished processing. Found {len(final_clean_chunks)} unique, structured chunks. ---")
    return final_clean_chunks

def find_files_recursively(input_folder: str, extensions: List[str] = None) -> List[str]:
    """
    Recursively find all files with specified extensions in the input folder.
    
    Args:
        input_folder (str): Path to the input folder
        extensions (List[str]): List of file extensions to look for (default: ['.pdf', '.txt'])
    
    Returns:
        List[str]: List of file paths
    """
    if extensions is None:
        extensions = ['.pdf', '.txt']
    
    found_files = []
    input_path = Path(input_folder)
    
    if not input_path.exists():
        raise FileNotFoundError(f"Input folder not found: {input_folder}")
    
    print(f"--- Scanning folder: {input_folder} ---")
    
    for root, dirs, files in os.walk(input_folder):
        for file in files:
            file_path = os.path.join(root, file)
            file_extension = os.path.splitext(file)[1].lower()
            
            if file_extension in extensions:
                found_files.append(file_path)
                print(f"Found: {file_path}")
    
    print(f"--- Total files found: {len(found_files)} ---")
    return found_files

def create_output_directory_structure(input_file_path: str, input_folder: str, output_folder: str) -> str:
    """
    Create the corresponding output directory structure and return the output file path.
    
    Args:
        input_file_path (str): Path to the input file
        input_folder (str): Root input folder path
        output_folder (str): Root output folder path
    
    Returns:
        str: Path where the output file should be saved
    """
    # Get relative path from input folder
    input_path = Path(input_file_path)
    input_root = Path(input_folder)
    output_root = Path(output_folder)
    
    # Calculate relative path
    relative_path = input_path.relative_to(input_root)
    
    # Create output path
    output_file_path = output_root / relative_path.with_suffix('.json')
    
    # Create directory structure if it doesn't exist
    output_file_path.parent.mkdir(parents=True, exist_ok=True)
    
    return str(output_file_path)

def save_chunks_to_json(chunks: List[Dict[str, Any]], output_file_path: str) -> None:
    """
    Save chunks to a JSON file.
    
    Args:
        chunks (List[Dict[str, Any]]): List of chunk dictionaries
        output_file_path (str): Path where to save the JSON file
    """
    try:
        with open(output_file_path, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)
        print(f"--- Saved {len(chunks)} chunks to: {output_file_path} ---")
    except Exception as e:
        print(f"Error saving chunks to {output_file_path}: {e}")

def process_folder_recursively(input_folder: str, output_folder: str, extensions: List[str] = None) -> Dict[str, Any]:
    """
    Process all PDF and TXT files in a folder recursively, maintaining directory structure.
    
    Args:
        input_folder (str): Path to the input folder
        output_folder (str): Path to the output folder
        extensions (List[str]): List of file extensions to process (default: ['.pdf', '.txt'])
    
    Returns:
        Dict[str, Any]: Summary of processing results
    """
    if extensions is None:
        extensions = ['.pdf', '.txt']
    
    print("\n=== Starting recursive processing ===")
    print(f"Input folder: {input_folder}")
    print(f"Output folder: {output_folder}")
    print(f"Extensions: {extensions}")
    
    # Find all files
    try:
        files_to_process = find_files_recursively(input_folder, extensions)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return {"error": str(e), "processed_files": 0, "total_chunks": 0}
    
    if not files_to_process:
        print("No files found to process.")
        return {"processed_files": 0, "total_chunks": 0, "message": "No files found"}
    
    # Initialize global counter
    global_chunk_counter = {"counter": 0}
    
    # Process each file
    processing_results = {
        "processed_files": 0,
        "failed_files": 0,
        "total_chunks": 0,
        "file_details": [],
        "errors": []
    }
    
    for file_path in files_to_process:
        try:
            print(f"\n--- Processing file: {file_path} ---")
            
            # Process the file
            chunks = advanced_agentic_chunker(file_path, global_chunk_counter)
            
            if chunks:
                # Create output path maintaining directory structure
                output_file_path = create_output_directory_structure(
                    file_path, input_folder, output_folder
                )
                
                # Save chunks to JSON
                save_chunks_to_json(chunks, output_file_path)
                
                # Update results
                processing_results["processed_files"] += 1
                processing_results["total_chunks"] += len(chunks)
                processing_results["file_details"].append({
                    "input_file": file_path,
                    "output_file": output_file_path,
                    "chunks_count": len(chunks)
                })
                
                print(f"✓ Successfully processed: {file_path}")
            else:
                print(f"⚠ No chunks generated for: {file_path}")
                processing_results["file_details"].append({
                    "input_file": file_path,
                    "output_file": None,
                    "chunks_count": 0,
                    "note": "No chunks generated"
                })
                
        except Exception as e:
            print(f"✗ Error processing {file_path}: {e}")
            processing_results["failed_files"] += 1
            processing_results["errors"].append({
                "file": file_path,
                "error": str(e)
            })
    
    # Print summary
    print(f"\n=== Processing Summary ===")
    print(f"Files processed successfully: {processing_results['processed_files']}")
    print(f"Files failed: {processing_results['failed_files']}")
    print(f"Total chunks generated: {processing_results['total_chunks']}")
    
    if processing_results["errors"]:
        print(f"\nErrors encountered:")
        for error in processing_results["errors"]:
            print(f"  - {error['file']}: {error['error']}")
    
    return processing_results

def sanitize_metadata_for_chromadb(metadata: dict[str, Any]) -> dict[str, Any]:
    """
    Nettoie les métadonnées pour qu'elles soient compatibles avec ChromaDB.
    ChromaDB n'accepte que str, int, float, bool, ou None.
    """
    sanitized = {}
    for key, value in metadata.items():
        if value is None:
            sanitized[key] = None
        elif isinstance(value, (str, int, float, bool)):
            sanitized[key] = value
        elif isinstance(value, (list, dict)):
            sanitized[key] = json.dumps(value, ensure_ascii=False)
        else:
            sanitized[key] = str(value)
    return sanitized

def create_chromadb_client(db_path: str):
    """
    Create ChromaDB client with version compatibility handling.
    """
    if not CHROMADB_AVAILABLE:
        print("❌ ChromaDB is not available. Skipping database operations.")
        return None
    
    try:
        # Try the newer persistent client approach
        client = chromadb.PersistentClient(path=db_path)
        print(f"✅ ChromaDB PersistentClient created at {db_path}")
        return client
    except Exception as e:
        try:
            # Fallback to older approach
            client = chromadb.Client(Settings(
                chroma_db_impl="duckdb+parquet",
                persist_directory=db_path
            ))
            print(f"✅ ChromaDB Client created with legacy settings at {db_path}")
            return client
        except Exception as e2:
            print(f"❌ Failed to create ChromaDB client: {e2}")
            return None

def insert_chunks_to_chromadb(chunks: List[Dict], collection_name: str, db_path: str = r"D:\stage ai\test\db_test"):
    if not CHROMADB_AVAILABLE:
        print("❌ ChromaDB is not available. Skipping insertion.")
        return None
    
    client = create_chromadb_client(db_path)
    if client is None:
        return None
    
    try:
        try:
            client.delete_collection(name=collection_name)
            print(f"🗑️ Existing collection '{collection_name}' deleted.")
        except Exception as e:
            print(f"ℹ️ Collection '{collection_name}' doesn't exist or couldn't be deleted: {e}")
        
        collection = client.create_collection(name=collection_name)
        
        if chunks:
            # Nettoyer les métadonnées avant l'insertion
            sanitized_chunks = []
            for chunk in chunks:
                sanitized_chunk = chunk.copy()
                sanitized_chunk["metadata"] = sanitize_metadata_for_chromadb(chunk["metadata"])
                sanitized_chunks.append(sanitized_chunk)
            
            try:
                collection.add(
                    documents=[chunk["text"] for chunk in sanitized_chunks],
                    metadatas=[chunk["metadata"] for chunk in sanitized_chunks],
                    embeddings=[chunk["embedding"] for chunk in sanitized_chunks],
                    ids=[chunk["id"] for chunk in sanitized_chunks]
                )
                print(f"✅ Inserted {len(sanitized_chunks)} chunks into {collection_name}")
                return collection
            except Exception as e:
                print(f"❌ Error inserting into ChromaDB: {e}")
                return None
        else:
            print("ℹ️ No chunks to insert.")
            return collection
            
    except Exception as e:
        print(f"❌ Error working with ChromaDB collection: {e}")
        return None
    
try:
        
    import chromadb
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False

print(CHROMADB_AVAILABLE)

# ==============================================================================
# UPDATED BATCH PROCESSING FUNCTION - NOW SUPPORTS BOTH PDF AND TXT FILES
# ==============================================================================
def find_all_document_files(directory: str, extensions: List[str] = None) -> List[str]:
    """
    Find all document files with specified extensions in the directory.
    
    Args:
        directory (str): Directory to search
        extensions (List[str]): List of file extensions to look for (default: ['.pdf', '.txt'])
    
    Returns:
        List[str]: List of file paths
    """
    if extensions is None:
        extensions = ['.pdf', '.txt']
    
    document_files = []
    for root, _, files in os.walk(directory):
        for file in files:
            file_extension = os.path.splitext(file)[1].lower()
            if file_extension in extensions:
                document_files.append(os.path.join(root, file))
    return document_files

def process_all_documents(input_directory: str, output_directory: str = None, 
                         insert_to_chromadb: bool = True, 
                         single_collection_name: str = "collection_test",
                         file_extensions: List[str] = None):
    """
    Process all PDF and TXT files in the input directory.
    
    Args:
        input_directory (str): Directory containing documents to process
        output_directory (str): Directory to save processed chunks (optional)
        insert_to_chromadb (bool): Whether to insert into ChromaDB
        single_collection_name (str): Name of the ChromaDB collection
        file_extensions (List[str]): List of file extensions to process (default: ['.pdf', '.txt'])
    """
    if file_extensions is None:
        file_extensions = ['.pdf', '.txt']
    
    if output_directory is None:
        output_directory = input_directory
    
    try:
        import chromadb
        CHROMADB_AVAILABLE = True
    except ImportError:
        CHROMADB_AVAILABLE = False

    if insert_to_chromadb and not CHROMADB_AVAILABLE:
        raise RuntimeError("ChromaDB is required for insertion but is not available. Please install chromadb or set insert_to_chromadb to False.")
    
    os.makedirs(output_directory, exist_ok=True)
    document_files = find_all_document_files(input_directory, file_extensions)
    
    if not document_files:
        print(f"No files with extensions {file_extensions} found in {input_directory}")
        return
    
    print(f"Found {len(document_files)} files to process:")
    for file in document_files:
        print(f"  - {file}")
    
    all_chunks_with_embeddings = []
    global_chunk_counter = {"counter": 0}
    successful_files = 0
    failed_files = 0
    
    # Check ChromaDB availability if insertion is requested
    if insert_to_chromadb and not CHROMADB_AVAILABLE:
        print("⚠️ ChromaDB insertion requested but ChromaDB is not available. Continuing with file processing only.")
        insert_to_chromadb = False
    
    for file_idx, document_file in enumerate(document_files, 1):
        try:
            print(f"\n{'='*80}")
            print(f"PROCESSING {file_idx}/{len(document_files)}: {document_file}")
            print(f"{'='*80}")
            
            chunks = advanced_agentic_chunker(document_file, global_chunk_counter)
            
            if chunks:
                print(f"--- Generating embeddings for {len(chunks)} chunks ---")
                texts = [chunk["text"] for chunk in chunks]
                embeddings = embeddings_model.embed_documents(texts)
                for i, chunk in enumerate(chunks):
                    chunk["embedding"] = embeddings[i]
                all_chunks_with_embeddings.extend(chunks)
                
                # Save chunks (without embeddings to save space)
                chunks_to_save = []
                for chunk in chunks:
                    chunk_copy = chunk.copy()
                    chunk_copy.pop("embedding", None)
                    chunks_to_save.append(chunk_copy)
                
                rel_path = os.path.relpath(document_file, input_directory)
                output_filename = os.path.splitext(rel_path)[0] + '_chunks.json'
                output_path = os.path.join(output_directory, output_filename)
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(chunks_to_save, f, indent=2, ensure_ascii=False)
                print(f"✅ Saved {len(chunks)} chunks to {output_path}")
                
                successful_files += 1
            else:
                print(f"⚠️ No chunks generated for {document_file}")
                failed_files += 1
        except Exception as e:
            print(f"❌ Error processing {document_file}: {e}")
            failed_files += 1
    
    if insert_to_chromadb and all_chunks_with_embeddings:
        print(f"\n{'='*80}")
        print(f"INSERTING ALL CHUNKS INTO CHROMADB COLLECTION: {single_collection_name}")
        print(f"{'='*80}")
        collection = insert_chunks_to_chromadb(all_chunks_with_embeddings, single_collection_name)
        if collection:
            print(f"✅ Successfully inserted {len(all_chunks_with_embeddings)} chunks into ChromaDB")
        else:
            print("❌ Failed to insert chunks into ChromaDB")
    elif not all_chunks_with_embeddings:
        print("ℹ️ No chunks to insert into ChromaDB")
    
    # Save summary
    summary_path = os.path.join(output_directory, 'processing_summary.json')
    summary = {
        'total_files': len(document_files),
        'successful_files': successful_files,
        'failed_files': failed_files,
        'total_chunks': len(all_chunks_with_embeddings),
        'file_extensions_processed': file_extensions,
        'chromadb_insertion_enabled': insert_to_chromadb,
        'chromadb_collection_name': single_collection_name if insert_to_chromadb else None,
        'chromadb_available': CHROMADB_AVAILABLE
    }
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"📋 Summary saved to: {summary_path}")

# Keep the old function for backward compatibility
def process_all_txt_files(input_directory: str, output_directory: str = None, 
                          insert_to_chromadb: bool = True, 
                          single_collection_name: str = "collection_test"):
    """
    Legacy function - now calls the new process_all_documents function with txt extension only.
    """
    print("⚠️ Using legacy function process_all_txt_files. Consider using process_all_documents instead.")
    process_all_documents(
        input_directory=input_directory,
        output_directory=output_directory,
        insert_to_chromadb=insert_to_chromadb,
        single_collection_name=single_collection_name,
        file_extensions=['.txt']
    )

def main():
    """
    Main function to process documents.
    """
    input_directory = r"D:\stage ai\test\output_ocr test + pdf"
    output_directory = r"D:\stage ai\test\chunks test"
    insert_to_chromadb = True
    single_collection_name = "collection_test"
    
    # Process both PDF and TXT files
    process_all_documents(
        input_directory=input_directory, 
        output_directory=output_directory,
        insert_to_chromadb=insert_to_chromadb,
        single_collection_name=single_collection_name,
        file_extensions=['.pdf', '.txt']  # Process both PDF and TXT files
    )

if __name__ == "__main__":
    main()