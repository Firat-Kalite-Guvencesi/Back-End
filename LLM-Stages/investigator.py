"""
Stage 2: Investigator - Risk categorization of files
Uploads files to Google and sends to LLM for categorization (ignore/suspect/error)
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any
from google import genai
from google.genai import types
from prompts import INVESTIGATOR
from dotenv import load_dotenv

load_dotenv()

#client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
client = genai.Client(api_key=os.getenv("INVESTIGATOR_GOOGLE_API_KEY"))

# ============================================================================
# GLOBAL FILE REFERENCE MAPPING - Maps filename -> Google file reference
# ============================================================================
# This allows us to retrieve files by filename without path matching issues
_google_file_refs: Dict[str, Any] = {}

# ============================================================================
# MIME TYPES FOR GOOGLE FILE UPLOAD
# ============================================================================

MIME_TYPES = {
    ".py": "text/x-python",
    ".js": "text/javascript",
    ".json": "application/json",
    ".html": "text/html",
    ".htm": "text/html",
    ".css": "text/css",
    ".xml": "text/xml",
    ".md": "text/markdown",
    ".txt": "text/plain",
    ".ts": "text/plain",
    ".jsx": "text/plain",
    ".tsx": "text/plain",
    ".java": "text/plain",
    ".c": "text/plain",
    ".cpp": "text/plain",
    ".cc": "text/plain",
    ".h": "text/plain",
    ".hpp": "text/plain",
    ".cs": "text/plain",
    ".go": "text/plain",
    ".rs": "text/plain",
    ".rb": "text/plain",
    ".php": "text/plain",
    ".swift": "text/plain",
    ".kt": "text/plain",
    ".scala": "text/plain",
    ".r": "text/plain",
    ".sql": "text/plain",
    ".sh": "text/plain",
    ".bash": "text/plain",
    ".ps1": "text/plain",
    ".pl": "text/plain",
    ".lua": "text/plain",
    ".dart": "text/plain",
    ".vue": "text/plain",
    ".svelte": "text/plain",
    ".scss": "text/plain",
    ".less": "text/plain",
    ".yaml": "text/plain",
    ".yml": "text/plain",
    ".toml": "text/plain",
    ".ini": "text/plain",
    ".cfg": "text/plain",
    ".conf": "text/plain",
    ".env": "text/plain",
    ".rst": "text/plain",
    "": "text/plain"
}


def get_mime_type(file_path: Path) -> str:
    """Get mime type for a file based on extension."""
    ext = file_path.suffix.lower()
    return MIME_TYPES.get(ext, "text/plain")


# ============================================================================
# GOOGLE FILE API HELPERS
# ============================================================================

def get_uploaded_files_from_google() -> Dict[str, Any]:
    """Get list of files already uploaded to Google."""
    uploaded = {}
    try:
        for f in client.files.list():
            if f.display_name:
                uploaded[f.display_name] = f
    except Exception as e:
        print(f"   ⚠️ Could not list uploaded files: {e}")
    return uploaded


def list_google_files_debug() -> None:
    """Debug function to list all files on Google with their display names."""
    try:
        files = client.files.list()
        print("\n" + "=" * 60)
        print("[DEBUG] Files currently on Google:")
        print("=" * 60)
        for f in files:
            print(f"  Display Name: {f.display_name}")
            print(f"  File Name: {f.name}")
            print("  ---")
        print("=" * 60 + "\n")
    except Exception as e:
        print(f"   ⚠️ Debug error: {e}")


def delete_all_google_files() -> int:
    """Delete all files uploaded to Google."""
    try:
        count = 0
        for f in client.files.list():
            client.files.delete(name=f.name)
            count += 1
        return count
    except Exception as e:
        print(f"   ⚠️ Cleanup error: {e}")
        return 0


def upload_files_to_google(file_paths: List[Path], base_dir: Path) -> List[Any]:
    """Upload files to Google's Gemini File API and store reference mapping."""
    global _google_file_refs
    uploaded_refs = []
    existing = get_uploaded_files_from_google()
    
    for path in file_paths:
        # Convert Windows backslashes to forward slashes for consistency
        display_name = str(path.relative_to(base_dir)).replace("\\", "/")
        filename = path.name  # Just the filename for the mapping
        
        if display_name in existing:
            print(f"      ✓ Reusing existing: {display_name}")
            uploaded_refs.append(existing[display_name])
            # Store in mapping
            _google_file_refs[filename] = existing[display_name]
            continue
        
        try:
            mime_type = get_mime_type(path)
            print(f"      📤 Uploading: {display_name}")
            file_ref = client.files.upload(
                file=str(path), 
                config={"mime_type": mime_type, "display_name": display_name}
            )
            uploaded_refs.append(file_ref)
            # Store in mapping by filename
            _google_file_refs[filename] = file_ref
        except Exception as e:
            print(f"   ❌ Failed to upload {path.name}: {e}")
    
    return uploaded_refs


def get_google_file_ref_by_filename(filename: str) -> Any:
    """Retrieve a Google file reference by filename from the mapping."""
    global _google_file_refs
    return _google_file_refs.get(filename, None)


def clear_google_file_refs_mapping() -> None:
    """Clear the file reference mapping. Call after all operations complete."""
    global _google_file_refs
    _google_file_refs.clear()
    print(f"   🧹 Cleared file reference mapping")


def get_all_files_in_dir(directory: Path) -> List[Path]:
    """Get all files in a directory recursively."""
    if not directory.exists():
        return []
    
    files = []
    for path in directory.rglob("*"):
        if path.is_file():
            files.append(path)
    return files


# ============================================================================
# MAIN INVESTIGATION FUNCTION
# ============================================================================

def investigate_files(target_dir: Path, logger=None) -> Tuple[List[Dict], List[Any], Dict]:
    """
    Investigate files in the target directory.
    
    Args:
        target_dir: Path to the directory containing files to analyze
        logger: Optional PipelineLogger instance for logging
        
    Returns:
        Tuple of (investigation_report, uploaded_refs, token_info)
        - investigation_report: List of {path, category, rationale}
        - uploaded_refs: List of Google file references (for reuse in identification)
        - token_info: Dict with input_tokens, output_tokens, total_tokens
    """
    print(f"\n[1/2] 📤 UPLOADING TO GOOGLE")
    all_files = get_all_files_in_dir(target_dir)
    
    if not all_files:
        return [], [], {}
    
    uploaded_refs = upload_files_to_google(all_files, target_dir)
    print(f"      ✓ Uploaded {len(uploaded_refs)} files")
    
    if logger:
        logger.stage_investigation_upload(len(uploaded_refs))
    
    print(f"\n[2/2] 🤖 SENDING TO LLM FOR RISK CATEGORIZATION")
    
    file_names = [str(f.relative_to(target_dir)) for f in all_files]
    file_list_str = ", ".join(file_names)
    user_prompt = INVESTIGATOR.USER_TEMPLATE.format(file_list=file_list_str)
    
    if logger:
        logger.stage_investigation_llm_call(file_names)
    
    print(f"      🔄 Calling Gemini 2.5 Flash...")
    
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[*uploaded_refs, user_prompt],
        config=types.GenerateContentConfig(
            system_instruction=INVESTIGATOR.SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=INVESTIGATOR.RESPONSE_SCHEMA,
            temperature=0.2
        )
    )
    
    investigation_report = json.loads(response.text)
    
    token_info = {}
    if response.usage_metadata:
        token_info = {
            'input_tokens': response.usage_metadata.prompt_token_count,
            'output_tokens': response.usage_metadata.candidates_token_count,
            'total_tokens': response.usage_metadata.total_token_count
        }
        print(f"      📊 Tokens: {token_info['total_tokens']}")
    
    if logger:
        logger.stage_investigation_llm_response(response.text, token_info)
    
    print(f"      ✓ Received categorization for {len(investigation_report)} files")
    
    return investigation_report, uploaded_refs, token_info