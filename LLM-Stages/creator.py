"""
Stage 4: Creator - Generate verified Python test files for discovered issues
Uses Gemini's code execution sandbox to verify generated tests before saving
"""

import os
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from google import genai
from google.genai import types
from prompts import CREATOR
from dotenv import load_dotenv
from investigator import get_google_file_ref_by_filename

load_dotenv()

#client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
client = genai.Client(api_key=os.getenv("INVESTIGATOR_GOOGLE_API_KEY"))

# Default storage directory for generated tests
DEFAULT_STORAGE_DIR = Path(__file__).parent.parent / "created_tests"


def get_file_ref_from_google(file_path: str) -> Optional[Any]:
    """
    Retrieve a file reference from Google using the global mapping.
    Extracts filename from path and looks it up in the _google_file_refs mapping.
    
    Args:
        file_path: The path/display name of the file to find (from frontend)
        
    Returns:
        Google file reference or None if not found
    """
    try:
        # Extract just the filename from the path
        # Handle both forward slash and backslash separators
        normalized_path = file_path.replace("\\", "/")
        filename = normalized_path.split("/")[-1]
        
        print(f"\n   [DEBUG] Looking up file by filename: {filename}")
        print(f"   [DEBUG] Original path: {file_path}")
        
        # Look up in the mapping created during investigator stage
        file_ref = get_google_file_ref_by_filename(filename)
        
        if file_ref:
            print(f"   ✓ Found file reference in mapping for: {filename}")
            return file_ref
        else:
            print(f"   ⚠️ File not found in mapping: {filename}")
            print(f"   [DEBUG] Available files in mapping can be debugged via investigator.list_google_files_debug()")
            return None
                    
    except Exception as e:
        print(f"   ⚠️ Error retrieving file from Google mapping: {e}")
        return None


def create_verified_trigger(
    file_ref: Any, 
    findings_data: List[Dict], 
    storage_dir: Optional[Path] = None,
    logger: Optional[Any] = None
) -> Tuple[Optional[str], Optional[str], Dict]:
    """
    Generates a vetted Python trigger test and saves it to local disk.
    
    Args:
        file_ref: Google file reference for the source file
        findings_data: List of findings from the identifier stage
        storage_dir: Directory to save generated tests (default: created_tests)
        logger: Optional PipelineLogger instance
        
    Returns:
        Tuple of (file_path, file_content, token_info)
        - file_path: Path to the saved file (or None on error)
        - file_content: The generated Python code content
        - token_info: Token usage information
    """
    if storage_dir is None:
        storage_dir = DEFAULT_STORAGE_DIR
    
    # Get display name from file_ref
    display_name = getattr(file_ref, 'display_name', 'unknown_file')
    
    print(f"\n[STAGE 4] Creating Verified Trigger for: {display_name}")
    if logger:
        logger.info(f"Stage 4: Creating test for {display_name}")
        logger.info(f"Number of findings to address: {len(findings_data)}")

    # Ensure the storage directory exists
    storage_dir = Path(storage_dir)
    storage_dir.mkdir(parents=True, exist_ok=True)
    if logger:
        logger.info(f"Storage directory ready: {storage_dir}")

    token_info = {
        'input_tokens': 0,
        'output_tokens': 0,
        'total_tokens': 0
    }

    try:
        # Format the user prompt with file name and findings
        user_prompt = CREATOR.USER_TEMPLATE.format(
            file_name=display_name,
            findings_json=json.dumps(findings_data, indent=2)
        )
        
        print(f"   📝 Sending to LLM with {len(findings_data)} findings...")
        if logger:
            logger.info(f"Sending request to Creator LLM (model: gemini-3-flash)")
        
        response = client.models.generate_content(
            model="gemini-3-flash-preview",  # Using Gemini 3 Flash for code generation
            contents=[
                file_ref, 
                user_prompt
            ],
            config=types.GenerateContentConfig(
                system_instruction=CREATOR.SYSTEM_INSTRUCTION,
                tools=[types.Tool(code_execution=types.ToolCodeExecution())],
                response_mime_type="application/json",
                response_schema=CREATOR.RESPONSE_SCHEMA,
                temperature=0.0
            )
        )

        # Track token usage
        if response.usage_metadata:
            token_info['input_tokens'] = response.usage_metadata.prompt_token_count or 0
            token_info['output_tokens'] = response.usage_metadata.candidates_token_count or 0
            token_info['total_tokens'] = token_info['input_tokens'] + token_info['output_tokens']
            if logger:
                logger.info(f"LLM response received - Input tokens: {token_info['input_tokens']}, Output tokens: {token_info['output_tokens']}")

        # Extract the vetted code from response
        result_json = json.loads(response.text)
        vetted_code = result_json.get("code", "")
        
        if not vetted_code:
            warn_msg = f"No code generated for {display_name}"
            print(f"   ⚠️ {warn_msg}")
            if logger:
                logger.warning(warn_msg)
            return None, None, token_info

        # Generate filename from source file
        # Handle paths like "src/utils/helper.py" -> "test_helper.py"
        base_name = Path(display_name).stem
        # Sanitize the name (replace special chars)
        safe_name = "".join(c if c.isalnum() or c == "_" else "_" for c in base_name)
        timestamp = datetime.now().strftime("%H%M%S")
        local_filename = f"test_{safe_name}_{timestamp}.py"
        full_path = storage_dir / local_filename

        # Save to backend storage
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(vetted_code)

        print(f"   ✅ Test saved to: {full_path}")
        print(f"   📊 Tokens: {token_info['input_tokens']} in / {token_info['output_tokens']} out")
        
        if logger:
            logger.info(f"Test file successfully generated and saved: {local_filename}")
            logger.info(f"File location: {full_path}")
            logger.info(f"File size: {len(vetted_code)} characters")
            logger.info(f"Total tokens used: {token_info['total_tokens']}")

        return str(full_path), vetted_code, token_info

    except json.JSONDecodeError as e:
        error_msg = f"JSON parsing error: {e}"
        print(f"   ❌ {error_msg}")
        if logger:
            logger.error(f"Stage 4 JSON parsing error: {e}")
        return None, None, token_info
        
    except Exception as e:
        error_msg = f"Stage 4 Error: {str(e)}"
        print(f"   ❌ {error_msg}")
        if logger:
            logger.error(f"{error_msg}")
            logger.error(f"Exception details: {type(e).__name__}: {str(e)}")
        return None, None, token_info


def cleanup_google_files() -> int:
    """
    Delete all files uploaded to Google.
    Called after all test generation is complete.
    
    Returns:
        Number of files deleted
    """
    try:
        count = 0
        for f in client.files.list():
            client.files.delete(name=f.name)
            count += 1
        print(f"   🧹 Cleaned up {count} files from Google")
        return count
    except Exception as e:
        print(f"   ⚠️ Cleanup error: {e}")
        return 0