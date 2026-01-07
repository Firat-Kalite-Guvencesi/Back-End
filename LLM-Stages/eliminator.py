"""
Stage 1: Eliminator - LLM-based file elimination
Communicates with LLM to identify additional files to ignore.
"""

from google import genai
from google.genai import types 
from prompts import ELIMINATOR
from dotenv import load_dotenv
import os
import json
from typing import List, Dict
from pathlib import Path

load_dotenv()

#client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
#client = genai.Client(api_key=os.getenv("ELIMINATOR_GOOGLE_API_KEY"))
client = genai.Client(api_key=os.getenv("INVESTIGATOR_GOOGLE_API_KEY"))


def get_llm_ignore_list(tree_string: str, dry_run: bool = False) -> Dict:
    """
    Step 5: Send tree to LLM and receive ignore list.
    
    Args:
        tree_string: String representation of the file tree (only pending files)
        dry_run: If True, just count tokens without calling LLM
        
    Returns:
        Dictionary with 'ignore_list', 'count', and 'token_info' from LLM
    """
    # Build the full prompt
    full_prompt = ELIMINATOR.USER_TEMPLATE.format(project_tree=tree_string)
    system_prompt = ELIMINATOR.SYSTEM_INSTRUCTION
    
    # Estimate tokens (rough: ~4 chars per token)
    system_tokens = len(system_prompt) // 4
    user_tokens = len(full_prompt) // 4
    total_tokens = system_tokens + user_tokens
    
    print(f"\n      📊 TOKEN USAGE:")
    print(f"         System: ~{system_tokens} tokens")
    print(f"         User:   ~{user_tokens} tokens")
    print(f"         ─────────────────")
    print(f"         Total:  ~{total_tokens} tokens")
    
    if dry_run:
        print(f"         ⏸️  DRY RUN - Skipping LLM call")
        return {"ignore_list": [], "count": 0, "token_info": {}}
    
    print(f"         🔄 Calling Gemini API...")
    
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=full_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=ELIMINATOR.RESPONSE_SCHEMA,
            temperature=0.1  # Keep it low for structural consistency
        )
    )
    
    # Extract token info
    token_info = {}
    if response.usage_metadata:
        token_info = {
            'input_tokens': response.usage_metadata.prompt_token_count,
            'output_tokens': response.usage_metadata.candidates_token_count,
            'total_tokens': response.usage_metadata.prompt_token_count + response.usage_metadata.candidates_token_count
        }
        print(f"         ✓ Input: {token_info['input_tokens']:,} | Output: {token_info['output_tokens']:,} | Total: {token_info['total_tokens']:,}")
    
    result = json.loads(response.text)
    result['token_info'] = token_info
    return result


def append_to_ignore_file(ignore_list: List[str], ignore_file_path: str) -> int:
    """
    Step 6: Append LLM's ignore list to the ignore file.
    
    Args:
        ignore_list: List of file patterns to add to ignore file
        ignore_file_path: Path to the .llmqaignore file
        
    Returns:
        Number of new patterns added
    """
    ignore_path = Path(ignore_file_path)
    
    # Read existing patterns to avoid duplicates
    existing_patterns = set()
    if ignore_path.exists():
        with open(ignore_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    existing_patterns.add(line)
    
    # Filter out patterns that already exist
    new_patterns = [p for p in ignore_list if p not in existing_patterns]
    
    if not new_patterns:
        return 0
    
    # Append new patterns to the file
    with open(ignore_path, 'a', encoding='utf-8') as f:
        f.write("\n# ===================\n")
        f.write("# LLM-Generated Ignores\n")
        f.write("# ===================\n")
        for pattern in new_patterns:
            f.write(f"{pattern}\n")
    
    return len(new_patterns)


# For direct testing
if __name__ == "__main__":
    test_tree = """
    - src/
      - app.js
      - utils.js
    - public/
      - favicon.ico
    - package.json
    - README.md
    """
    
    result = get_llm_ignore_list(test_tree)
    print("LLM Response:", result)
    
    added = append_to_ignore_file(result.get("ignore_list", []), ".llmqaignore")
    print(f"Added {added} new patterns")