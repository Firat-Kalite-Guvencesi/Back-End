"""
Stage 3: Identifier - Deep-dive analysis on suspect/error files
Performs detailed bug/issue detection on high-risk files
"""

import json
from typing import Dict, List, Any
from google import genai
from google.genai import types
from prompts import IDENTIFIER
from dotenv import load_dotenv
import os

load_dotenv()

#client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
#client = genai.Client(api_key=os.getenv("IDENTIFIER_GOOGLE_API_KEY"))
client = genai.Client(api_key=os.getenv("INVESTIGATOR_GOOGLE_API_KEY"))

# Import the global file reference mapping from investigator
from investigator import get_google_file_ref_by_filename


def identify_issues(investigation_report: List[Dict], uploaded_refs_map: Dict[str, Any], logger=None) -> tuple:
    """
    Perform deep-dive analysis on suspect/error files.
    
    Args:
        investigation_report: List of {path, category, rationale} from investigation
        uploaded_refs_map: Dict mapping file paths to their Google file references
        logger: Optional PipelineLogger instance for comprehensive logging
        
    Returns:
        Tuple of (findings_dict, token_info)
        - findings_dict: Dict mapping file paths to their findings
        - token_info: Dict with input_tokens, output_tokens, total_tokens
    """
    # Filter for suspect and error files only
    high_risk_files = [
        f for f in investigation_report 
        if f.get("category") in ["suspect", "error"]
    ]
    
    if not high_risk_files:
        print("   ✅ No suspect or error files to analyze!")
        if logger:
            logger.info("No suspect or error files to analyze - skipping identification stage")
        return {}, {}
    
    print(f"\n   🎯 FILES TO ANALYZE: {len(high_risk_files)}")
    if logger:
        logger.stage_identification_start(len(high_risk_files), [f['path'] for f in high_risk_files])
    
    for f in high_risk_files:
        icon = "🔴" if f["category"] == "error" else "🟡"
        print(f"      {icon} {f['path']} ({f['category']})")
    
    all_findings = {}
    total_input_tokens = 0
    total_output_tokens = 0
    
    for idx, file_info in enumerate(high_risk_files):
        file_path = file_info["path"]
        
        # Extract just the filename for lookup in the global mapping
        filename = file_path.split("\\")[-1].split("/")[-1]
        
        # Use the global mapping to get the file reference
        file_ref = get_google_file_ref_by_filename(filename)
        
        if not file_ref:
            print(f"   ⚠️ No upload ref for: {file_path} (looked up as: {filename})")
            if logger:
                logger.warning(f"No upload reference found for file: {file_path}")
            all_findings[file_path] = []
            continue
        
        print(f"\n   🔍 [{idx+1}/{len(high_risk_files)}] Analyzing: {file_path}")
        if logger:
            logger.stage_identification_file_start(file_path, idx + 1, len(high_risk_files))
        
        user_prompt = IDENTIFIER.USER_TEMPLATE.format(file_name=file_path)
        
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",  # Using Pro for deep-dive analysis
                contents=[file_ref, user_prompt],
                config=types.GenerateContentConfig(
                    system_instruction=IDENTIFIER.SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    response_schema=IDENTIFIER.RESPONSE_SCHEMA,
                    temperature=0.1
                )
            )
            
            input_tokens = 0
            output_tokens = 0
            if response.usage_metadata:
                input_tokens = response.usage_metadata.prompt_token_count
                output_tokens = response.usage_metadata.candidates_token_count
                total_input_tokens += input_tokens
                total_output_tokens += output_tokens
            
            # Log the LLM response
            if logger:
                logger.stage_identification_llm_response(
                    file_path=file_path,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    raw_response=response.text
                )
            
            report = json.loads(response.text)
            findings = report.get("findings", [])
            category = report.get("category", "error")  # 'critical' or 'error'
            all_findings[file_path] = {
                "findings": findings,
                "category": category
            }
            
            # Log the findings
            if logger:
                logger.stage_identification_file_findings(file_path, findings)
            
            print(f"      ✓ Found {len(findings)} issues (category: {category})")
            for finding in findings:
                severity_icon = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}.get(finding["severity"], "⚪")
                print(f"         {severity_icon} [{finding['severity']}] {finding['type']} @ {finding['line_range']}")
                
        except Exception as e:
            print(f"      ❌ Error: {e}")
            if logger:
                logger.error(f"Error analyzing file {file_path}: {e}")
            all_findings[file_path] = {"findings": [], "category": "error"}
    
    token_info = {
        'input_tokens': total_input_tokens,
        'output_tokens': total_output_tokens,
        'total_tokens': total_input_tokens + total_output_tokens
    }
    
    # Log stage completion
    if logger:
        logger.stage_identification_complete(
            files_analyzed=len(high_risk_files),
            total_findings=sum(len(f.get("findings", [])) for f in all_findings.values()),
            token_info=token_info
        )
    
    return all_findings, token_info