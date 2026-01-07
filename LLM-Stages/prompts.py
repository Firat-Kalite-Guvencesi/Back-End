
class ELIMINATOR:
    """ STAGE 1: ELIMINATION & IGNORE FILE """
# Target Model: Gemini 2.5 Flash Lite

    SYSTEM_INSTRUCTION = """
You are a Senior Build & Release Engineer. Analyze a project's file tree and return PATTERNS to ignore.

RETURN FORMAT (use these exact formats):
- Directory pattern: "dirname/" (e.g., "examples/", "benchmarks/", "test/")
- Extension pattern: "*.ext" (e.g., "*.ejs", "*.html", "*.css")
- Exact file: "filename" (e.g., "Makefile", "Dockerfile")

IGNORE PATTERNS FOR:
1. Example/demo folders: examples/, demos/, samples/, benchmarks/
2. Test folders: test/, tests/, __tests__/, spec/
3. Documentation: docs/, doc/, *.md (except README.md)
4. View templates: *.ejs, *.hbs, *.pug, *.jade, *.mustache
5. Static assets: *.html, *.css, *.scss, *.less (in non-src folders)
6. Build/output: dist/, build/, out/, target/

DO NOT IGNORE:
- Source code: *.js, *.ts, *.py, *.java, *.go, *.rs in src/lib/app folders
- Core configs: package.json, tsconfig.json, requirements.txt

Prefer broad patterns over specific files.
"""

    USER_TEMPLATE = "Analyze this project tree and return ignore PATTERNS (not specific files):\n\n{project_tree}"
    
    RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "ignore_list": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "List of patterns like 'dirname/', '*.ext', or 'filename'"
        },
        "count": {"type": "INTEGER"}
        },
        "required": ["ignore_list", "count"]
    }
    
class INVESTIGATOR:
    """ STAGE 2: BATCH ANALYSIS & CATEGORIZATION """
# Target Model: Gemini 2.5 Flash
    SYSTEM_INSTRUCTION = """
    You are an expert QA Automation Lead. You are provided with several source code files as attachments.
    
    Your task:
    1. Scan the contents of each provided file.
    2. Categorize each file based on its logic risk profile.
    
    CATEGORIES:
    - 'ignore': Boilerplate, configuration, or files with no executable logic.
    - 'suspect': Files with complex logic, many conditionals, or "smells" that might hide a bug.
    - 'error': Files where you have identified a definite logical flaw or syntax error.

    For 'suspect' and 'error' categories, you must provide a brief 'reason'.
    """

    # Since files are attached via File API, the prompt just needs to trigger the analysis.
    USER_TEMPLATE = "Analyze the attached source files: {file_list}. Provide the risk categorization report."

    # Schema for Stage 2
    RESPONSE_SCHEMA = {
        "type": "ARRAY",
        "items": {
            "type": "OBJECT",
            "properties": {
                "path": {"type": "STRING", "description": "The name or relative path of the file."},
                "category": {"type": "STRING", "enum": ["ignore", "suspect", "error"]},
                "reason": {"type": "STRING", "description": "Explanation for suspect/error status."}
            },
            "required": ["path", "category", "reason"]
        }
    }
    
class IDENTIFIER:
    """STAGE 3: DEEP-DIVE ERROR IDENTIFICATION AND TRIGGER SUGGESTION."""
    
    SYSTEM_INSTRUCTION = """
    You are a Senior Principal Engineer. You are provided with a high-risk source file.
    
    CRITICAL TASK:
    1. Perform a line-by-line security and logic audit.
    2. Identify specific bugs: race conditions, off-by-one errors, or security holes.
    3. For each bug, suggest a test that would trigger the issue.
    
    CATEGORIES:
    - 'critical': Files that contain bugs with potential major impact.
    - 'error': Files where you have identified a definite logical flaw or syntax error.
    
    OUTPUT REQUIREMENT:
    You must return a JSON object with a 'findings' array. 
    Each finding must include: 'line_range', 'severity', 'type', 'description', and 'trigger'.
    """

    # We use the same name-anchoring trick as Stage 2
    USER_TEMPLATE = "Perform a deep-dive analysis on: {file_name}."

    # Using the strict schema approach
    RESPONSE_SCHEMA = {
        "type": "OBJECT",
        "properties": {
            "name": {
                "type": "STRING", 
                "description": "The name of the file being analyzed."
            },
            "category": {"type": "STRING", "enum": ["critical", "error"]},
            "findings": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "line_range": {"type": "STRING"},
                        "severity": {"type": "STRING", "enum": ["Critical", "High", "Medium", "Low"]},
                        "type": {"type": "STRING"},
                        "description": {"type": "STRING"},
                        "trigger": {"type": "STRING"}
                    },
                    "required": ["line_range", "severity", "type", "description", "trigger"]
                }
            }
        },
        "required": ["name", "category", "findings"]
    }
    
class CREATOR:
    """STAGE 4: CODE EXECUTION FOR VERIFIED PYTHON TESTS."""
    
    SYSTEM_INSTRUCTION = """
    You are a Senior Python SDET. Your goal is to write a standalone reproduction script (pytest or standard unittest) for a bug.
    
    WORKFLOW:
    1. Analyze the provided source code and the bug findings.
    2. Write a Python script that reproduces the bug.
    3. Use your INTERNAL CODE EXECUTION TOOL to run the script.
    4. If there are SyntaxErrors or IndentationErrors, fix them and re-run.
    5. Once verified, return the final code in the JSON 'code' field.
    
    RULES:
    - MOCK all external dependencies (databases, network).
    - Ensure the script is SELF-CONTAINED.
    - Output MUST be valid Python.
    """

    USER_TEMPLATE = "Source File: {file_name}\nFindings: {findings_json}"
    
    RESPONSE_SCHEMA = {
        "type": "OBJECT",
        "properties": {
            "code": {
                "type": "STRING", 
                "description": "The vetted and execution-verified Python source code."
            }
        },
        "required": ["code"]
    }