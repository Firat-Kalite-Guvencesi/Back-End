"""
GitHub Repository Code Inspector - Backend API
Fetches repository structure and generates a tree visualization for code analysis.
"""

from datetime import datetime
import requests
import re
import logging
import os
import sys
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import uvicorn
import json
import asyncio
import uuid

# Add LLM-Stages to path for imports
sys.path.insert(0, str(Path(__file__).parent / "LLM-Stages"))
from eliminator import get_llm_ignore_list, append_to_ignore_file
from investigator import (
    investigate_files, 
    get_uploaded_files_from_google, 
    delete_all_google_files,
    get_all_files_in_dir,
    clear_google_file_refs_mapping
)
from identifier import identify_issues
from creator import create_verified_trigger, get_file_ref_from_google, cleanup_google_files
from pipeline_logger import PipelineLogger


# ============================================================================
# STATE MACHINE & CACHING SYSTEM - Prevent duplicate LLM calls
# ============================================================================

# Session states: "idle", "processing", "completed"
# Prevents concurrent requests from calling LLM multiple times
_session_states: Dict[str, str] = {}

# Cache for LLM results - stores results per session and phase
_llm_results_cache: Dict[str, Dict[str, any]] = {}


def get_session_state(session_id: str) -> str:
    """Get the current state of a session."""
    return _session_states.get(session_id, "idle")


def set_session_state(session_id: str, state: str) -> None:
    """Set the state of a session."""
    _session_states[session_id] = state


def get_cached_result(session_id: str, phase: str) -> Optional[Dict]:
    """Retrieve cached result if it exists."""
    if session_id in _llm_results_cache:
        return _llm_results_cache[session_id].get(phase)
    return None


def cache_result(session_id: str, phase: str, result: Dict) -> None:
    """Cache a result for future requests."""
    if session_id not in _llm_results_cache:
        _llm_results_cache[session_id] = {}
    _llm_results_cache[session_id][phase] = result


def clear_session(session_id: str) -> None:
    """Clear state and cache for a session (optional cleanup)."""
    if session_id in _llm_results_cache:
        del _llm_results_cache[session_id]
    if session_id in _session_states:
        del _session_states[session_id]


# ============================================================================
# FASTAPI APP SETUP
# ============================================================================

app = FastAPI(
    title="Living Tree Code Inspector API",
    description="Backend API for fetching and analyzing GitHub repository structures",
    version="1.0.0"
)

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],  # Next.js dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# REQUEST/RESPONSE MODELS
# ============================================================================

class GitHubUrlRequest(BaseModel):
    url: str
    token: Optional[str] = None
    session_id: Optional[str] = None


class PhaseStatus(BaseModel):
    """Phase status update for SSE streaming."""
    phase: str  # "github-communication", "elimination", "investigation", "identification", "completion"
    status: str  # "in-progress", "completed", "failed"
    message: str
    error: Optional[str] = None


class FileItem(BaseModel):
    name: str
    path: str
    pathParts: List[str]
    status: str = "pending"  # "ignored" or "pending"
    content: str = ""


class TreeNode(BaseModel):
    """Represents a node in the file tree structure."""
    name: str
    type: str  # "file" or "directory"
    status: str = "pending"  # "ignored", "pending", "scanning", "suspect", "error", "critical"
    path: Optional[str] = None  # Full path for files
    children: Optional[List["TreeNode"]] = None  # Only for directories


# ============================================================================
# CONSTANTS
# ============================================================================

TARGET_PROJECT_DIR = Path(__file__).parent / "target_project"


# ============================================================================
# IGNORE FILE PARSING
# ============================================================================

def load_ignore_patterns() -> Tuple[set, set, set]:
    """
    Load ignore patterns from .llmqaignore file.
    
    Returns:
        Tuple of (directory_patterns, extension_patterns, file_patterns)
    """
    ignore_file = Path(__file__).parent / ".llmqaignore"
    
    directories = set()
    extensions = set()
    files = set()
    
    if not ignore_file.exists():
        #logger.warning(".llmqaignore file not found, using empty patterns")
        return directories, extensions, files
    
    with open(ignore_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            
            # Skip empty lines and comments
            if not line or line.startswith('#'):
                continue
            
            # Directory pattern (ends with /)
            if line.endswith('/'):
                directories.add(line[:-1])  # Remove trailing slash
            # Extension pattern (starts with *)
            elif line.startswith('*.'):
                extensions.add(line[1:])  # Remove leading *
            # Exact file match
            else:
                files.add(line)
    
    return directories, extensions, files


# Load patterns at module level
IGNORED_DIRECTORIES, IGNORED_EXTENSIONS, IGNORED_FILES = load_ignore_patterns()


def determine_file_status(file_path: str) -> str:
    """
    Determine if a file should be ignored or pending for analysis.
    Uses patterns loaded from .llmqaignore file.
    
    Args:
        file_path: The path to the file
        
    Returns:
        'ignored' or 'pending'
    """
    file_name = file_path.split('/')[-1]
    
    # Check if file matches exact file pattern
    if file_name in IGNORED_FILES:
        return "ignored"
    
    # Check file extension
    for ext in IGNORED_EXTENSIONS:
        if file_name.lower().endswith(ext):
            return "ignored"
    
    # Check if file is in an ignored directory
    path_parts = file_path.split('/')
    for part in path_parts[:-1]:  # Exclude filename
        if part in IGNORED_DIRECTORIES:
            return "ignored"
    
    # Check wildcard patterns for hidden files (.*) 
    if '.*' in IGNORED_FILES and file_name.startswith('.'):
        return "ignored"
    
    return "pending"


class ProjectResponse(BaseModel):
    owner: str
    repo: str
    branch: str
    tree: TreeNode  # Hierarchical tree structure (main files)
    ignored_tree: Optional[TreeNode] = None  # Ignored files folder (separate)
    file_count: int
    pending_count: int
    ignored_count: int


# ============================================================================
# URL PARSING
# ============================================================================

def parse_github_url(url: str) -> Tuple[str, str]:
    """
    Extracts owner and repo name from a GitHub URL.
    
    Supports formats:
    - https://github.com/owner/repo
    - https://github.com/owner/repo.git
    
    Args:
        url: GitHub repository URL
        
    Returns:
        Tuple of (owner, repo_name)
        
    Raises:
        ValueError: If URL format is invalid
    """
    match = re.search(r"github\.com/([^/]+)/([^/.]+)", url)
    if not match:
        raise ValueError("Invalid GitHub URL. Expected format: https://github.com/owner/repo")
    return match.group(1), match.group(2)


# ============================================================================
# GITHUB API OPERATIONS
# ============================================================================

def get_project_structure(repo_url: str, token: Optional[str] = None) -> Dict:
    """
    Fetches the complete file structure of a GitHub repository.
    
    Uses GitHub API to recursively get all files without cloning.
    
    Args:
        repo_url: GitHub repository URL
        token: Optional GitHub API token for higher rate limits
        
    Returns:
        Dictionary containing:
        - owner: Repository owner
        - repo: Repository name
        - branch: Default branch name
        - files: List of all file paths
        - error: Error message (if applicable)
    """
    try:
        owner, repo = parse_github_url(repo_url)
    except ValueError as e:
        return {"error": str(e)}
    
    headers = {"Authorization": f"token {token}"} if token else {}
    
    # Get repository metadata and default branch
    repo_metadata = _get_repo_metadata(owner, repo, headers)
    if "error" in repo_metadata:
        return repo_metadata
    
    branch = repo_metadata["default_branch"]
    
    # Get file tree
    files = _get_repo_files(owner, repo, branch, headers)
    
    return {
        "owner": owner,
        "repo": repo,
        "branch": branch,
        "files": files
    }


def _get_repo_metadata(owner: str, repo: str, headers: Dict) -> Dict:
    """
    Fetches repository metadata including the default branch.
    
    Args:
        owner: Repository owner
        repo: Repository name
        headers: HTTP headers with optional authentication
        
    Returns:
        Dictionary with default_branch or error message
    """
    repo_api_url = f"https://api.github.com/repos/{owner}/{repo}"
    
    try:
        response = requests.get(repo_api_url, headers=headers, timeout=10)
        repo_data = response.json()
        
        if "default_branch" not in repo_data:
            return {"error": "Repository not found or inaccessible"}
        
        return {"default_branch": repo_data["default_branch"]}
    except requests.RequestException as e:
        return {"error": f"Failed to fetch repository metadata: {str(e)}"}


def _get_repo_files(owner: str, repo: str, branch: str, headers: Dict) -> List[str]:
    """
    Fetches the complete recursive file tree from GitHub.
    
    Uses recursive=1 to get all files at once (up to API limits).
    
    Args:
        owner: Repository owner
        repo: Repository name
        branch: Branch name
        headers: HTTP headers with optional authentication
        
    Returns:
        List of file paths
    """
    tree_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{branch}?recursive=1"
    
    try:
        response = requests.get(tree_url, headers=headers, timeout=10)
        tree_response = response.json()
        
        if tree_response.get("truncated"):
            logging.warning("WARNING: Tree is truncated. Repository is very large (100k+ files).")
        
        # Filter for files only (type 'blob'), ignore folders (type 'tree')
        files = [
            item["path"] for item in tree_response.get("tree", [])
            if item["type"] == "blob"
        ]
        
        return files
    except requests.RequestException as e:
        logging.error(f"ERROR: Failed to fetch repository tree: {str(e)}")
        return []


def fetch_file_content(
    owner: str,
    repo: str,
    branch: str,
    file_path: str,
    token: Optional[str] = None
) -> Optional[str]:
    """
    Fetches the raw text content of a single file from GitHub.
    
    Does not require cloning the repository.
    
    Args:
        owner: Repository owner
        repo: Repository name
        branch: Branch name
        file_path: Path to file relative to repo root
        token: Optional GitHub API token
        
    Returns:
        File content as string, or None if file cannot be fetched
    """
    raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{file_path}"
    headers = {"Authorization": f"token {token}"} if token else {}
    
    try:
        response = requests.get(raw_url, headers=headers, timeout=10)
        return response.text if response.status_code == 200 else None
    except requests.RequestException:
        return None


# ============================================================================
# TREE FORMATTING
# ============================================================================

def build_tree_string(paths):
    tree = {}
    for path in paths:
        parts = path.split('/')
        current = tree
        for part in parts:
            current = current.setdefault(part, {})
    
    def format_tree(node, indent=0):
        lines = []
        for name, children in sorted(node.items()):
            lines.append("  " * indent + "- " + name)
            lines.extend(format_tree(children, indent + 1))
        return lines

    return "\n".join(format_tree(tree))


def build_pending_tree_string(file_paths: List[str], max_tokens: int = 3000) -> str:
    """
    Step 4: Build OPTIMIZED tree string from only PENDING files.
    Uses compact format and truncates if too large.
    
    Args:
        file_paths: List of all file paths from the repository
        max_tokens: Maximum estimated tokens (4 chars ≈ 1 token)
        
    Returns:
        Optimized string representation of the tree
    """
    pending_paths = [path for path in file_paths if determine_file_status(path) != "ignored"]
    
    # Sort for consistent output
    pending_paths.sort()
    
    # Build compact tree (just paths, one per line)
    compact_tree = "\n".join(pending_paths)
    
    # Estimate tokens (4 chars ≈ 1 token)
    max_chars = max_tokens * 4
    
    if len(compact_tree) <= max_chars:
        return compact_tree
    
    # Truncate if too large - prioritize top-level files and key directories
    print(f"      [WARN]  Tree too large ({len(compact_tree)} chars), truncating to {max_chars} chars")
    
    # Split into categories for smarter truncation
    top_level = []
    src_files = []
    other_files = []
    
    for path in pending_paths:
        depth = path.count('/')
        if depth == 0:
            top_level.append(path)
        elif path.startswith(('src/', 'lib/', 'app/', 'core/', 'main/')):
            src_files.append(path)
        else:
            other_files.append(path)
    
    # Build prioritized list
    prioritized = top_level + src_files + other_files
    
    # Take as many as fit within limit
    result_lines = []
    current_chars = 0
    
    for path in prioritized:
        if current_chars + len(path) + 1 > max_chars:
            result_lines.append(f"... ({len(prioritized) - len(result_lines)} more files truncated)")
            break
        result_lines.append(path)
        current_chars += len(path) + 1
    
    return "\n".join(result_lines)


def build_json_tree(file_paths: List[str], repo_name: str) -> Tuple[TreeNode, int, int]:
    """
    Convert a list of file paths into a hierarchical JSON tree structure.
    Ignored files are collected under a special "Ignored Files" directory.
    
    Args:
        file_paths: List of file paths from the repository
        repo_name: Name of the repository (root node name)
        
    Returns:
        Tuple of (TreeNode root, pending_count, ignored_count)
    """
    # Separate files into pending and ignored
    pending_files = []
    ignored_files = []
    
    for path in file_paths:
        status = determine_file_status(path)
        if status == "ignored":
            ignored_files.append(path)
        else:
            pending_files.append(path)
    
    def build_nested_structure(paths: List[str], file_status: str) -> Dict:
        """Build a nested dict structure from file paths."""
        root = {}
        for path in paths:
            parts = path.split('/')
            current = root
            for i, part in enumerate(parts):
                if part not in current:
                    is_file = (i == len(parts) - 1)
                    current[part] = {
                        "_is_file": is_file,
                        "_path": path if is_file else None,
                        "_status": file_status if is_file else "pending"
                    }
                current = current[part]
        return root
    
    def dict_to_tree_node(name: str, node: Dict) -> TreeNode:
        """Convert nested dict to TreeNode recursively."""
        is_file = node.get("_is_file", False)
        
        if is_file:
            return TreeNode(
                name=name,
                type="file",
                status=node.get("_status", "pending"),
                path=node.get("_path"),
                children=None
            )
        else:
            # It's a directory - collect children
            children = []
            for key, value in sorted(node.items()):
                if not key.startswith("_"):  # Skip metadata keys
                    children.append(dict_to_tree_node(key, value))
            
            return TreeNode(
                name=name,
                type="directory",
                status="pending",
                path=None,
                children=children if children else None
            )
    
    # Build the main tree structure from pending files
    pending_structure = build_nested_structure(pending_files, "pending")
    
    # Build the root node with pending files
    main_children = []
    for key, value in sorted(pending_structure.items()):
        if not key.startswith("_"):
            main_children.append(dict_to_tree_node(key, value))
    
    # Create root node (main files only)
    root = TreeNode(
        name=repo_name,
        type="directory",
        status="pending",
        path=None,
        children=main_children
    )
    
    # Build the "Ignored Files" directory as a HIERARCHICAL tree (same structure as main)
    ignored_folder = None
    if ignored_files:
        # Use the same nested structure builder for ignored files
        ignored_structure = build_nested_structure(ignored_files, "ignored")
        
        # Convert to TreeNode hierarchy
        ignored_children = []
        for key, value in sorted(ignored_structure.items()):
            if not key.startswith("_"):
                ignored_children.append(dict_to_tree_node(key, value))
        
        ignored_folder = TreeNode(
            name="Ignored Files",
            type="directory",
            status="ignored",
            path=None,
            children=ignored_children
        )
    
    return root, ignored_folder, len(pending_files), len(ignored_files)





# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/")
async def root():
    """Health check endpoint."""
    return {"status": "ok", "message": "Living Tree Code Inspector API is running"}




# ============================================================================
# STAGE 1: ELIMINATOR ENDPOINT
# ============================================================================

class EliminatorResponse(BaseModel):
    """Response model for the eliminator endpoint."""
    owner: str
    repo: str
    branch: str
    tree: TreeNode  # Updated tree with more ignored files
    ignored_tree: Optional[TreeNode] = None
    file_count: int
    pending_count: int
    ignored_count: int
    llm_ignored_count: int  # Number of files LLM suggested to ignore
    new_patterns_added: int  # Number of new patterns added to ignore file

async def eliminate_repository_stream(request: GitHubUrlRequest):
    """
    Generator function that yields SSE events for each phase of the elimination process (Stage 1).
    """
    # Generate or use provided session_id
    session_id = request.session_id or datetime.now().strftime("%Y%m%d_%H%M%S_") + str(uuid.uuid4())[:8]
    pipeline_logger = PipelineLogger(session_id=session_id)
    try:
        # Start logging session
        pipeline_logger.start_session(request.url)
        # Phase 1: GitHub Communication - Start
        yield f"data: {json.dumps({'phase': 'github-communication', 'status': 'in-progress', 'message': 'Connecting to GitHub repository...'})}\n\n"
        print("\n" + "=" * 60)
        print("[START] ELIMINATOR PIPELINE START")
        print("=" * 60)
        # Step 1: Receive GitHub URL
        print(f"\n[1/8] [IN] RECEIVE URL")
        print(f"      URL: {request.url}")
        # Step 2: Get file tree from GitHub
        print(f"\n[2/8] [TREE] FETCH FILE TREE FROM GITHUB")
        project_data = get_project_structure(request.url)
        if "error" in project_data:
            print(f"      [ERROR] ERROR: {project_data['error']}")
            pipeline_logger.error(f"GitHub fetch failed: {project_data['error']}")
            yield f"data: {json.dumps({'phase': 'github-communication', 'status': 'failed', 'message': 'Failed to fetch repository', 'error': project_data['error']})}\n\n"
            return
        all_files = project_data["files"]
        print(f"      ✓ Found {len(all_files)} total files")
        pipeline_logger.info(f"GitHub fetch completed: {len(all_files)} files found")
        # Phase 1: GitHub Communication - Complete
        yield f"data: {json.dumps({'phase': 'github-communication', 'status': 'completed', 'message': f'Successfully fetched {len(all_files)} files'})}\n\n"
        # Phase 2: Elimination - Start
        yield f"data: {json.dumps({'phase': 'elimination', 'status': 'in-progress', 'message': 'Analyzing file tree to identify ignorable files...'})}\n\n"
        pipeline_logger.stage_elimination_start(len(all_files))
        try:
            # Step 3: Compare with base ignore file
            print(f"\n[3/8] [LIST] COMPARE WITH BASE IGNORE FILE")
            initial_pending = [f for f in all_files if determine_file_status(f) != "ignored"]
            initial_ignored = [f for f in all_files if determine_file_status(f) == "ignored"]
            print(f"      ✓ Ignored by base: {len(initial_ignored)}")
            print(f"      ✓ Pending files: {len(initial_pending)}")
            # Step 4: Remove ignored, build tree string
            print(f"\n[4/8] [BUILD] BUILD PENDING TREE STRING")
            pending_tree_string = build_pending_tree_string(all_files)
            print(f"      ✓ Tree built ({len(pending_tree_string)} chars)")
            # Log the tree string being sent to LLM
            pipeline_logger.stage_elimination_llm_call(pending_tree_string)
            # Step 5: Send to LLM (with state machine to prevent duplicate calls)
            print(f"\n[5/8] [LLM] SEND TO LLM")
            DRY_RUN = False  # Set to True to skip LLM call (for testing)
            print(f"      DRY_RUN = {DRY_RUN}")
            
            # Use state machine to prevent concurrent requests from calling LLM twice
            current_state = get_session_state(session_id)
            
            if current_state == "idle":
                # Mark as processing immediately
                set_session_state(session_id, "processing")
                try:
                    # Call LLM and cache result
                    llm_result = get_llm_ignore_list(pending_tree_string, dry_run=DRY_RUN)
                    cache_result(session_id, "elimination", llm_result)
                    set_session_state(session_id, "completed")
                    print(f"      ✓ LLM call completed and cached")
                except Exception as e:
                    # Reset to idle on error to allow retries
                    set_session_state(session_id, "idle")
                    raise
            elif current_state == "completed":
                # Already completed, use cached result
                cached = get_cached_result(session_id, "elimination")
                if cached:
                    print(f"      ✓ Using cached result for elimination phase")
                    llm_result = cached
                else:
                    print(f"      ⚠️  State is completed but cache missing, re-running...")
                    set_session_state(session_id, "processing")
                    try:
                        llm_result = get_llm_ignore_list(pending_tree_string, dry_run=DRY_RUN)
                        cache_result(session_id, "elimination", llm_result)
                        set_session_state(session_id, "completed")
                    except Exception as e:
                        set_session_state(session_id, "idle")
                        raise
            else:  # "processing"
                print(f"      Elimination already processing, skipping duplicate request")
                return
            
            llm_ignore_list = llm_result.get("ignore_list", [])
            token_info = llm_result.get("token_info", {})
            # Log LLM response
            pipeline_logger.stage_elimination_llm_response(
                json.dumps(llm_ignore_list, indent=2),
                token_info
            )
            print(f"      ✓ LLM suggests ignoring {len(llm_ignore_list)} files:")
            for item in llm_ignore_list[:10]:  # Show first 10
                print(f"        - {item}")
            if len(llm_ignore_list) > 10:
                print(f"        ... and {len(llm_ignore_list) - 10} more")
            # Step 6: Append to ignore file
            print(f"\n[6/8] [WRITE] APPEND TO IGNORE FILE")
            ignore_file_path = Path(__file__).parent / ".llmqaignore"
            new_patterns_added = append_to_ignore_file(llm_ignore_list, str(ignore_file_path))
            print(f"      ✓ Added {new_patterns_added} new patterns")
            # Step 7: Reload ignore patterns
            print(f"\n[7/8] [RELOAD] RELOAD IGNORE PATTERNS")
            global IGNORED_DIRECTORIES, IGNORED_EXTENSIONS, IGNORED_FILES
            IGNORED_DIRECTORIES, IGNORED_EXTENSIONS, IGNORED_FILES = load_ignore_patterns()
            total_patterns = len(IGNORED_DIRECTORIES) + len(IGNORED_EXTENSIONS) + len(IGNORED_FILES)
            print(f"      ✓ Loaded {total_patterns} total patterns")
            # Step 8: Build final JSON tree
            print(f"\n[8/8] [PACK] BUILD FINAL JSON TREE")
            tree_root, ignored_tree, pending_count, ignored_count = build_json_tree(
                all_files,
                project_data["repo"]
            )
            print(f"      ✓ Final pending: {pending_count}")
            print(f"      ✓ Final ignored: {ignored_count}")
            # Log elimination completion
            pipeline_logger.stage_elimination_complete({
                'ignored_count': ignored_count,
                'pending_count': pending_count,
                'llm_ignored_count': len(llm_ignore_list),
                'new_patterns_added': new_patterns_added
            })
            print("\n" + "=" * 60)
            print("[DONE] ELIMINATION PIPELINE COMPLETE")
            print(f"   {len(all_files)} total → {pending_count} pending, {ignored_count} ignored")
            print("=" * 60 + "\n")
            # Phase 2: Elimination - Complete
            yield f"data: {json.dumps({'phase': 'elimination', 'status': 'completed', 'message': f'Eliminated {ignored_count} files, {pending_count} files pending analysis'})}\n\n"
            # Collect pending file paths for investigation phase
            pending_file_paths = [f for f in all_files if determine_file_status(f) != "ignored"]
            # Send final data with the tree structure (include session_id for subsequent phases)
            final_data = {
                "phase": "data",
                "status": "completed",
                "data": {
                    "owner": project_data["owner"],
                    "repo": project_data["repo"],
                    "branch": project_data["branch"],
                    "tree": tree_root.dict(),
                    "ignored_tree": ignored_tree.dict() if ignored_tree else None,
                    "file_count": len(all_files),
                    "pending_count": pending_count,
                    "ignored_count": ignored_count,
                    "pending_files": pending_file_paths,  # Include for investigation phase
                    "session_id": pipeline_logger.session_id  # Pass session_id to continue logging
                }
            }
            yield f"data: {json.dumps(final_data)}\n\n"
            # Phase 3: Investigation - Signal ready to start
            yield f"data: {json.dumps({'phase': 'investigation', 'status': 'ready', 'message': 'Ready to start investigation phase - call /api/investigate to download files'})}\n\n"
        except Exception as e:
            print(f"\n[ERROR] ELIMINATION ERROR: {str(e)}")
            yield f"data: {json.dumps({'phase': 'elimination', 'status': 'failed', 'message': 'Elimination process failed', 'error': str(e)})}\n\n"
            return
    except Exception as e:
        print(f"\n[ERROR] PIPELINE ERROR: {str(e)}")
        yield f"data: {json.dumps({'phase': 'error', 'status': 'failed', 'message': 'Elimination pipeline failed', 'error': str(e)})}\n\n"




class InvestigateRequest(BaseModel):
    """Request model for the investigate endpoint."""
    owner: str
    repo: str
    branch: str
    pending_files: List[str]  # List of file paths to download
    token: Optional[str] = None
    session_id: Optional[str] = None  # Session ID from elimination phase for logging continuity

@app.post("/api/eliminate")
async def eliminate_files_sse(request: GitHubUrlRequest):
    """
    Stage 1 Eliminator - Uses LLM to identify and eliminate irrelevant files.
    Returns real-time phase updates via Server-Sent Events (SSE).
    """
    return StreamingResponse(
        eliminate_repository_stream(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"  # Disable buffering in nginx
        }
    )


# ============================================================================
# STAGE 2: INVESTIGATOR ENDPOINT
# ============================================================================

def clear_target_project_folder():
    """
    Clear the target_project folder before downloading new files.
    """
    target_dir = Path(__file__).parent / "target_project"
    if target_dir.exists():
        import shutil
        shutil.rmtree(target_dir)
    target_dir.mkdir(exist_ok=True)
    return target_dir


def save_file_to_target(target_dir: Path, file_path: str, content: str) -> bool:
    """
    Save a file to the target_project folder, preserving directory structure.
    """
    try:
        full_path = target_dir / file_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content, encoding='utf-8')
        return True
    except Exception as e:
        #logger.error(f"Failed to save file {file_path}: {e}")
        return False


async def investigate_repository_stream(request: InvestigateRequest):
    """
    Generator function that yields SSE events for the investigation phase.
    1. Downloads pending files to target_project folder
    2. Calls investigator module for upload + LLM analysis
    """
    # Reuse session logger from elimination phase or create new one
    pipeline_logger = PipelineLogger(session_id=request.session_id)
    
    try:
        # Phase: Investigation - Start
        yield f"data: {json.dumps({'phase': 'investigation', 'status': 'in-progress', 'message': 'Starting investigation phase...'})}\n\n"
        
        print("\n" + "=" * 60)
        print("[STAGE 2] INVESTIGATION PIPELINE START")
        print("=" * 60)
        
        # Log investigation start
        pipeline_logger.stage_investigation_start(len(request.pending_files))
        
        # Step 1: Clear target folder and download files
        print(f"\n[1/3] CLEAR TARGET FOLDER")
        target_dir = clear_target_project_folder()
        print(f"      > Target folder ready: {target_dir}")
        
        yield f"data: {json.dumps({'phase': 'investigation', 'status': 'in-progress', 'message': 'Downloading files from GitHub...'})}\n\n"
        
        # Step 2: Download files
        print(f"\n[2/3] DOWNLOAD FILES")
        total_files = len(request.pending_files)
        downloaded = 0
        failed = 0
        
        for i, file_path in enumerate(request.pending_files):
            if i % 10 == 0 or i == total_files - 1:
                progress_data = {
                    'phase': 'investigation',
                    'status': 'in-progress',
                    'message': f'Downloading file {i + 1}/{total_files}',
                    'progress': {'current': i + 1, 'total': total_files}
                }
                yield f"data: {json.dumps(progress_data)}\n\n"
            
            content = fetch_file_content(
                request.owner,
                request.repo,
                request.branch,
                file_path,
                request.token
            )
            
            if content is not None:
                if save_file_to_target(target_dir, file_path, content):
                    downloaded += 1
                    print(f"      ✓ Downloaded: {file_path}")
                else:
                    failed += 1
            else:
                failed += 1
            
            await asyncio.sleep(0.05)
        
        print(f"      ✓ Downloaded: {downloaded} files, Failed: {failed}")
        pipeline_logger.stage_investigation_download(downloaded, failed)
        
        # Step 3: Call investigator module for upload + LLM analysis
        yield f"data: {json.dumps({'phase': 'investigation', 'status': 'in-progress', 'message': 'Analyzing files with AI...'})}\n\n"
        
        print(f"\n[3/3] [LLM] CALLING INVESTIGATOR MODULE")
        
        # Use state machine to prevent concurrent requests from calling LLM twice
        current_state = get_session_state(request.session_id)
        
        if current_state == "idle" or current_state == "completed":
            # Only process if idle or was completed before (allow investigation after elimination)
            set_session_state(request.session_id, "processing")
            try:
                # Check if result is already cached
                cached = get_cached_result(request.session_id, "investigation")
                if cached:
                    print(f"      ✓ Using cached result for investigation phase")
                    investigation_report = cached.get("report", [])
                    uploaded_refs = cached.get("uploaded_refs", [])
                    token_info = cached.get("token_info", {})
                else:
                    # Call investigator and cache result
                    investigation_report, uploaded_refs, token_info = investigate_files(target_dir, logger=pipeline_logger)
                    cache_result(request.session_id, "investigation", {
                        "report": investigation_report,
                        "uploaded_refs": uploaded_refs,
                        "token_info": token_info
                    })
                    print(f"      ✓ Investigation completed and cached")
                set_session_state(request.session_id, "completed")
            except Exception as e:
                # Reset to idle on error to allow retries
                set_session_state(request.session_id, "idle")
                raise
        else:  # "processing"
            print(f"      ℹ️  Investigation already processing, skipping duplicate request")
            return
        
        if not investigation_report:
            pipeline_logger.warning("No files to analyze in investigation")
            yield f"data: {json.dumps({'phase': 'investigation', 'status': 'failed', 'message': 'No files to analyze', 'error': 'No files downloaded'})}\n\n"
            return
        
        # Count categories
        categories = {"ignore": 0, "suspect": 0, "error": 0}
        for item in investigation_report:
            cat = item.get("category", "ignore")
            categories[cat] = categories.get(cat, 0) + 1
        
        # Log investigation completion
        pipeline_logger.stage_investigation_complete(investigation_report, categories)
        
        print("\n" + "=" * 60)
        print("[DONE] INVESTIGATION COMPLETE")
        print(f"   [IGNORE]: {categories['ignore']} | [SUSPECT]: {categories['suspect']} | [ERROR]: {categories['error']}")
        print("=" * 60 + "\n")
        
        # Phase: Investigation - Complete (include session_id for identification phase)
        complete_data = {
            'phase': 'investigation',
            'status': 'completed',
            'message': f'Investigation complete - {len(investigation_report)} files analyzed',
            'data': {
                'downloaded': downloaded,
                'failed': failed,
                'report': investigation_report,
                'summary': categories,
                'tokens': token_info,
                'session_id': pipeline_logger.session_id  # Pass session_id to continue logging
            }
        }
        yield f"data: {json.dumps(complete_data)}\n\n"
        
    except Exception as e:
        print(f"\n[ERROR] INVESTIGATION ERROR: {str(e)}")
        pipeline_logger.error(f"Investigation error: {str(e)}")
        delete_all_google_files()
        error_data = {
            'phase': 'investigation',
            'status': 'failed',
            'message': 'Investigation phase failed',
            'error': str(e)
        }
        yield f"data: {json.dumps(error_data)}\n\n"


@app.post("/api/investigate")
async def investigate_repository(request: InvestigateRequest):
    """
    Stage 2 Investigator - Downloads files and performs risk categorization.
    Returns real-time progress updates via Server-Sent Events.
    """
    return StreamingResponse(
        investigate_repository_stream(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


# ============================================================================
# STAGE 3: IDENTIFICATION ENDPOINT
# ============================================================================

class IdentifyRequest(BaseModel):
    """Request model for the identification endpoint."""
    investigation_report: List[Dict]  # Output from investigation phase
    session_id: Optional[str] = None  # Session ID from investigation phase for logging continuity


class GenerateFileRequest(BaseModel):
    """Request model for the file generation endpoint."""
    file_name: str
    file_path: str  # Path to the source file (used to retrieve Google file reference)
    analysis_reason: Optional[str] = None
    findings: Optional[List[Dict]] = None
    session_id: Optional[str] = None


async def identify_issues_stream(request: IdentifyRequest):
    """
    Generator function that yields SSE events for the identification phase.
    Calls identifier module for deep-dive analysis on suspect/error files.
    """
    # Reuse session logger from investigation phase or create new one
    pipeline_logger = PipelineLogger(session_id=request.session_id)
    
    try:
        # Phase: Identification - Start
        yield f"data: {json.dumps({'phase': 'identification', 'status': 'in-progress', 'message': 'Starting identification phase...'})}\n\n"
        
        print("\n" + "=" * 60)
        print("[STAGE 3] IDENTIFICATION PIPELINE START")
        print("=" * 60)
        
        # Filter for suspect and error files only
        high_risk_files = [
            f for f in request.investigation_report 
            if f.get("category") in ["suspect", "error"]
        ]
        
        if not high_risk_files:
            print("   [DONE] No suspect or error files to analyze!")
            pipeline_logger.stage_identification_skipped()
            # NOTE: Google files are NOT deleted here - they may be needed for creation phase
            # Cleanup will happen via /api/cleanup endpoint after all tests are generated
            # Clear target_project folder (local disk only)
            clear_target_project_folder()
            print(f"   [CLEAN] Cleared target_project folder")
            pipeline_logger.log_cleanup(0, True)
            
            yield f"data: {json.dumps({'phase': 'identification', 'status': 'completed', 'message': 'No high-risk files to analyze', 'data': {'findings': {}, 'summary': {}}})}\n\n"
            return
        
        yield f"data: {json.dumps({'phase': 'identification', 'status': 'in-progress', 'message': f'Analyzing {len(high_risk_files)} high-risk files...'})}\n\n"
        
        # Get uploaded files from Google (reuse from investigation)
        print(f"\n[1/2] [REUSE]  REUSING UPLOADED FILES")
        uploaded_files = get_uploaded_files_from_google()
        print(f"      Found {len(uploaded_files)} files on Google")
        
        # Call identifier module with logger
        print(f"\n[2/2] [ANALYZE] CALLING IDENTIFIER MODULE")
        
        # Use state machine to prevent concurrent requests from calling LLM twice
        current_state = get_session_state(request.session_id)
        
        if current_state == "idle" or current_state == "completed":
            # Only process if idle or was completed before
            set_session_state(request.session_id, "processing")
            try:
                # Check if result is already cached
                cached = get_cached_result(request.session_id, "identification")
                if cached:
                    print(f"      ✓ Using cached result for identification phase")
                    all_findings = cached.get("findings", {})
                    token_info = cached.get("token_info", {})
                else:
                    # Call identifier and cache result
                    all_findings, token_info = identify_issues(request.investigation_report, uploaded_files, logger=pipeline_logger)
                    cache_result(request.session_id, "identification", {
                        "findings": all_findings,
                        "token_info": token_info
                    })
                    print(f"      ✓ Identification completed and cached")
                set_session_state(request.session_id, "completed")
            except Exception as e:
                # Reset to idle on error to allow retries
                set_session_state(request.session_id, "idle")
                raise
        else:  # "processing"
            print(f"      ℹ️  Identification already processing, skipping duplicate request")
            return
        
        # Count findings by severity and category
        severity_counts = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
        category_counts = {"critical": 0, "error": 0}
        for file_data in all_findings.values():
            findings_list = file_data.get("findings", []) if isinstance(file_data, dict) else file_data
            category = file_data.get("category", "error") if isinstance(file_data, dict) else "error"
            category_counts[category] = category_counts.get(category, 0) + 1
            for f in findings_list:
                sev = f.get("severity", "Low")
                severity_counts[sev] = severity_counts.get(sev, 0) + 1
        
        total_findings = sum(severity_counts.values())
        
        # NOTE: Google files are NOT deleted here - they are needed for creation phase
        # Cleanup will happen via /api/cleanup endpoint after all tests are generated
        # Clear target_project folder (local disk only)
        clear_target_project_folder()
        print(f"      [CLEAN] Cleared target_project folder")
        
        # Log cleanup (no Google file deletion)
        pipeline_logger.log_cleanup(0, True)
        
        # Log end session with summary
        pipeline_logger.end_session({
            'Total Files Analyzed': len(all_findings),
            'Total Issues Found': total_findings,
            'Critical': severity_counts['Critical'],
            'High': severity_counts['High'],
            'Medium': severity_counts['Medium'],
            'Low': severity_counts['Low']
        })
        
        print("\n" + "=" * 60)
        print("[DONE] IDENTIFICATION COMPLETE")
        print(f"   Categories: Critical: {category_counts.get('critical', 0)} | Error: {category_counts.get('error', 0)}")
        print(f"   Severities: Critical: {severity_counts['Critical']} | High: {severity_counts['High']} | Medium: {severity_counts['Medium']} | Low: {severity_counts['Low']}")
        print("=" * 60 + "\n")
        
        # Phase: Identification - Complete
        complete_data = {
            'phase': 'identification',
            'status': 'completed',
            'message': f'Identification complete - {total_findings} issues found',
            'data': {
                'findings': all_findings,
                'summary': severity_counts,
                'categories': category_counts,
                'tokens': token_info
            }
        }
        yield f"data: {json.dumps(complete_data)}\n\n"
        
    except Exception as e:
        print(f"\n[ERROR] IDENTIFICATION ERROR: {str(e)}")
        pipeline_logger.error(f"Identification error: {str(e)}")
        delete_all_google_files()
        error_data = {
            'phase': 'identification',
            'status': 'failed',
            'message': 'Identification phase failed',
            'error': str(e)
        }
        yield f"data: {json.dumps(error_data)}\n\n"


@app.post("/api/identify")
async def identify_issues_endpoint(request: IdentifyRequest):
    """
    Stage 3 Identifier - Deep-dive analysis on suspect/error files.
    Returns real-time progress updates via Server-Sent Events.
    """
    return StreamingResponse(
        identify_issues_stream(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


# ============================================================================
# FILE CREATION ENDPOINT (STAGE 4: CREATOR)
# ============================================================================

# Storage directory for generated tests
CREATED_TESTS_DIR = Path(__file__).parent / "created_tests"


@app.post("/api/create")
async def create_test_file(request: GenerateFileRequest):
    """
    Stage 4: Generate a verified Python test file using the Creator LLM.
    
    Retrieves the source file from Google, sends it with findings to the LLM,
    and saves the generated test code to the created_tests directory.
    """
    print("\n" + "=" * 60)
    print("[STAGE 4] CREATION PIPELINE START")
    print(f"   File: {request.file_name}")
    print(f"   Path: {request.file_path}")
    print(f"   Findings: {len(request.findings or [])} issues")
    print("=" * 60)
    
    # Initialize logger if session_id provided
    pipeline_logger = None
    session_id = request.session_id
    if session_id:
        pipeline_logger = PipelineLogger(session_id=session_id)
        pipeline_logger.info(f"Creation stage started for: {request.file_name}")
    
    # Use state machine to prevent duplicate creation from React strict mode
    if session_id:
        current_state = get_session_state(session_id)
        
        if current_state == "idle":
            # Mark as processing immediately
            set_session_state(session_id, "processing")
        elif current_state == "completed":
            # Already completed, use cached result
            cached = get_cached_result(session_id, "creation")
            if cached:
                print(f"      ✓ Using cached result for creation phase")
                if pipeline_logger:
                    pipeline_logger.info("Using cached creation result (duplicate request)")
                return cached
            else:
                print(f"      ⚠️  State is completed but cache missing, re-running...")
                set_session_state(session_id, "processing")
        else:  # "processing"
            print(f"      Creation already processing, skipping duplicate request")
            if pipeline_logger:
                pipeline_logger.info("Skipped duplicate creation request (already processing)")
            return {"status": "processing", "message": "Creation already in progress"}
    
    try:
        # Step 1: Retrieve the file reference from Google
        print(f"\n[1/2] Retrieving file reference from Google...")
        if pipeline_logger:
            pipeline_logger.info(f"Retrieving Google file reference: {request.file_path}")
        
        file_ref = get_file_ref_from_google(request.file_path)
        
        if not file_ref:
            error_msg = f"Source file not found on Google: {request.file_path}"
            print(f"   ❌ {error_msg}")
            if pipeline_logger:
                pipeline_logger.error(error_msg)
            if session_id:
                set_session_state(session_id, "idle")
            raise HTTPException(
                status_code=404, 
                detail=f"{error_msg}. Make sure identification phase completed successfully."
            )
        
        print(f"   ✅ Found file reference: {file_ref.display_name}")
        if pipeline_logger:
            pipeline_logger.info(f"Successfully retrieved file reference: {file_ref.display_name}")
        
        # Step 2: Call the Creator LLM to generate verified test code
        print(f"\n[2/2] Generating verified test with Creator LLM...")
        if pipeline_logger:
            pipeline_logger.info(f"Calling Creator LLM with {len(request.findings or [])} findings")
        
        findings_data = request.findings or []
        
        file_path, file_content, token_info = create_verified_trigger(
            file_ref=file_ref,
            findings_data=findings_data,
            storage_dir=CREATED_TESTS_DIR,
            logger=pipeline_logger
        )
        
        if not file_path or not file_content:
            error_msg = f"Failed to generate test for: {request.file_name}"
            print(f"   ❌ {error_msg}")
            if pipeline_logger:
                pipeline_logger.error(error_msg)
            if session_id:
                set_session_state(session_id, "idle")
            raise HTTPException(
                status_code=500,
                detail=f"{error_msg}. The LLM may have encountered an issue."
            )
        
        # Extract just the filename from the full path
        generated_filename = Path(file_path).name
        
        print("\n" + "=" * 60)
        print("[DONE] CREATION COMPLETE")
        print(f"   Generated: {generated_filename}")
        print(f"   Saved to: {file_path}")
        print(f"   Tokens: {token_info.get('total_tokens', 0)}")
        print("=" * 60 + "\n")
        
        if pipeline_logger:
            pipeline_logger.info(f"Test file created successfully: {generated_filename}")
            pipeline_logger.info(f"Token usage: {token_info.get('total_tokens', 0)} total tokens")
            pipeline_logger.end_session({"Created Test File": generated_filename, "Tokens Used": token_info.get('total_tokens', 0)})
        
        # Prepare response
        response = {
            "id": f"generated-{Path(request.file_name).stem}-{datetime.now().timestamp()}",
            "name": generated_filename,
            "path": generated_filename,
            "status": "pending",
            "content": file_content,
            "isFolder": False,
            "tokens": token_info
        }
        
        # Cache result and mark as completed
        if session_id:
            cache_result(session_id, "creation", response)
            set_session_state(session_id, "completed")
        
        return response
    
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception as e:
        # Reset to idle on any other error
        if session_id:
            set_session_state(session_id, "idle")
        raise


# ============================================================================
# CLEANUP ENDPOINT - Call after all tests are generated
# ============================================================================

@app.post("/api/cleanup")
async def cleanup_resources(session_id: Optional[str] = None):
    """
    Cleanup Google Cloud files and generated tests after all operations are complete.
    Should be called by frontend when user is done generating tests.
    """
    import shutil
    
    print("\n" + "=" * 60)
    print("[CLEANUP] CLEANING UP RESOURCES")
    print("=" * 60)
    
    # Initialize logger if session_id provided
    pipeline_logger = None
    if session_id:
        pipeline_logger = PipelineLogger(session_id=session_id)
        pipeline_logger.info("Cleanup phase started")
    
    print(f"\n[1/2] Deleting files from Google Cloud...")
    if pipeline_logger:
        pipeline_logger.info("Deleting uploaded files from Google Cloud")
    
    # Delete all files from Google
    deleted_count = cleanup_google_files()
    
    # Clear the file reference mapping
    clear_google_file_refs_mapping()
    
    print(f"   ✅ Deleted {deleted_count} files from Google")
    print(f"   ✅ Cleared file reference mapping")
    if pipeline_logger:
        pipeline_logger.info(f"Successfully deleted {deleted_count} files from Google Cloud")
        pipeline_logger.info("Cleared file reference mapping")
    
    # Delete created_tests directory
    print(f"\n[2/2] Deleting created_tests directory...")
    if pipeline_logger:
        pipeline_logger.info("Deleting created_tests directory")
    
    created_tests_dir = Path(__file__).parent / "created_tests"
    tests_deleted = 0
    try:
        if created_tests_dir.exists():
            shutil.rmtree(created_tests_dir)
            created_tests_dir.mkdir(exist_ok=True)  # Recreate empty directory
            tests_deleted = 1
            print(f"   ✅ Cleared created_tests directory")
            if pipeline_logger:
                pipeline_logger.info("Successfully cleared created_tests directory")
    except Exception as e:
        print(f"   ⚠️ Could not delete created_tests: {e}")
        if pipeline_logger:
            pipeline_logger.warning(f"Could not delete created_tests: {e}")
    
    if pipeline_logger:
        pipeline_logger.end_session({
            "Google Files Deleted": deleted_count,
            "File Mapping Cleared": True,
            "Created Tests Cleared": tests_deleted > 0,
            "Status": "Cleanup Complete"
        })
    
    print("=" * 60 + "\n")
    
    return {
        "status": "success",
        "message": f"Cleaned up {deleted_count} files from Google and cleared test directory",
        "deleted_count": deleted_count,
        "tests_cleared": tests_deleted > 0
    }


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    print("Starting Living Tree Code Inspector API...")
    print("API docs available at: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)

