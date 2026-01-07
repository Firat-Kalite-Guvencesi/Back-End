"""
Pipeline Logger - Comprehensive logging for LLM-QA stages
Logs phase statistics, token counts, and LLM outputs
"""

import os
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional

# Base logs directory
LOGS_BASE_DIR = Path(__file__).parent.parent / "logs"
LOGS_BASE_DIR.mkdir(exist_ok=True)

# Global registry to track active logger instances and prevent duplicates
_active_loggers = {}


def get_log_file_path(session_id: str) -> Path:
    """
    Get log file path for a specific session.
    Logs are grouped by day in folders, with one file per run.
    
    Structure: logs/YYYY-MM-DD/pipeline_YYYYMMDD_HHMMSS.log
    """
    date_str = datetime.now().strftime("%Y-%m-%d")
    day_folder = LOGS_BASE_DIR / date_str
    day_folder.mkdir(exist_ok=True)
    return day_folder / f"pipeline_{session_id}.log"


class PipelineLogger:
    """Logger for the LLM-QA pipeline stages."""
    
    def __new__(cls, session_id: str = None):
        """
        Override __new__ to return the existing instance if one exists for this session_id.
        This ensures only ONE log file is created per session_id across all phases.
        """
        session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Check if we already have an active logger for this session
        if session_id in _active_loggers:
            return _active_loggers[session_id]
        
        # Create new instance
        instance = super().__new__(cls)
        _active_loggers[session_id] = instance
        return instance
    
    def __init__(self, session_id: str = None):
        # Prevent re-initialization of existing instances
        if hasattr(self, '_initialized'):
            return
        
        # Session tracking - reuse existing or create new
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create unique logger name to avoid conflicts between sessions
        self.logger = logging.getLogger(f"PipelineLogger_{self.session_id}")
        self.logger.setLevel(logging.DEBUG)
        
        # Only add handlers if they don't already exist for this logger
        if not self.logger.handlers:
            # File handler - one file per run, grouped in day folders
            file_handler = logging.FileHandler(get_log_file_path(self.session_id), encoding='utf-8')
            file_handler.setLevel(logging.DEBUG)
            
            # Console handler (for important messages)
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            
            # Formatter
            formatter = logging.Formatter(
                '%(asctime)s | %(levelname)s | %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            file_handler.setFormatter(formatter)
            console_handler.setFormatter(formatter)
            
            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)
        
        self._initialized = True
        
        # Token tracking per stage
        self.total_tokens = {
            'elimination': {'input': 0, 'output': 0},
            'investigation': {'input': 0, 'output': 0},
            'identification': {'input': 0, 'output': 0}
        }
    
    # =========================================================================
    # BASIC LOGGING METHODS
    # =========================================================================
    
    def info(self, message: str):
        """Log info message."""
        self.logger.info(message)
    
    def debug(self, message: str):
        """Log debug message."""
        self.logger.debug(message)
    
    def warning(self, message: str):
        """Log warning message."""
        self.logger.warning(message)
    
    def error(self, message: str):
        """Log error message."""
        self.logger.error(message)
    
    def _separator(self, char: str = "=", length: int = 80) -> str:
        return char * length
    
    def start_session(self, repo_url: str):
        """Log the start of a new analysis session."""
        self.logger.info("")
        self.logger.info(self._separator("="))
        self.logger.info(f"[START] NEW ANALYSIS SESSION: {self.session_id}")
        self.logger.info(self._separator("="))
        self.logger.info(f"Repository: {repo_url}")
        self.logger.info(f"Started: {datetime.now().isoformat()}")
        self.logger.info(self._separator("-"))
    
    def end_session(self, summary: Dict[str, Any] = None):
        """Log the end of an analysis session with summary."""
        self.logger.info("")
        self.logger.info(self._separator("="))
        self.logger.info(f"[DONE] SESSION COMPLETE: {self.session_id}")
        self.logger.info(self._separator("="))
        
        # Total tokens across all stages
        total_input = sum(s['input'] for s in self.total_tokens.values())
        total_output = sum(s['output'] for s in self.total_tokens.values())
        
        self.logger.info("[TOKENS] TOTAL TOKEN USAGE:")
        self.logger.info(f"   Elimination:    Input: {self.total_tokens['elimination']['input']:,} | Output: {self.total_tokens['elimination']['output']:,}")
        self.logger.info(f"   Investigation:  Input: {self.total_tokens['investigation']['input']:,} | Output: {self.total_tokens['investigation']['output']:,}")
        self.logger.info(f"   Identification: Input: {self.total_tokens['identification']['input']:,} | Output: {self.total_tokens['identification']['output']:,}")
        self.logger.info(f"   -----------------------------------------")
        self.logger.info(f"   TOTAL:          Input: {total_input:,} | Output: {total_output:,} | Combined: {total_input + total_output:,}")
        
        if summary:
            self.logger.info("")
            self.logger.info("[SUMMARY] FINAL SUMMARY:")
            for key, value in summary.items():
                self.logger.info(f"   {key}: {value}")
        
        self.logger.info(f"Ended: {datetime.now().isoformat()}")
        self.logger.info(self._separator("="))
        self.logger.info("")
    
    # =========================================================================
    # STAGE 1: ELIMINATION
    # =========================================================================
    
    def stage_elimination_start(self, total_files: int):
        """Log elimination stage start."""
        self.logger.info("")
        self.logger.info(self._separator("="))
        self.logger.info("[STAGE 1] ELIMINATION")
        self.logger.info(self._separator("="))
        self.logger.info(f"Total files to analyze: {total_files}")
    
    def stage_elimination_llm_call(self, file_tree: str):
        """Log the LLM call for elimination."""
        self.logger.debug("")
        self.logger.debug("[LLM-IN] ELIMINATION LLM INPUT:")
        self.logger.debug(self._separator("-", 40))
        # Truncate if too long
        if len(file_tree) > 5000:
            self.logger.debug(file_tree[:5000] + "\n... [TRUNCATED]")
        else:
            self.logger.debug(file_tree)
        self.logger.debug(self._separator("-", 40))
    
    def stage_elimination_llm_response(self, response_text: str, token_info: Dict[str, int]):
        """Log the LLM response for elimination."""
        self.logger.debug("")
        self.logger.debug("[LLM-OUT] ELIMINATION LLM OUTPUT:")
        self.logger.debug(self._separator("-", 40))
        self.logger.debug(response_text)
        self.logger.debug(self._separator("-", 40))
        
        # Log token usage
        input_tokens = token_info.get('input_tokens', 0)
        output_tokens = token_info.get('output_tokens', 0)
        
        self.total_tokens['elimination']['input'] += input_tokens
        self.total_tokens['elimination']['output'] += output_tokens
        
        self.logger.info(f"[TOKENS] Input: {input_tokens:,} | Output: {output_tokens:,} | Total: {input_tokens + output_tokens:,}")
    
    def stage_elimination_complete(self, stats: Dict[str, Any]):
        """Log elimination stage completion."""
        self.logger.info("")
        self.logger.info("[STATS] ELIMINATION STATISTICS:")
        self.logger.info(f"   Files ignored: {stats.get('ignored_count', 0)}")
        self.logger.info(f"   Files pending: {stats.get('pending_count', 0)}")
        
        if 'ignored_patterns' in stats:
            self.logger.info(f"   Patterns applied: {len(stats['ignored_patterns'])}")
        
        self.logger.info("")
        self.logger.info("[DONE] ELIMINATION COMPLETE")
        self.logger.info(self._separator("-"))
    
    # =========================================================================
    # STAGE 2: INVESTIGATION
    # =========================================================================
    
    def stage_investigation_start(self, pending_files: int):
        """Log investigation stage start."""
        self.logger.info("")
        self.logger.info(self._separator("="))
        self.logger.info("[STAGE 2] INVESTIGATION")
        self.logger.info(self._separator("="))
        self.logger.info(f"Files to investigate: {pending_files}")
    
    def stage_investigation_download(self, downloaded: int, failed: int):
        """Log file download progress."""
        self.logger.info(f"[DOWNLOAD] Downloaded: {downloaded} files | Failed: {failed} files")
    
    def stage_investigation_upload(self, uploaded_count: int):
        """Log file upload to Google."""
        self.logger.info(f"[UPLOAD] Uploaded to Google: {uploaded_count} files")
    
    def stage_investigation_llm_call(self, file_list: List[str]):
        """Log the LLM call for investigation."""
        self.logger.debug("")
        self.logger.debug("[LLM-IN] INVESTIGATION LLM INPUT:")
        self.logger.debug(self._separator("-", 40))
        self.logger.debug(f"Files: {', '.join(file_list[:20])}")
        if len(file_list) > 20:
            self.logger.debug(f"... and {len(file_list) - 20} more files")
        self.logger.debug(self._separator("-", 40))
    
    def stage_investigation_llm_response(self, response_text: str, token_info: Dict[str, int]):
        """Log the LLM response for investigation."""
        self.logger.debug("")
        self.logger.debug("[LLM-OUT] INVESTIGATION LLM OUTPUT:")
        self.logger.debug(self._separator("-", 40))
        # Truncate if too long
        if len(response_text) > 10000:
            self.logger.debug(response_text[:10000] + "\n... [TRUNCATED]")
        else:
            self.logger.debug(response_text)
        self.logger.debug(self._separator("-", 40))
        
        # Log token usage
        input_tokens = token_info.get('input_tokens', 0)
        output_tokens = token_info.get('output_tokens', 0)
        
        self.total_tokens['investigation']['input'] += input_tokens
        self.total_tokens['investigation']['output'] += output_tokens
        
        self.logger.info(f"[TOKENS] Input: {input_tokens:,} | Output: {output_tokens:,} | Total: {input_tokens + output_tokens:,}")
    
    def stage_investigation_complete(self, report: List[Dict], summary: Dict[str, int]):
        """Log investigation stage completion."""
        self.logger.info("")
        self.logger.info("[STATS] INVESTIGATION STATISTICS:")
        self.logger.info(f"   [IGNORE]  {summary.get('ignore', 0)} files")
        self.logger.info(f"   [SUSPECT] {summary.get('suspect', 0)} files")
        self.logger.info(f"   [ERROR]   {summary.get('error', 0)} files")
        
        # Log individual file categorizations
        self.logger.debug("")
        self.logger.debug("FILE CATEGORIZATIONS:")
        for item in report:
            category = item.get('category', 'unknown')
            self.logger.debug(f"   [{category.upper()}] {item.get('path', 'unknown')}")
            if item.get('category') != 'ignore' and item.get('reason'):
                self.logger.debug(f"      -> {item.get('reason', '')[:100]}...")
        
        self.logger.info("")
        self.logger.info("[DONE] INVESTIGATION COMPLETE")
        self.logger.info(self._separator("-"))
    
    # =========================================================================
    # STAGE 3: IDENTIFICATION
    # =========================================================================
    
    def stage_identification_start(self, high_risk_files: int, file_list: List[str] = None):
        """Log identification stage start."""
        self.logger.info("")
        self.logger.info(self._separator("="))
        self.logger.info("[STAGE 3] IDENTIFICATION")
        self.logger.info(self._separator("="))
        self.logger.info(f"High-risk files to analyze: {high_risk_files}")
        if file_list:
            for f in file_list:
                self.logger.debug(f"   - {f}")
    
    def stage_identification_file_start(self, file_path: str, index: int, total: int):
        """Log start of individual file analysis."""
        self.logger.info(f"[ANALYZE] [{index}/{total}] Analyzing: {file_path}")
    
    def stage_identification_llm_response(self, file_path: str, input_tokens: int, output_tokens: int, raw_response: str):
        """Log the LLM response for a single file identification."""
        self.logger.debug("")
        self.logger.debug(f"[LLM-OUT] IDENTIFICATION OUTPUT for {file_path}:")
        self.logger.debug(self._separator("-", 40))
        self.logger.debug(raw_response)
        self.logger.debug(self._separator("-", 40))
        
        # Track token usage
        self.total_tokens['identification']['input'] += input_tokens
        self.total_tokens['identification']['output'] += output_tokens
        
        self.logger.debug(f"   [TOKENS] Input: {input_tokens:,} | Output: {output_tokens:,}")
    
    def stage_identification_file_findings(self, file_path: str, findings: List[Dict]):
        """Log findings for a single file."""
        if not findings:
            self.logger.info(f"   [OK] No issues found")
            return
        
        self.logger.info(f"   Found {len(findings)} issues:")
        for finding in findings:
            severity = finding.get('severity', 'Unknown')
            self.logger.info(f"      [{severity}] {finding.get('type', 'Unknown')} @ lines {finding.get('line_range', '?')}")
            self.logger.debug(f"         Description: {finding.get('description', '')[:100]}...")
            self.logger.debug(f"         Fix: {finding.get('fix', '')[:100]}...")
    
    def stage_identification_complete(self, files_analyzed: int, total_findings: int, token_info: Dict[str, int]):
        """Log identification stage completion."""
        self.logger.info("")
        self.logger.info("[STATS] IDENTIFICATION STATISTICS:")
        self.logger.info(f"   Files analyzed: {files_analyzed}")
        self.logger.info(f"   Total issues found: {total_findings}")
        
        self.logger.info("")
        self.logger.info(f"[TOKENS] Stage Tokens - Input: {token_info.get('input_tokens', 0):,} | Output: {token_info.get('output_tokens', 0):,}")
        
        self.logger.info("")
        self.logger.info("[DONE] IDENTIFICATION COMPLETE")
        self.logger.info(self._separator("-"))
    
    def stage_identification_skipped(self):
        """Log when identification is skipped (no high-risk files)."""
        self.logger.info("")
        self.logger.info(self._separator("="))
        self.logger.info("[STAGE 3] IDENTIFICATION")
        self.logger.info(self._separator("="))
        self.logger.info("[SKIP] SKIPPED - No suspect or error files to analyze")
        self.logger.info(self._separator("-"))
    
    # =========================================================================
    # CLEANUP
    # =========================================================================
    
    def log_cleanup(self, google_files_deleted: int, target_folder_cleared: bool):
        """Log cleanup operations."""
        self.logger.info("")
        self.logger.info("[CLEANUP]:")
        self.logger.info(f"   Google files deleted: {google_files_deleted}")
        self.logger.info(f"   Target folder cleared: {target_folder_cleared}")


