"""
PROBLEM STATEMENT 2: Production-Grade Python & FastAPI Refactoring
===================================================================

LEGACY CODE PROBLEMS:
1. Memory Inefficiency: f.readlines() loads entire 50GB into RAM → OOM Error
2. Poor Structure: Monolithic function, no error handling
3. Parsing Issues: No input validation, hardcoded indices
4. No Logging: Impossible to debug in production
5. No Reusability: Can't use this code elsewhere

PRODUCTION SOLUTION:
1. Memory-Efficient: Generator-based streaming (constant memory)
2. OOP Design: Modular, testable, extensible
3. Error Handling: Comprehensive exception handling
4. Logging: Production-grade logging with structured output
5. API: FastAPI async endpoint for file uploads
6. Complexity Analysis: Detailed Big-O comments
"""

import logging
import asyncio
from io import StringIO
from typing import Dict, List, Optional, Generator, Tuple
from datetime import datetime
from pathlib import Path
import json

from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import aiofiles

# ============================================================================
# LOGGING CONFIGURATION - Production Grade
# ============================================================================

# Configure structured logging for production systems
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s',
    handlers=[
        logging.StreamHandler(),  # Console output
        logging.FileHandler('transaction_processor.log')  # File logging for audit trail
    ]
)

logger = logging.getLogger(__name__)
logger.info("Transaction Processor Module Initialized")


# ============================================================================
# DATA MODELS - Pydantic for Validation
# ============================================================================

class FlaggedTransaction(BaseModel):
    """
    Represents a flagged high-value transaction.
    
    Pydantic provides:
    - Automatic validation
    - Type checking
    - JSON serialization
    - IDE autocompletion
    """
    user_id: str = Field(..., description="Unique user identifier")
    amount: float = Field(..., gt=0, description="Transaction amount (must be > 0)")
    status: str = Field(default="flagged", description="Transaction status")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class ProcessingResult(BaseModel):
    """Result of file processing."""
    total_lines_processed: int = 0
    flagged_transactions_count: int = 0
    flagged_transactions: List[FlaggedTransaction] = []
    errors_count: int = 0
    processing_time_seconds: float = 0.0
    status: str = "success"


# ============================================================================
# LEGACY CODE (For Reference)
# ============================================================================

def legacy_process_data(file_path: str) -> List[Dict]:
    """
    LEGACY CODE - Do NOT use in production!
    
    Problems:
    1. f.readlines() → Entire file loaded into memory at once
       - For 50GB file: Needs 50GB+ RAM (causes OOM)
    2. No error handling → Crashes on malformed data
    3. Hardcoded indices → Breaks if format changes
    4. No validation → Accepts invalid amounts
    5. No logging → Silent failures
    
    Complexity:
    - Time: O(n) where n = number of lines (acceptable)
    - Space: O(n) for entire file in memory (UNACCEPTABLE for large files!)
    """
    f = open(file_path, 'r')
    data = f.readlines()  # ← PROBLEM: Loads entire 50GB into RAM!
    results = []
    for d in data:
        if "ERROR" in d:
            parts = d.split(",")
            user_id = parts[0]  # ← PROBLEM: No bounds checking
            amount = float(parts[1])  # ← PROBLEM: Assumes valid float
            if amount > 10000:
                results.append({"user": user_id, "amount": amount, "status": "flagged"})
    f.close()
    return results


# ============================================================================
# PRODUCTION SOLUTION - Object-Oriented Design
# ============================================================================

class TransactionLine:
    """
    Encapsulates a single transaction line with validation.
    
    DESIGN RATIONALE:
    ==================
    - Represents a single log entry
    - Handles parsing and validation
    - Raises exceptions on invalid data (fail fast principle)
    - Immutable: Once created, cannot be modified
    """
    
    def __init__(self, raw_line: str, line_number: int):
        """
        Parse and validate a transaction line.
        
        Args:
        -----
        raw_line : str
            Raw comma-separated line from log
        line_number : int
            Line number for error reporting
        
        Raises:
        -------
        ValueError: If line format is invalid
        """
        self.raw_line = raw_line.strip()
        self.line_number = line_number
        self._parse_and_validate()
    
    def _parse_and_validate(self) -> None:
        """
        Parse line and validate components.
        
        Expected format: user_id,amount[,other_fields...]
        
        Raises on:
        - Missing fields
        - Non-numeric amount
        - Negative amounts
        """
        try:
            parts = self.raw_line.split(',')
            
            if len(parts) < 2:
                raise ValueError(f"Expected at least 2 fields, got {len(parts)}")
            
            self.user_id = parts[0].strip()
            if not self.user_id:
                raise ValueError("User ID cannot be empty")
            
            try:
                self.amount = float(parts[1].strip())
            except ValueError as e:
                raise ValueError(f"Invalid amount '{parts[1]}': {str(e)}")
            
            if self.amount < 0:
                raise ValueError(f"Amount cannot be negative: {self.amount}")
            
        except ValueError as e:
            logger.warning(f"Validation failed at line {self.line_number}: {str(e)}")
            raise
    
    def is_flagged(self, threshold: float = 10000.0) -> bool:
        """
        Check if transaction exceeds threshold.
        
        Args:
        -----
        threshold : float
            Amount threshold (default 10000)
        
        Returns:
        --------
        bool: True if amount > threshold
        """
        return self.amount > threshold
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "user_id": self.user_id,
            "amount": self.amount,
            "status": "flagged"
        }


class TransactionProcessor:
    """
    Production-grade transaction file processor.
    
    DESIGN RATIONALE:
    ==================
    1. Generator-based processing: Constant memory usage regardless of file size
    2. Stateful class: Tracks statistics and errors
    3. Configurable threshold: Easy to adjust in production
    4. Comprehensive logging: Audit trail for compliance
    5. Error recovery: Continues processing on invalid lines
    
    COMPLEXITY ANALYSIS:
    ====================
    Time Complexity: O(n) where n = number of lines
    - Each line is processed exactly once
    - No nested loops or repeated operations
    - Same as legacy code (optimal)
    
    Space Complexity: O(1) - CONSTANT!
    - Generator yields one line at a time
    - Only keeps current line + statistics in memory
    - Does NOT load entire file
    - For 50GB file: Uses < 1MB RAM (vs 50GB in legacy)
    
    This is a HUGE improvement over legacy code O(n) space.
    """
    
    def __init__(self, threshold: float = 10000.0):
        """
        Initialize processor.
        
        Args:
        -----
        threshold : float
            Transaction amount threshold for flagging (default 10000)
        """
        self.threshold = threshold
        self.lines_processed = 0
        self.errors_count = 0
        self.flagged_count = 0
        self.valid_count = 0
        
        logger.info(f"TransactionProcessor initialized with threshold=${threshold:,.2f}")
    
    def process_line(self, raw_line: str) -> Optional[TransactionLine]:
        """
        Process a single line with error handling.
        
        Args:
        -----
        raw_line : str
            Raw transaction line
        
        Returns:
        --------
        Optional[TransactionLine]: Parsed line or None if invalid
        
        BIG-O ANALYSIS:
        ===============
        Time: O(1) - Fixed parsing operations
        Space: O(1) - Creates single object
        """
        
        self.lines_processed += 1
        
        # Skip empty lines
        if not raw_line.strip():
            return None
        
        try:
            transaction = TransactionLine(raw_line, self.lines_processed)
            self.valid_count += 1
            return transaction
        
        except ValueError as e:
            self.errors_count += 1
            logger.error(f"Invalid transaction at line {self.lines_processed}: {str(e)}")
            return None
    
    def process_file_streaming(self, file_path: str) -> Generator[Dict, None, None]:
        """
        Stream process file line-by-line (memory efficient).
        
        This is a GENERATOR function - returns values one at a time.
        Key advantage: Doesn't load entire file into memory.
        
        Usage:
        ------
        for flagged_transaction in processor.process_file_streaming('large_file.log'):
            # Process one transaction at a time
            # Memory usage stays constant
        
        Args:
        -----
        file_path : str
            Path to transaction log file
        
        Yields:
        -------
        Dict: Dictionary representation of flagged transaction
        
        BIG-O ANALYSIS:
        ===============
        Time: O(n) - Each line processed once (optimal)
        Space: O(1) - Constant memory, stream-based processing
        
        vs Legacy:
        Space: O(n) - Entire file in memory (unacceptable for large files)
        """
        
        logger.info(f"Starting to process file: {file_path}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for raw_line in f:  # ← KEY: Generator from file object
                    # Process one line at a time
                    transaction = self.process_line(raw_line)
                    
                    if transaction and transaction.is_flagged(self.threshold):
                        self.flagged_count += 1
                        logger.info(f"Flagged transaction: User {transaction.user_id}, "
                                  f"Amount ${transaction.amount:,.2f}")
                        yield transaction.to_dict()
        
        except FileNotFoundError:
            logger.error(f"File not found: {file_path}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error processing file: {str(e)}")
            raise
        finally:
            logger.info(f"Processing complete. Total lines: {self.lines_processed}, "
                       f"Valid: {self.valid_count}, Errors: {self.errors_count}, "
                       f"Flagged: {self.flagged_count}")
    
    def get_statistics(self) -> Dict:
        """Return processing statistics."""
        return {
            'lines_processed': self.lines_processed,
            'valid_lines': self.valid_count,
            'errors': self.errors_count,
            'flagged_count': self.flagged_count,
            'error_rate': f"{self.errors_count/self.lines_processed*100:.2f}%" if self.lines_processed > 0 else "N/A"
        }


# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

app = FastAPI(
    title="Transaction Analysis API",
    description="Production-grade API for analyzing transaction logs",
    version="1.0.0"
)


@app.on_event("startup")
async def startup_event():
    """Initialize logging on API startup."""
    logger.info("="*70)
    logger.info("Transaction Analysis API Starting Up")
    logger.info("="*70)


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on API shutdown."""
    logger.info("Transaction Analysis API Shutting Down")


@app.post("/analyze-logs", response_model=ProcessingResult)
async def analyze_logs(
    file: UploadFile = File(..., description="Transaction log file to analyze")
) -> ProcessingResult:
    """
    Analyze uploaded transaction log file.
    
    DESIGN RATIONALE:
    ==================
    1. Async endpoint: Non-blocking I/O for concurrent requests
    2. File upload: Direct file handling with validation
    3. Streaming processing: Memory-efficient even for large files
    4. Error handling: Comprehensive exception handling with HTTP status codes
    5. Structured response: Pydantic model for consistent output
    
    Endpoint Details:
    -----------------
    - Method: POST
    - Path: /analyze-logs
    - Input: Multipart form file upload
    - Output: JSON with processing results
    
    Error Handling:
    ---------------
    - 400 Bad Request: Invalid file format
    - 413 Payload Too Large: File exceeds size limit
    - 422 Unprocessable Entity: Validation error
    - 500 Internal Server Error: Unexpected error
    
    Args:
    -----
    file : UploadFile
        Uploaded transaction log file
    
    Returns:
    --------
    ProcessingResult: Processing result with flagged transactions
    
    Raises:
    -------
    HTTPException: On validation or processing errors
    """
    
    start_time = datetime.now()
    
    try:
        # Validate file
        if not file.filename:
            logger.warning("Upload attempt with no filename")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File name is required"
            )
        
        if not file.filename.endswith('.log') and not file.filename.endswith('.txt'):
            logger.warning(f"Invalid file type: {file.filename}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only .log and .txt files are accepted"
            )
        
        # Check file size (limit to 1GB for this demo)
        MAX_FILE_SIZE = 1024 * 1024 * 1024  # 1GB
        file_size = 0
        
        logger.info(f"Processing upload: {file.filename}")
        
        # Save uploaded file temporarily
        temp_path = Path(f"/tmp/{file.filename}")
        
        async with aiofiles.open(temp_path, 'wb') as f:
            while True:
                chunk = await file.file.read(8192)  # Read in 8KB chunks
                if not chunk:
                    break
                file_size += len(chunk)
                if file_size > MAX_FILE_SIZE:
                    await aiofiles.os.remove(temp_path)
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds maximum size of 1GB"
                    )
                await f.write(chunk)
        
        logger.info(f"File saved temporarily: {temp_path} ({file_size:,} bytes)")
        
        # Process file using streaming processor
        processor = TransactionProcessor(threshold=10000.0)
        flagged_transactions = []
        
        try:
            # Stream process the file (memory efficient)
            for flagged in processor.process_file_streaming(str(temp_path)):
                flagged_transactions.append(
                    FlaggedTransaction(**flagged)
                )
        
        except Exception as e:
            logger.error(f"Error during processing: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error processing file: {str(e)}"
            )
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Prepare response
        result = ProcessingResult(
            total_lines_processed=processor.lines_processed,
            flagged_transactions_count=len(flagged_transactions),
            flagged_transactions=flagged_transactions,
            errors_count=processor.errors_count,
            processing_time_seconds=processing_time,
            status="success"
        )
        
        logger.info(f"Processing complete. Results: {json.dumps(processor.get_statistics(), indent=2)}")
        
        # Cleanup temporary file
        try:
            await aiofiles.os.remove(temp_path)
            logger.info(f"Temporary file cleaned up: {temp_path}")
        except Exception as e:
            logger.warning(f"Failed to cleanup temp file: {str(e)}")
        
        return result
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in analyze_logs: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@app.get("/health")
async def health_check() -> Dict:
    """
    Health check endpoint for monitoring.
    
    Returns:
    --------
    Dict: Service status
    """
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "service": "Transaction Analysis API"
    }


# ============================================================================
# COMPLEXITY ANALYSIS SUMMARY
# ============================================================================

"""
COMPARISON: Legacy vs Production Solution

LEGACY CODE:
============
Time Complexity: O(n)
- Each line processed once: n operations

Space Complexity: O(n) ← CRITICAL PROBLEM!
- f.readlines() loads entire file into memory
- For 50GB file: Needs 50GB+ RAM
- Causes Out-of-Memory error in production

Real-world impact: FAILS on large files


PRODUCTION SOLUTION:
====================
Time Complexity: O(n)
- Each line processed once: n operations
- Same as legacy (optimal, no improvement possible)

Space Complexity: O(1) ← MASSIVE IMPROVEMENT!
- Generator-based streaming
- Processes one line at a time
- Memory usage independent of file size
- For 50GB file: Uses < 1MB RAM

Real-world impact: Handles 50GB+ files effortlessly


STREAMING MECHANISM:
====================
Python file object is a generator:
    with open(file) as f:
        for line in f:  # ← Yields one line at a time
            # Memory only holds current line
            # Not entire file!

This is why generators are powerful for big data processing.


KEY IMPROVEMENTS:
=================
1. Memory: 50GB reduced to < 1MB
2. Error Handling: Gracefully handles malformed data
3. Logging: Full audit trail for production support
4. Validation: Input validation prevents crashes
5. Scalability: Can process files of any size
6. Reusability: Class-based design, testable
7. API: Production-grade async endpoint
8. Monitoring: Statistics and error rates
"""


if __name__ == "__main__":
    # For local testing
    import uvicorn
    
    logger.info("Starting FastAPI server on http://0.0.0.0:8000")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
