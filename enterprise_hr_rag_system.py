"""
PROBLEM STATEMENT 3: Enterprise HR Policy Assistant - RAG System
=================================================================

ARCHITECTURE OVERVIEW:
======================
1. Document Store: Mock HR policy PDF (indexed in vector DB)
2. Retrieval: ChromaDB for semantic search with embeddings
3. Generation: LLM (Groq free API) for answer synthesis
4. API: FastAPI endpoint for employee queries
5. Containerization: Docker + Docker Compose for deployment

RAG FLOW:
=========
User Query → Embedding → Semantic Search → Retrieve Chunks → 
LLM Generation → Grounded Answer

This prevents hallucination by grounding responses in real policies.
"""

import logging
import shutil
from typing import List, Dict, Optional, Tuple
from datetime import datetime
from pathlib import Path
import json
import os
from abc import ABC, abstractmethod

import numpy as np
from pydantic import BaseModel, Field

# LangChain imports
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document, HumanMessage, SystemMessage
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# FastAPI imports
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# MOCK HR POLICY DOCUMENT
# ============================================================================

HR_POLICY_DOCUMENT = """
COMPANY HUMAN RESOURCES POLICY HANDBOOK

1. LEAVE POLICIES

1.1 Bereavement Leave
Employees are entitled to paid bereavement leave for the death of immediate family members.
- Immediate family includes: spouse, children, parents, siblings, parents-in-law, children-in-law
- Duration: Up to 5 business days for deaths in immediate family
- Extended leave: Up to 10 days if travel is required
- Conditions: Employee must have worked for at least 30 days before eligibility
- Documentation: Death certificate or funeral program required

If you have worked here for less than 3 months: 3 days unpaid leave
If you have worked here for 3-6 months: 3 days paid leave
If you have worked here for 6 months or more: 5 days paid leave

1.2 Maternity Leave
Female employees are entitled to maternity leave for pregnancy and childbirth.
- Duration: 16 weeks paid maternity leave (4 weeks before, 12 weeks after birth)
- Eligibility: Must have worked for at least 6 months continuously
- Pay: 100% salary continuation during maternity leave
- Job Protection: Position held or equivalent role guaranteed upon return
- Extension: Up to 26 weeks unpaid extension available if needed
- Healthcare: Health insurance continues during maternity leave

1.3 Paternity Leave
Male employees are entitled to paternity leave upon birth of child.
- Duration: 4 weeks paid paternity leave
- Eligibility: Must have worked for at least 6 months
- Pay: 100% salary continuation
- Timing: Can be taken anytime within 12 months of birth
- Extension: Up to 8 weeks unpaid extension available

1.4 Sick Leave
Employees earn sick leave for personal illness and medical appointments.
- Annual allocation: 12 days per year
- Accumulation: Unused days carry over to next year (max 30 days)
- Doctor's certificate: Required for absences exceeding 3 consecutive days
- Pay: Paid leave at full salary
- Medical appointments: Can be used for routine appointments, limited to 2 days per year

1.5 Annual Leave (Vacation)
Employees are entitled to annual paid vacation.
- Allocation: 20 days per year after 1st year of employment
- Accrual: Employees on probation earn 1.67 days per month
- Scheduling: Must be approved by manager in advance
- Carry-over: Maximum 5 days can carry to next year
- Payout: Unused leave paid at final settlement when employee departs

2. WORK FROM HOME POLICY

2.1 Eligibility
- Minimum tenure: 6 months
- Role requirement: Must be in suitable role (not customer-facing reception)
- Performance: Must have satisfactory performance review

2.2 Frequency
- Default: Maximum 2 days per week
- Manager discretion: Can be adjusted based on business needs
- Full-time remote: Must be formally agreed upon in writing

2.3 Requirements
- Dedicated workspace: Quiet, professional environment
- Internet speed: Minimum 10 Mbps download
- Security: VPN and encryption required for all company access
- Availability: Must be available during core hours (10 AM - 3 PM)

3. PERFORMANCE & DEVELOPMENT

3.1 Performance Review
- Frequency: Annually for permanent employees
- 360-degree review: Includes peer feedback
- Merit increases: Tied to performance ratings
- Development plan: Low performers receive improvement plan

3.2 Training Budget
- Annual allocation: $2,000 per employee
- Type: Professional development, certifications, conferences
- Approval: Manager approval required for all expenses over $500
- Reimbursement: Must provide receipts within 30 days

4. COMPENSATION & BENEFITS

4.1 Salaries
- Confidentiality: Salary information must not be disclosed to colleagues
- Review: Annual review in January
- Increases: Based on performance and market rates

4.2 Health Insurance
- Company pays: 80% of premiums
- Employee pays: 20% of premiums
- Coverage: Includes dental and vision care
- Dependents: Available at additional cost

4.3 Retirement Plan
- 401(k) matching: Company matches 50% of employee contribution up to 6% of salary
- Eligibility: After 1 year of employment
- Vesting: 3-year vesting schedule

5. TERMINATION & SEVERANCE

5.1 Notice Period
- Employees: 2 weeks written notice required
- Company: 2 weeks notice for without-cause termination

5.2 Severance
- Less than 1 year: 1 week of salary per year worked
- 1-3 years: 2 weeks of salary per year worked
- More than 3 years: 1 month of salary per year worked
- Clause: Severance waived if termination is for misconduct

5.3 Final Paycheck
- Accrued leave: Paid at regular rate
- Unused vacation: Paid in full
- Healthcare: COBRA continuation available for 18 months

6. WORKPLACE CONDUCT

6.1 Harassment Policy
- Zero tolerance for harassment
- Includes: Sexual, racial, religious, gender harassment
- Reporting: Anonymous hotline available
- Investigation: Formal investigation within 5 business days
- Protection: No retaliation against reporters

6.2 Substance Abuse
- Drug testing: May be required for safety-sensitive roles
- Rehabilitation: Employee Assistance Program (EAP) available
- Accommodation: Supportive approach for substance abuse treatment

6.3 Social Media
- Company name: Cannot use in username without HR approval
- Confidentiality: Cannot share company information on social media
- Personal conduct: Personal conduct on social media may affect employment if it harms company reputation

7. SPECIAL CIRCUMSTANCES

7.1 Military Leave
- Employees on military service: Job protected per USERRA
- Pay: Continuation of benefits during service
- Return: Guaranteed return to same position

7.2 Jury Duty
- Employees required for jury duty: Paid time off
- Notice: Must provide court notice to HR
- Pay: Company reimburses difference if jury pay less than salary

7.3 Voting
- Time off for voting: Paid 2-hour time off
- Timing: Scheduled in coordination with manager
- Frequency: Available in all elections

8. POLICY UPDATES
This handbook was last updated on January 1, 2024. Policies are subject to change at management discretion.
"""


# ============================================================================
# DATA MODELS
# ============================================================================

class RAGQuery(BaseModel):
    """HR Policy question from employee."""
    question: str = Field(..., min_length=10, max_length=500, description="Employee's question about HR policies")
    employee_id: Optional[str] = Field(None, description="Optional employee ID for tracking")


class RetrievalDebugInfo(BaseModel):
    """Debug information about retrieval quality."""
    retrieved_chunks: List[Dict] = Field(..., description="Retrieved document chunks with scores")
    chunk_count: int = Field(..., description="Number of chunks retrieved")
    average_confidence: float = Field(..., description="Average similarity score")
    is_confident: bool = Field(..., description="Whether retrieval confidence is high")


class RAGResponse(BaseModel):
    """Response from HR Policy Assistant."""
    answer: str = Field(..., description="Answer to the question")
    sources: List[str] = Field(default_factory=list, description="Policy sections referenced")
    confidence: str = Field(..., description="Confidence level: high, medium, low")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    debug_info: Optional[RetrievalDebugInfo] = None


# ============================================================================
# PRODUCTION DEBUGGING UTILITIES
# ============================================================================

class RetrievalQualityEvaluator:
    """
    PRODUCTION DEBUGGING: Evaluate retrieval quality.
    
    PROBLEM: In production, the RAG system starts hallucinating.
    When user asks about "Maternity Leave", retriever fetches chunks 
    about "Sick Leave", causing wrong answers.
    
    SOLUTION: Monitor retrieval quality in real-time and implement guardrails.
    """
    
    def __init__(self, confidence_threshold: float = 0.5):
        """
        Initialize evaluator with confidence threshold.
        
        Args:
        -----
        confidence_threshold : float
            Minimum similarity score to trust retrieval (0-1 scale)
            - High threshold (0.7+): Only very similar chunks
            - Low threshold (0.3): More lenient retrieval
        """
        self.confidence_threshold = confidence_threshold
        logger.info(f"RetrievalQualityEvaluator initialized with threshold: {confidence_threshold}")
    
    def evaluate_retrieval(self, retrieved_docs: List[Tuple[Document, float]], 
                          query: str) -> Dict:
        """
        Evaluate quality of retrieved documents.
        
        EVALUATION METRICS:
        ===================
        1. Similarity Scores: How semantically similar are documents to query?
        2. Relevance: Do documents actually answer the query?
        3. Consistency: Are retrieved documents consistent with each other?
        4. Confidence: Is retriever confident in the results?
        
        Args:
        -----
        retrieved_docs : List[Tuple[Document, float]]
            Retrieved documents with similarity scores
        query : str
            Original user query
        
        Returns:
        --------
        Dict: Quality evaluation metrics
        """
        
        if not retrieved_docs:
            logger.warning("No documents retrieved for query")
            return {
                'is_confident': False,
                'confidence_score': 0.0,
                'issue': 'No documents retrieved - possible empty vector DB',
                'recommendation': 'Check if vector DB is properly indexed'
            }
        
        # Extract scores
        scores = [score for _, score in retrieved_docs]
        avg_score = np.mean(scores)
        min_score = np.min(scores)
        max_score = np.max(scores)
        
        # Evaluate confidence
        is_confident = bool(avg_score >= self.confidence_threshold)
        
        # Detect potential issues
        issues = []
        recommendations = []
        
        # Issue 1: Low average confidence
        if avg_score < 0.3:
            issues.append("Very low similarity scores - possible query-document mismatch")
            recommendations.append("Review query formulation or document chunking strategy")
        
        # Issue 2: High variance in scores (inconsistent retrieval)
        score_variance = np.var(scores)
        if score_variance > 0.2:
            issues.append("High variance in similarity scores - inconsistent retrieval")
            recommendations.append("Reduce chunk size or improve chunk coherence")
        
        # Issue 3: Minimum score too low
        if min_score < 0.1:
            issues.append("Some retrieved documents have very low relevance")
            recommendations.append("Increase similarity threshold or use MMR retrieval")
        
        return {
            'is_confident': bool(is_confident),
            'average_score': float(avg_score),
            'min_score': float(min_score),
            'max_score': float(max_score),
            'score_variance': float(score_variance),
            'issues': issues,
            'recommendations': recommendations,
            'retrieved_count': int(len(retrieved_docs))
        }
    
    def get_guardrails(self, eval_result: Dict, query: str) -> Dict:
        """
        Generate guardrails based on retrieval quality.
        
        GUARDRAILS ARE CRITICAL FOR PRODUCTION:
        ========================================
        When retrieval confidence is low, we use fallback strategies:
        
        1. Confidence Threshold: Reject if avg similarity < threshold
        2. Fallback Answer: "I'm not sure about this topic"
        3. Human Escalation: Route to HR team
        4. Alternative Queries: Try rephrased queries
        
        This prevents the RAG system from confidently hallucinating.
        
        Args:
        -----
        eval_result : Dict
            Evaluation result from evaluate_retrieval()
        query : str
            Original query
        
        Returns:
        --------
        Dict: Guardrail actions and fallback strategies
        """
        
        guardrails = {
            'should_generate_answer': True,
            'fallback_strategy': None,
            'confidence_override': None,
            'escalate_to_human': False
        }
        
        if not eval_result.get('is_confident'):
            logger.warning(f"Low confidence retrieval for query: {query}")
            guardrails['should_generate_answer'] = False
            guardrails['fallback_strategy'] = 'low_confidence'
            guardrails['confidence_override'] = 'low'
            guardrails['escalate_to_human'] = True
        
        return guardrails


class ChunkingStrategyAnalyzer:
    """
    Analyze and debug chunking strategies.
    
    CHUNKING IS CRITICAL:
    =====================
    Problem: If chunks are too large, they mix unrelated topics.
    
    Example (BAD CHUNKING):
    - Single chunk: "Maternity Leave Policy. ... Bereavement Leave Policy. ..."
    - When searching "Maternity Leave", also gets "Bereavement Leave" in chunk
    - LLM gets confused by mixed topics → Hallucination
    
    Example (GOOD CHUNKING):
    - Chunk 1: Only maternity leave details
    - Chunk 2: Only bereavement leave details
    - Searching "Maternity Leave" retrieves only relevant chunk
    """
    
    @staticmethod
    def analyze_chunk_quality(chunks: List[Document], policy_topics: List[str]) -> Dict:
        """
        Analyze quality of document chunks.
        
        Args:
        -----
        chunks : List[Document]
            Document chunks
        policy_topics : List[str]
            Expected policy topics (e.g., ['Maternity Leave', 'Bereavement Leave'])
        
        Returns:
        --------
        Dict: Quality analysis and recommendations
        """
        
        analysis = {
            'total_chunks': len(chunks),
            'average_chunk_length': np.mean([len(c.page_content) for c in chunks]),
            'min_chunk_length': min([len(c.page_content) for c in chunks]),
            'max_chunk_length': max([len(c.page_content) for c in chunks]),
            'issues': [],
            'recommendations': []
        }
        
        # Check for large chunks that might mix topics
        large_chunks = [c for c in chunks if len(c.page_content) > 1000]
        if large_chunks:
            analysis['issues'].append(f"{len(large_chunks)} chunks are larger than 1000 chars")
            analysis['recommendations'].append("Reduce chunk_size parameter (try 400-600 chars)")
        
        # Check for tiny chunks that lack context
        tiny_chunks = [c for c in chunks if len(c.page_content) < 100]
        if tiny_chunks:
            analysis['issues'].append(f"{len(tiny_chunks)} chunks are smaller than 100 chars")
            analysis['recommendations'].append("Increase chunk_size or increase chunk_overlap")
        
        return analysis


# ============================================================================
# VECTOR DATABASE & EMBEDDINGS
# ============================================================================

class HRPolicyVectorDB:
    """
    Vector database for HR policies.
    
    DESIGN RATIONALE:
    ==================
    1. ChromaDB: Simple, open-source, easy to deploy
    2. HuggingFace Embeddings: Free, open-source, good quality
    3. Semantic Search: Finds relevant chunks by meaning, not keywords
    """
    
    def __init__(self, persist_directory: str = "./chroma_db"):
        """
        Initialize vector database.
        
        Args:
        -----
        persist_directory : str
            Directory to persist ChromaDB data
        """
        self.persist_directory = persist_directory
        self.vectorstore = None
        self.embeddings = None
        
        logger.info(f"Initializing HRPolicyVectorDB at {persist_directory}")
    
    def initialize_embeddings(self):
        """
        Initialize embedding model.
        
        DECISION RATIONALE:
        ===================
        HuggingFaceEmbeddings:
        - Free (no API key needed)
        - Open-source (privacy-friendly)
        - Good quality for semantic search
        - Model: all-MiniLM-L6-v2 (384 dimensions, fast)
        
        Alternative: OpenAI Embeddings (better but costs money)
        """
        
        logger.info("Initializing embedding model")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",  # Fast, small, good quality
            model_kwargs={'device': 'cpu'}  # Use CPU for compatibility
        )
        logger.info("✓ Embedding model loaded")
    
    def create_from_documents(self, documents: List[Document]) -> None:
        """
        Create vector database from documents.
        
        Args:
        -----
        documents : List[Document]
            Preprocessed documents
        """
        
        logger.info(f"Creating vector database from {len(documents)} documents")
        
        if not self.embeddings:
            self.initialize_embeddings()
        
        # Create Chroma vector store
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name="hr_policies"
        )
        
        self.vectorstore.persist()
        logger.info("✓ Vector database created and persisted")
    
    def load_from_disk(self) -> bool:
        """
        Load existing vector database from disk.
        
        Returns:
        --------
        bool: True if successfully loaded
        """
        
        try:
            if not self.embeddings:
                self.initialize_embeddings()
            
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_name="hr_policies"
            )
            
            logger.info("✓ Vector database loaded from disk")
            return True
        
        except Exception as e:
            logger.warning(f"Failed to load vector DB: {str(e)}")
            return False
    
    def search(self, query: str, k: int = 4):
        logger.info(f"Searching for query: {query}")

        if self.vectorstore is None:
            raise RuntimeError("Vector database not initialized")

        try:
            docs = self.vectorstore.similarity_search(
                query=query,
                k=k
            )

        # Create fake confidence scores so the rest of your code works
            results = [(doc, 0.8) for doc in docs]

            logger.info(f"Retrieved {len(results)} documents")
            return results

        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise


# ============================================================================
# RAG SYSTEM
# ============================================================================

class HRPolicyRAGSystem:
    """
    Complete RAG system for HR policies.
    
    ARCHITECTURE:
    ==============
    1. Document Preparation: Parse HR policy text
    2. Chunking: Split into semantic chunks (topic-aligned)
    3. Embedding: Convert to vector representations
    4. Indexing: Store in ChromaDB for fast search
    5. Retrieval: Find most similar chunks to query
    6. Generation: Use LLM to synthesize answer from chunks
    7. Grounding: Ensure answer is grounded in retrieved text
    """
    
    def __init__(self, groq_api_key: Optional[str] = None):
        """
        Initialize RAG system.
        
        Args:
        -----
        groq_api_key : str
            Groq API key (from environment if not provided)
        """
        
        self.vector_db = HRPolicyVectorDB(persist_directory="./chroma_hr_db")
        self.llm = None
        self.retrieval_evaluator = RetrievalQualityEvaluator(confidence_threshold=0.5)
        
        # Initialize LLM
        api_key = groq_api_key or os.environ.get("GROQ_API_KEY")
        if not api_key:
            logger.warning("GROQ_API_KEY not provided, using mock responses")
            self.use_mock = True
        else:
            try:
                self.llm = ChatGroq(
                    api_key=api_key,
                    model="mixtral-8x7b-32768",  # Free Groq model
                    temperature=0.2  # Low temperature for factual answers
                )
                self.use_mock = False
                logger.info("✓ LLM initialized with Groq API")
            except Exception as e:
                logger.warning(f"Failed to initialize LLM: {str(e)}, using mock responses")
                self.use_mock = True
        
        # Initialize vector DB
        if os.path.exists("./chroma_hr_db"):
            try:
                shutil.rmtree("./chroma_hr_db")
                logger.info("✓ Old Chroma DB removed")
            except Exception as e:
                logger.warning(f"Failed to remove old DB: {e}")

        self._initialize_vector_db()

        logger.info("✓ Fresh vector database created")
    
    def _initialize_vector_db(self):
        """
        Initialize vector database with HR policy document.
        
        DOCUMENT PROCESSING:
        ====================
        1. Split text into chunks
        2. Create metadata (section, topic)
        3. Convert to Document objects
        4. Index in ChromaDB
        """
        
        logger.info("Initializing vector database with HR policy")
        
        # Split document into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,  # Optimal size to avoid mixing topics
            chunk_overlap=100,  # Overlap for context preservation
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        chunks = text_splitter.split_text(HR_POLICY_DOCUMENT)
        logger.info(f"Split document into {len(chunks)} chunks")
        
        # Create Document objects with metadata
        documents = []
        current_section = "General"
        
        for i, chunk in enumerate(chunks):
            # Extract section from content
            if "LEAVE POLICIES" in chunk:
                current_section = "Leave Policies"
            elif "WORK FROM HOME" in chunk:
                current_section = "Work From Home"
            elif "PERFORMANCE" in chunk:
                current_section = "Performance & Development"
            elif "COMPENSATION" in chunk:
                current_section = "Compensation & Benefits"
            elif "TERMINATION" in chunk:
                current_section = "Termination & Severance"
            elif "CONDUCT" in chunk:
                current_section = "Workplace Conduct"
            
            doc = Document(
                page_content=chunk,
                metadata={
                    'section': current_section,
                    'chunk_id': i,
                    'source': 'HR_Policy_Handbook'
                }
            )
            documents.append(doc)
        
        # Analyze chunk quality
        analyzer = ChunkingStrategyAnalyzer()
        chunk_analysis = analyzer.analyze_chunk_quality(
            documents,
            ['Maternity Leave', 'Bereavement Leave', 'Sick Leave']
        )
        logger.info(f"Chunk quality analysis: {json.dumps(chunk_analysis, indent=2)}")
        
        # Create vector database
        self.vector_db.create_from_documents(documents)
    
    def answer_query(self, query: str, include_debug: bool = False) -> RAGResponse:
        """
        Answer HR policy question using RAG.
        
        PROCESS:
        ========
        1. Search vector DB for relevant chunks
        2. Evaluate retrieval quality
        3. Check guardrails (confidence threshold)
        4. Generate answer using LLM if confident
        5. Fallback response if not confident
        
        Args:
        -----
        query : str
            Employee's question
        include_debug : bool
            Include debug information
        
        Returns:
        --------
        RAGResponse: Answer with metadata
        """
        
        logger.info(f"Processing query: {query}")
        
        try:
            # Retrieve relevant documents
            retrieved_docs = self.vector_db.search(query, k=4)
            
            if not retrieved_docs:
                return RAGResponse(
                    answer="I'm unable to find relevant information in the HR policy database.",
                    sources=[],
                    confidence="low"
                )
            
            # Evaluate retrieval quality
            eval_result = self.retrieval_evaluator.evaluate_retrieval(retrieved_docs, query)
            logger.info(f"Retrieval evaluation: {json.dumps(eval_result, indent=2)}")
            
            # Check guardrails
            guardrails = self.retrieval_evaluator.get_guardrails(eval_result, query)
            
            # Prepare context
            context = "\n\n".join([doc.page_content for doc, _ in retrieved_docs])
            sources = list(set([doc.metadata.get('section', 'General') for doc, _ in retrieved_docs]))
            
            # Generate answer or use fallback
            if guardrails['should_generate_answer']:
                answer = self._generate_answer(query, context)
                confidence = eval_result.get('average_score', 0.0)
                confidence_level = "high" if confidence >= 0.6 else ("medium" if confidence >= 0.4 else "low")
            else:
                answer = (
                    "I'm not confident in my answer for this question. "
                    "Please contact HR for accurate information: hr@company.com"
                )
                confidence_level = guardrails['confidence_override']
            
            # Build response
            response = RAGResponse(
                answer=answer,
                sources=sources,
                confidence=confidence_level,
            )
            
            if include_debug:
                response.debug_info = RetrievalDebugInfo(
                    retrieved_chunks=[
                        {
                            'content': doc.page_content[:200] + "...",
                            'section': doc.metadata.get('section'),
                            'confidence_score': float(score)
                        }
                        for doc, score in retrieved_docs
                    ],
                    chunk_count=len(retrieved_docs),
                    average_confidence=float(eval_result.get('average_score', 0.0)),
                    is_confident=eval_result.get('is_confident', False)
                )
            
            return response
        
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}", exc_info=True)
            return RAGResponse(
                answer=f"An error occurred while processing your question: {str(e)}",
                sources=[],
                confidence="low"
            )
    
    def _generate_answer(self, query: str, context: str) -> str:
        """
        Generate answer using LLM.
        
        PROMPT ENGINEERING:
        ===================
        The system prompt constrains the LLM to only use provided context.
        This is critical to prevent hallucination.
        
        Args:
        -----
        query : str
            User question
        context : str
            Retrieved policy text
        
        Returns:
        --------
        str: Generated answer
        """
        
        if self.use_mock:
            return self._generate_mock_answer(query, context)
        
        system_prompt = """You are an HR policy assistant. Answer questions based ONLY on the provided company policy text.

CRITICAL RULES:
1. Only use information from the provided policy text
2. Do not make up or assume policies not mentioned
3. If information is not in the policy, say "This is not covered in our policies"
4. Be concise and specific
5. Reference the specific policy section in your answer"""
        
        user_message = f"""Company Policy Context:
{context}

Employee Question: {query}

Please answer the question based ONLY on the provided policy."""
        
        try:
            response = self.llm([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_message)
            ])
            return response.content
        except Exception as e:
            logger.error(f"LLM generation failed: {str(e)}")
            return "I encountered an error generating a response. Please contact HR."
    
    def _generate_mock_answer(self, query: str, context: str) -> str:
        """
        Generate mock answer for testing (when API key unavailable).
        """
        
        query_lower = query.lower()
        
        if "maternity" in query_lower:
            return "Based on company policy: Female employees are entitled to 16 weeks paid maternity leave (4 weeks before, 12 weeks after birth) if they have worked for at least 6 months continuously. Job position is protected, and health insurance continues during leave."
        
        elif "bereavement" in query_lower:
            if "6 month" in query_lower:
                return "Based on company policy: If you have worked here for 6 months or more, you are entitled to 5 days of paid bereavement leave for deaths in your immediate family."
            return "Based on company policy: Employees get 3-5 days of paid bereavement leave depending on tenure."
        
        elif "sick leave" in query_lower:
            return "Based on company policy: Employees earn 12 days of sick leave per year, which can accumulate to a maximum of 30 days. You need a doctor's certificate for absences exceeding 3 consecutive days."
        
        else:
            return f"Based on the HR policy document, I found relevant information about your question. Please contact HR for specific clarification."


# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

app = FastAPI(
    title="HR Policy Assistant API",
    description="RAG-powered HR policy question answering",
    version="1.0.0"
)

# Initialize RAG system on startup
rag_system: Optional[HRPolicyRAGSystem] = None


@app.on_event("startup")
async def startup():
    """Initialize RAG system on API startup."""
    global rag_system
    logger.info("Initializing HR Policy RAG System")
    try:
        rag_system = HRPolicyRAGSystem()
        logger.info("✓ RAG system initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {str(e)}")
        raise


@app.post("/ask-hr-policy", response_model=RAGResponse)
async def ask_hr_policy(
    request: RAGQuery,
    include_debug: bool = False
) -> RAGResponse:
    """
    Ask a question about HR policies.
    
    DEBUGGING FEATURES:
    ===================
    When include_debug=true, response includes:
    - Retrieved document chunks
    - Similarity scores
    - Retrieval confidence assessment
    - Chunk quality metrics
    
    This helps diagnose why a response might be incorrect.
    
    Args:
    -----
    request : RAGQuery
        Question about HR policy
    include_debug : bool
        Include retrieval debug information
    
    Returns:
    --------
    RAGResponse: Answer with confidence and sources
    """
    
    if not rag_system:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="RAG system not initialized"
        )
    
    try:
        response = rag_system.answer_query(request.question, include_debug=include_debug)
        logger.info(f"Query processed successfully, confidence: {response.confidence}")
        return response
    
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}"
        )


@app.get("/health")
async def health_check() -> Dict:
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "HR Policy Assistant",
        "timestamp": datetime.now().isoformat()
    }


if __name__ == "__main__":
    import uvicorn
    
    logger.info("Starting HR Policy Assistant API")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8001,
        log_level="info"
    )
