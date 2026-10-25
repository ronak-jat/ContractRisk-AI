"""Pydantic schemas for request/response validation"""
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime
from uuid import UUID
from enum import Enum


class ProcessingStatus(str, Enum):
    """Document processing status"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class SeverityLevel(str, Enum):
    """Audit finding severity"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ContractType(str, Enum):
    """Supported contract classification categories"""
    NDA = "nda"
    EMPLOYMENT = "employment"
    SERVICE = "service"
    CONTRACTOR = "contractor"
    LEASE = "lease"
    SALES = "sales"
    HIRE_PURCHASE = "hire_purchase"
    LOAN = "loan"
    PARTNERSHIP = "partnership"
    INDEMNITY = "indemnity"
    LICENSING = "licensing"
    OTHER = "other"
    UNKNOWN = "unknown"


class SecondaryClassification(BaseModel):
    """Detailed secondary or mixed-purpose classification candidate with evidence and confidence"""
    contract_type: str = Field(..., description="Secondary contract type identifier")
    contract_type_label: str = Field(..., description="Human-readable label for secondary contract type")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Confidence score for this secondary classification")
    evidence_text: Optional[str] = Field(default=None, description="Exact supporting passage from contract")
    reasoning: Optional[str] = Field(default=None, description="Explanation of why this secondary type is identified")


class ContractClassificationResult(BaseModel):
    """Structured contract classification result"""
    contract_type: str = Field(..., description="Primary contract type identifier")
    contract_type_label: str = Field(..., description="Human-readable label for contract type")
    secondary_types: List[str] = Field(default_factory=list, description="Secondary or mixed-purpose types")
    secondary_classifications: List[SecondaryClassification] = Field(
        default_factory=list,
        description="Detailed secondary classifications with evidence and confidence"
    )
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Estimated confidence score (0.0 to 1.0)")
    evidence_text: Optional[str] = Field(default=None, description="Exact supporting passage from contract")
    evidence_verified: bool = Field(default=False, description="Whether supporting evidence was verified in document")
    reasoning: str = Field(default="", description="Concise explanation for classification")
    review_required: bool = Field(default=False, description="Whether human review is recommended")
    review_reason: Optional[str] = Field(default=None, description="Reason review is required")
    classifier_version: str = Field(default="v1.0.0", description="Classifier engine version")
    classified_by: str = Field(default="rules", description="Method used: 'llm', 'rules', or 'user_override'")
    classified_at: Optional[str] = Field(default=None, description="ISO timestamp of classification")
    relevant_risk_categories: List[str] = Field(default_factory=list, description="Relevant risk checks for this contract type")


class ContractClassificationOverrideRequest(BaseModel):
    """Request to manually confirm or override contract classification"""
    contract_type: str = Field(..., description="User-selected contract type")
    reason: Optional[str] = Field(default="User confirmed contract type", description="Reason for override")


# Ingest Schemas
class IngestResponse(BaseModel):
    """Response for document ingestion"""
    document_ids: List[str] = Field(..., description="List of uploaded document IDs")
    total_files: int = Field(..., description="Total number of files uploaded")
    message: str = Field(default="Documents ingested successfully")


# Extract Schemas
class Signatory(BaseModel):
    """Signatory information"""
    name: str
    title: str


class ExtractRequest(BaseModel):
    """Request for data extraction"""
    document_id: str = Field(..., description="Document ID to extract data from")


class ExtractResponse(BaseModel):
    """Response for extracted data"""
    document_id: str
    parties: List[str] = Field(default_factory=list)
    effective_date: Optional[str] = None
    term: Optional[str] = None
    governing_law: Optional[str] = None
    payment_terms: Optional[str] = None
    termination: Optional[str] = None
    auto_renewal: Optional[str] = None
    confidentiality: Optional[str] = None
    indemnity: Optional[str] = None
    liability_cap: Optional[dict] = Field(
        default=None,
        description="Liability cap with 'amount' and 'currency' keys"
    )
    signatories: List[Signatory] = Field(default_factory=list)


# Ask (RAG) Schemas
class Citation(BaseModel):
    """Citation from document"""
    document_id: str
    page: Optional[int] = None
    page_number: Optional[int] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    text: str = Field(..., description="Cited text from document")
    chunk_id: Optional[str] = None
    clause_heading: Optional[str] = None
    retrieval_source: Optional[str] = None
    verified: Optional[bool] = True


class AskRequest(BaseModel):
    """Request for RAG question answering"""
    question: str = Field(..., min_length=1, max_length=2000, description="Question to ask about the contracts")
    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Specific document IDs to search in (optional)"
    )
    mode: Optional[str] = Field(default="hybrid", description="'hybrid', 'dense', or 'bm25'")
    top_k: Optional[int] = Field(default=5, ge=1, le=50, description="Number of passages to retrieve")


class AskResponse(BaseModel):
    """Response for RAG question answering"""
    answer: str = Field(..., description="Answer to the question")
    citations: List[Citation] = Field(default_factory=list, description="Citations supporting the answer")
    confidence: Optional[float] = Field(default=None, description="Confidence score")


# Retrieval Schemas
class RetrievalPassage(BaseModel):
    """Single passage returned by hybrid, dense, or sparse retrieval"""
    chunk_id: str = Field(..., description="Unique chunk identifier")
    document_id: str = Field(..., description="Document ID the passage belongs to")
    text: str = Field(..., description="Text of the passage")
    page_number: Optional[int] = Field(default=1, description="Page number of the passage")
    char_start: Optional[int] = Field(default=None, description="Character start offset")
    char_end: Optional[int] = Field(default=None, description="Character end offset")
    clause_heading: Optional[str] = Field(default=None, description="Heading of the clause if identified")
    dense_rank: Optional[int] = Field(default=None, description="Rank from dense semantic retrieval")
    dense_score: Optional[float] = Field(default=None, description="Dense similarity score")
    bm25_rank: Optional[int] = Field(default=None, description="Rank from BM25 sparse retrieval")
    bm25_score: Optional[float] = Field(default=None, description="BM25 keyword match score")
    fused_rank: int = Field(..., description="Final rank after Reciprocal Rank Fusion")
    rrf_score: Optional[float] = Field(default=None, description="Combined RRF score")
    retrieval_source: str = Field(..., description="Source of retrieval: 'both', 'dense', or 'bm25'")


class RetrievalRequest(BaseModel):
    """Request for hybrid contract passage retrieval"""
    query: str = Field(..., min_length=1, max_length=1000, description="Search query or clause text to retrieve")
    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional list of document IDs to isolate retrieval"
    )
    top_k: int = Field(default=5, ge=1, le=50, description="Number of passages to return")
    mode: Optional[str] = Field(default="hybrid", description="Retrieval mode: 'hybrid', 'dense', or 'bm25'")
    rrf_k: Optional[int] = Field(default=60, description="RRF rank smoothing constant (default: 60)")


class RetrievalResponse(BaseModel):
    """Response from retrieval API"""
    query: str
    mode: str
    total_results: int
    results: List[RetrievalPassage]


# Audit Schemas
class AuditRequest(BaseModel):
    """Request for contract audit"""
    document_id: str = Field(..., description="Document ID to audit")


class EvidencePassage(BaseModel):
    """Specific quotation passage from a source clause in cross-clause findings"""
    clause_id: Optional[str] = None
    heading: Optional[str] = None
    text: str = Field(..., description="Quoted passage from the clause")
    page_number: Optional[int] = Field(default=None, description="Page number of the passage")
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    verified: bool = Field(default=False, description="Whether quotation was verified in original text")
    match_type: str = Field(default="unverified", description="exact, normalized, or unverified")


class SourceClause(BaseModel):
    """Metadata for a source clause identified in the agreement"""
    clause_id: str = Field(..., description="Stable unique identifier for clause")
    heading: Optional[str] = Field(default=None, description="Clause title or section heading")
    text: str = Field(..., description="Full or excerpted text of the clause")
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    boundary_confidence: Optional[float] = Field(default=1.0, description="Confidence in detected clause boundary")


class AuditFinding(BaseModel):
    """Individual audit finding"""
    finding_type: str = Field(..., description="Type of finding")
    title: Optional[str] = Field(default=None, description="Short descriptive title")
    description: str = Field(..., description="Description of the risk")
    severity: SeverityLevel = Field(..., description="Severity level")
    evidence_text: Optional[str] = Field(default=None, description="Evidence text from contract")
    page: Optional[int] = Field(default=None, description="Page number")
    page_number: Optional[int] = Field(default=None, description="Page number (alias for page)")
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    recommendation: Optional[str] = Field(default=None, description="Recommendation to mitigate risk")
    risk_explanation: Optional[str] = Field(default=None, description="Why this evidence indicates a risk")
    evidence_verified: bool = Field(default=False, description="Whether evidence was verified in original document")
    evidence_match_type: str = Field(default="unverified", description="Match type: exact, normalized, or unverified")
    confidence: Optional[float] = Field(default=None, description="Confidence score between 0.0 and 1.0")
    review_required: bool = Field(default=False, description="Whether human review is required")
    review_reason: Optional[str] = Field(default=None, description="Reason human review is required")
    severity_reason: Optional[str] = Field(default=None, description="Detailed justification of calibrated risk severity")
    impact_category: Optional[str] = Field(default=None, description="Category of contractual impact")
    context_dependent: bool = Field(default=False, description="Whether the severity depends on party context or external circumstances")
    evidence_confidence: Optional[float] = Field(default=None, description="Confidence score of text match verification (0.0 to 1.0)")
    # Cross-Clause Analysis fields
    is_cross_clause: bool = Field(default=False, description="Whether finding arises from interaction between multiple clauses")
    interaction_explanation: Optional[str] = Field(default=None, description="Explanation of how the clauses interact, conflict, or create risk")
    source_clauses: List[SourceClause] = Field(default_factory=list, description="Clauses participating in the cross-clause interaction")
    evidence_passages: List[EvidencePassage] = Field(default_factory=list, description="Separate traceable quotations from each source clause")
    finding_metadata: Optional[dict] = Field(default_factory=dict, description="Additional verification metadata")


class AuditResponse(BaseModel):
    """Response for contract audit"""
    document_id: str
    findings: List[AuditFinding] = Field(default_factory=list)
    total_findings: int
    verified_findings: int = Field(default=0, description="Number of findings with verified evidence")
    review_required_count: int = Field(default=0, description="Number of findings flagged for review")
    cross_clause_findings_count: int = Field(default=0, description="Number of cross-clause interaction risks identified")
    risk_score: Optional[float] = Field(default=None, description="Overall risk score 0-100")
    scoring_methodology: Optional[str] = Field(
        default="diminishing_returns_confidence_weighted",
        description="Explainable scoring formula used"
    )
    classification: Optional[ContractClassificationResult] = Field(
        default=None,
        description="Contract type classification result"
    )


# Webhook Schemas
class WebhookEvent(BaseModel):
    """Webhook event payload"""
    event_type: str = Field(..., description="Type of event")
    document_id: str
    status: str
    timestamp: datetime
    data: Optional[dict] = None


class WebhookRequest(BaseModel):
    """Webhook configuration"""
    url: str = Field(..., description="Webhook URL to POST events to")
    events: List[str] = Field(
        default=["extraction_complete", "audit_complete"],
        description="Event types to subscribe to"
    )


# Health & Metrics Schemas
class HealthResponse(BaseModel):
    """Health check response"""
    status: str = Field(default="healthy")
    version: str
    timestamp: datetime
    database: str = Field(default="connected")


class MetricsResponse(BaseModel):
    """Metrics response"""
    total_documents: int
    documents_processed: int
    documents_pending: int
    total_extractions: int
    total_audits: int
    uptime_seconds: float


# Document Info Schema
class DocumentInfo(BaseModel):
    """Document information"""
    document_id: str
    filename: str
    status: ProcessingStatus
    page_count: Optional[int] = None
    created_at: datetime
    processed_at: Optional[datetime] = None


# Contract Version Comparison Schemas (Phase 3)
class ClauseChangeType(str, Enum):
    """Clause change classifications"""
    ADDED = "added"
    REMOVED = "removed"
    MODIFIED = "modified"
    UNCHANGED = "unchanged"


class RiskChangeType(str, Enum):
    """Risk change classifications between versions"""
    INTRODUCED = "introduced"
    REMOVED = "removed"
    MODIFIED_SEVERITY = "modified_severity"
    UNCHANGED = "unchanged"


class ClauseVersionInfo(BaseModel):
    """Detailed version-specific clause metadata"""
    clause_id: Optional[str] = None
    document_id: Optional[str] = None
    heading: Optional[str] = None
    text: Optional[str] = None
    page_number: Optional[int] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None


class ClauseAlignment(BaseModel):
    """Aligned pair of contract clauses with change classification"""
    alignment_id: str = Field(..., description="Unique alignment identifier")
    change_type: ClauseChangeType = Field(..., description="added, removed, modified, or unchanged")
    similarity_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Normalized similarity score (0.0 to 1.0)")
    is_reordered: bool = Field(default=False, description="Whether clause moved position or renumbered")
    uncertain_alignment: bool = Field(default=False, description="Whether alignment is ambiguous or uncertain")
    uncertainty_reason: Optional[str] = Field(default=None, description="Explanation for alignment uncertainty")
    original_clause: Optional[ClauseVersionInfo] = Field(default=None, description="Original version clause")
    revised_clause: Optional[ClauseVersionInfo] = Field(default=None, description="Revised version clause")
    diff_summary: Optional[str] = Field(default=None, description="Human-readable summary of textual changes")
    substantive_changes: List[str] = Field(default_factory=list, description="Specific terms, numbers, or deadlines that changed")


class RiskDiffItem(BaseModel):
    """Risk findings comparison between contract versions"""
    diff_id: str = Field(..., description="Unique risk diff identifier")
    finding_type: str = Field(..., description="Risk finding type")
    change_type: RiskChangeType = Field(..., description="introduced, removed, modified_severity, or unchanged")
    title: str = Field(..., description="Descriptive title of risk change")
    description: str = Field(..., description="Explanation of what changed between versions")
    original_severity: Optional[str] = Field(default=None, description="Original severity level")
    revised_severity: Optional[str] = Field(default=None, description="Revised severity level")
    original_evidence: Optional[str] = Field(default=None, description="Original supporting evidence")
    revised_evidence: Optional[str] = Field(default=None, description="Revised supporting evidence")
    original_page: Optional[int] = Field(default=None, description="Original page number")
    revised_page: Optional[int] = Field(default=None, description="Revised page number")
    original_offsets: Optional[dict] = Field(default=None, description="Original character offsets")
    revised_offsets: Optional[dict] = Field(default=None, description="Revised character offsets")
    explanation: str = Field(..., description="Detailed legal and operational impact of this risk transition")
    recommendation: Optional[str] = Field(default=None, description="Actionable recommendation for revision")


class ComparisonSummary(BaseModel):
    """High-level summary of clause and risk changes"""
    total_aligned_clauses: int = 0
    added_clauses_count: int = 0
    removed_clauses_count: int = 0
    modified_clauses_count: int = 0
    unchanged_clauses_count: int = 0
    reordered_clauses_count: int = 0
    uncertain_alignments_count: int = 0
    original_risk_score: Optional[float] = None
    revised_risk_score: Optional[float] = None
    risk_score_delta: Optional[float] = None
    introduced_risks_count: int = 0
    removed_risks_count: int = 0
    modified_risks_count: int = 0
    unchanged_risks_count: int = 0


class ContractComparisonRequest(BaseModel):
    """Request payload for comparing two contract versions"""
    original_document_id: str = Field(..., description="UUID of original contract document")
    revised_document_id: str = Field(..., description="UUID of revised contract document")
    use_llm_for_audit: bool = Field(default=False, description="Whether to use LLM for risk audit (default False for deterministic audit)")


class ContractComparisonResponse(BaseModel):
    """Full contract version comparison response"""
    original_document: DocumentInfo
    revised_document: DocumentInfo
    summary: ComparisonSummary
    clause_alignments: List[ClauseAlignment] = Field(default_factory=list)
    risk_diffs: List[RiskDiffItem] = Field(default_factory=list)
    disclaimer: str = Field(
        default="AI-assisted version comparison for review efficiency. Failure to align a clause or flag a risk is not legal proof of absence. Verify all changes against original agreements before signing.",
        description="Legal and analytical disclaimer"
    )

