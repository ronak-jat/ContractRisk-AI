"""Contract Type Classification Service for ContractRisk AI"""
import re
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from pydantic import BaseModel, Field, ValidationError

from app.core.config import settings
from app.models.schemas import (
    ContractType,
    ContractClassificationResult,
    ContractClassificationOverrideRequest,
    SecondaryClassification
)
from app.services.evidence_verifier import EvidenceVerifier

logger = logging.getLogger(__name__)

# Optional LLM clients based on provider
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    import google.generativeai as genai
except ImportError:
    genai = None


class LLMSecondaryItem(BaseModel):
    """Pydantic model for secondary classification item in LLM response"""
    contract_type: str = Field(..., description="Secondary contract type identifier")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0, description="Estimated confidence score")
    evidence_text: Optional[str] = Field(default=None, description="Exact verbatim excerpt from document")
    reasoning: Optional[str] = Field(default=None, description="Explanation for secondary classification")


class LLMClassificationOutput(BaseModel):
    """Pydantic model for structured LLM classification response"""
    contract_type: str = Field(..., description="Primary contract type identifier from allowed list")
    secondary_types: List[str] = Field(default_factory=list, description="Secondary contract types if mixed-purpose")
    secondary_classifications: List[LLMSecondaryItem] = Field(
        default_factory=list,
        description="Secondary contract types with supporting evidence and confidence"
    )
    confidence: float = Field(default=0.7, ge=0.0, le=1.0, description="Estimated confidence score")
    evidence_text: Optional[str] = Field(default=None, description="Exact verbatim excerpt from document")
    reasoning: str = Field(default="", description="Concise explanation for classification")
    review_required: bool = Field(default=False, description="Whether human review is recommended")
    review_reason: Optional[str] = Field(default=None, description="Reason human review is required")


class ContractClassifier:
    """
    Intelligent Contract Type Classifier that identifies the primary and secondary
    contract types using a hybrid approach of high-precision deterministic rules
    and LLM inference, backed by verbatim evidence verification.
    """

    VERSION = "v1.0.0"

    CONTRACT_TYPE_LABELS = {
        ContractType.NDA.value: "Non-Disclosure Agreement (NDA)",
        ContractType.EMPLOYMENT.value: "Employment Agreement",
        ContractType.SERVICE.value: "Service Agreement",
        ContractType.CONTRACTOR.value: "Freelance / Independent Contractor Agreement",
        ContractType.LEASE.value: "Lease or Rental Agreement",
        ContractType.SALES.value: "Sales or Purchase Agreement",
        ContractType.HIRE_PURCHASE.value: "Hire-Purchase Agreement",
        ContractType.LOAN.value: "Loan or Financing Agreement",
        ContractType.PARTNERSHIP.value: "Partnership Agreement",
        ContractType.INDEMNITY.value: "Indemnity Agreement",
        ContractType.LICENSING.value: "Licensing or Intellectual Property Agreement",
        ContractType.OTHER.value: "Other Agreement",
        ContractType.UNKNOWN.value: "Unknown / Needs Review",
    }

    # Configurable mapping from contract types to relevant risk checks
    CONTRACT_TYPE_RISK_MAPPING: Dict[str, List[str]] = {
        ContractType.NDA.value: [
            "data_retention_risk",
            "unfavorable_jurisdiction",
            "unilateral_termination",
            "force_majeure_imbalance"
        ],
        ContractType.EMPLOYMENT.value: [
            "non_compete_overreach",
            "ip_transfer",
            "unilateral_termination",
            "unfavorable_jurisdiction",
            "data_retention_risk"
        ],
        ContractType.SERVICE.value: [
            "unlimited_liability",
            "broad_indemnity",
            "auto_renewal_short_notice",
            "unilateral_termination",
            "automatic_price_increase",
            "unfavorable_jurisdiction",
            "security_incident_notification",
            "data_retention_risk",
            "ip_transfer"
        ],
        ContractType.CONTRACTOR.value: [
            "ip_transfer",
            "unlimited_liability",
            "broad_indemnity",
            "unilateral_termination",
            "non_compete_overreach",
            "automatic_price_increase",
            "security_incident_notification",
            "data_retention_risk"
        ],
        ContractType.LEASE.value: [
            "auto_renewal_short_notice",
            "automatic_price_increase",
            "unilateral_termination",
            "force_majeure_imbalance",
            "unfavorable_jurisdiction"
        ],
        ContractType.SALES.value: [
            "unlimited_liability",
            "broad_indemnity",
            "automatic_price_increase",
            "unfavorable_jurisdiction",
            "force_majeure_imbalance"
        ],
        ContractType.HIRE_PURCHASE.value: [
            "unlimited_liability",
            "auto_renewal_short_notice",
            "unilateral_termination",
            "automatic_price_increase",
            "unfavorable_jurisdiction"
        ],
        ContractType.LOAN.value: [
            "unlimited_liability",
            "unilateral_termination",
            "automatic_price_increase",
            "unfavorable_jurisdiction"
        ],
        ContractType.PARTNERSHIP.value: [
            "unlimited_liability",
            "broad_indemnity",
            "ip_transfer",
            "unilateral_termination",
            "non_compete_overreach",
            "unfavorable_jurisdiction"
        ],
        ContractType.INDEMNITY.value: [
            "broad_indemnity",
            "unlimited_liability",
            "unfavorable_jurisdiction"
        ],
        ContractType.LICENSING.value: [
            "ip_transfer",
            "broad_indemnity",
            "unlimited_liability",
            "unilateral_termination",
            "auto_renewal_short_notice",
            "unfavorable_jurisdiction"
        ],
        ContractType.OTHER.value: [
            "auto_renewal_short_notice",
            "unlimited_liability",
            "broad_indemnity",
            "unilateral_termination",
            "unfavorable_jurisdiction",
            "automatic_price_increase",
            "data_retention_risk",
            "ip_transfer",
            "non_compete_overreach",
            "force_majeure_imbalance"
        ],
        ContractType.UNKNOWN.value: [
            "auto_renewal_short_notice",
            "unlimited_liability",
            "broad_indemnity",
            "unilateral_termination",
            "unfavorable_jurisdiction",
            "automatic_price_increase",
            "data_retention_risk",
            "ip_transfer",
            "non_compete_overreach",
            "force_majeure_imbalance"
        ]
    }

    # Deterministic rule patterns: (type, title_regex, keyword_regex, default_reasoning)
    DETERMINISTIC_RULES = [
        (
            ContractType.HIRE_PURCHASE.value,
            re.compile(r"\bhire[- ]purchase\b", re.IGNORECASE),
            re.compile(r"\b(hirer|owner)\b.*\b(option to purchase|installments?|bailment)\b", re.IGNORECASE | re.DOTALL),
            "Document explicitly identifies as a hire-purchase agreement with installment and asset bailment terms."
        ),
        (
            ContractType.NDA.value,
            re.compile(r"\b(non[- ]disclosure|confidentiality|proprietary information)\s+agreement\b", re.IGNORECASE),
            re.compile(r"\b(disclosing party|receiving party|confidential information)\b", re.IGNORECASE),
            "Document title and preamble specify mutual or unilateral confidentiality covenants."
        ),
        (
            ContractType.EMPLOYMENT.value,
            re.compile(r"\b(employment|executive employment|offer of employment)\s+agreement\b", re.IGNORECASE),
            re.compile(r"\b(employer|employee|salary|job duties|at-will)\b", re.IGNORECASE),
            "Document governs an employment relationship with compensation, employee duties, and workplace terms."
        ),
        (
            ContractType.CONTRACTOR.value,
            re.compile(r"\b(independent contractor|freelance|consulting|contractor services)\s+agreement\b", re.IGNORECASE),
            re.compile(r"\b(independent contractor|not an employee|form 1099|statement of work|contractor)\b", re.IGNORECASE),
            "Document establishes an independent contractor engagement without employee status."
        ),
        (
            ContractType.SERVICE.value,
            re.compile(r"\b(master\s+services?|services?|professional\s+services|service\s+level)\b.{0,60}?\bagreement\b", re.IGNORECASE),
            re.compile(r"\b(provider|client|customer|scope of services|deliverables|service fees)\b", re.IGNORECASE),
            "Document defines terms for commercial or professional services provision."
        ),
        (
            ContractType.LEASE.value,
            re.compile(r"\b(residential lease|commercial lease|lease|rental|tenancy|equipment lease)\s+agreement\b", re.IGNORECASE),
            re.compile(r"\b(landlord|tenant|lessor|lessee|premises|monthly rent|security deposit)\b", re.IGNORECASE),
            "Document governs a real estate or equipment lease with rental terms and premises access."
        ),
        (
            ContractType.SALES.value,
            re.compile(r"\b(sales?|purchase|asset purchase|supply|sale of goods)\s+agreement\b", re.IGNORECASE),
            re.compile(r"\b(buyer|seller|vendor|purchase price|delivery of goods|title and risk)\b", re.IGNORECASE),
            "Document governs the commercial sale and purchase of goods, assets, or inventory."
        ),
        (
            ContractType.LOAN.value,
            re.compile(r"\b(loan|credit facility|financing|promissory note)\s+agreement\b", re.IGNORECASE),
            re.compile(r"\b(lender|borrower|principal amount|interest rate|repayment schedule)\b", re.IGNORECASE),
            "Document establishes a financing or loan arrangement with borrowing and repayment terms."
        ),
        (
            ContractType.PARTNERSHIP.value,
            re.compile(r"\b(partnership|joint venture|operating)\s+agreement\b", re.IGNORECASE),
            re.compile(r"\b(partners?|joint venturers|capital contributions|profit sharing|partnership interest)\b", re.IGNORECASE),
            "Document governs a legal partnership or joint venture entity structure and equity."
        ),
        (
            ContractType.INDEMNITY.value,
            re.compile(r"\b(indemnity|hold harmless)\s+agreement\b", re.IGNORECASE),
            re.compile(r"\b(indemnitor|indemnitee|indemnify and hold harmless|defense against claims)\b", re.IGNORECASE),
            "Document functions primarily as a standalone indemnification and defense undertaking."
        ),
        (
            ContractType.LICENSING.value,
            re.compile(r"\b(license|licensing|software license|ip license|patent license)\s+agreement\b", re.IGNORECASE),
            re.compile(r"\b(licensor|licensee|grant of license|intellectual property|royalties|permitted use)\b", re.IGNORECASE),
            "Document grants intellectual property or software rights under defined licensing scopes."
        ),
    ]

    def __init__(self):
        self.provider = settings.LLM_PROVIDER
        if self.provider == "gemini" and settings.GEMINI_API_KEY and genai:
            genai.configure(api_key=settings.GEMINI_API_KEY)
            self.client = genai.GenerativeModel(settings.GEMINI_MODEL)
            self.use_llm = True
        elif self.provider == "openai" and settings.OPENAI_API_KEY and OpenAI:
            self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
            self.use_llm = True
        else:
            self.client = None
            self.use_llm = False

    @classmethod
    def get_type_label(cls, contract_type: str) -> str:
        """Get formatted human-readable label for a contract type"""
        return cls.CONTRACT_TYPE_LABELS.get(contract_type, contract_type.replace("_", " ").title())

    @classmethod
    def get_relevant_risk_checks(cls, contract_type: str) -> List[str]:
        """Get relevant risk checks configured for this contract type"""
        return cls.CONTRACT_TYPE_RISK_MAPPING.get(
            contract_type,
            cls.CONTRACT_TYPE_RISK_MAPPING[ContractType.UNKNOWN.value]
        )

    def extract_classification_context(self, text: str, max_chars: int = 3500) -> Tuple[str, Optional[str]]:
        """
        Extract introductory title, recitals, and preamble context for classification.
        Limits tokens sent to LLM while retaining key structural cues.
        """
        if not text:
            return "", None

        # Clean leading markers
        cleaned = re.sub(r"^--- Page \d+ ---\n?", "", text.strip())
        sample = cleaned[:max_chars]

        # Extract title line if visible
        first_lines = [line.strip() for line in sample.split("\n") if line.strip() and not line.startswith("---")]
        title_candidate = first_lines[0] if first_lines else None
        return sample, title_candidate

    @classmethod
    def has_meaningful_secondary_signal(
        cls,
        candidate_type: str,
        primary_type: str,
        text: str,
        title_snippet: str
    ) -> Tuple[bool, Optional[str], Optional[str], float]:
        """
        Evaluate whether a candidate secondary contract type has genuine, meaningful
        supporting signals rather than being an incidental or standard boilerplate clause.

        Rules:
        - Confidentiality clauses inside Service, Employment, Contractor, Sales, or Lease
          contracts are standard ancillary covenants and do NOT qualify as NDA secondary.
        - Intellectual Property or license grant clauses inside Service, Contractor, or Employment
          contracts are standard deliverable/IP terms and do NOT qualify as Licensing secondary.
        - Indemnity clauses inside Service or Sales contracts do NOT qualify as Indemnity secondary.
        - Meaningful supporting signals REQUIRE:
          1. Explicit dual-titling in document title (e.g. 'Services and License Agreement')
          2. A dedicated schedule, exhibit, or addendum specifically designated as an independent agreement
          3. Substantive operational mechanisms going beyond ancillary boilerplate (e.g. software royalties, seat licensing)

        Returns: (is_qualified, evidence_text, reasoning, confidence)
        """
        if candidate_type == primary_type:
            return False, None, None, 0.0

        # 1. Licensing secondary evaluation
        if candidate_type == ContractType.LICENSING.value:
            # Check dual title in header
            m = re.search(r"\b(?:and|&)\s+(?:(?:software|intellectual\s+property|ip|patent|technology)\s+)?(?:licensing|license)\s+agreement\b", title_snippet, re.IGNORECASE)
            if not m:
                m = re.search(r"\b(?:software\s+licens|ip\s+licens|licensing)\s+and\s+services?\b", title_snippet, re.IGNORECASE)
            if m:
                evidence = title_snippet[m.start():min(len(title_snippet), m.end() + 80)].strip()
                return True, evidence, "Contract title explicitly establishes a co-equal licensing agreement alongside services.", 0.90

            # Check dedicated schedule / exhibit / addendum
            sched_m = re.search(r"(?:Schedule|Exhibit|Addendum|Part)\s+[A-Z0-9].{0,50}?(?:Software\s+License|Intellectual\s+Property\s+License|End\s+User\s+License\s+Agreement)", text, re.IGNORECASE)
            if sched_m:
                evidence = sched_m.group(0).strip()
                return True, evidence, "Document incorporates a dedicated standalone licensing schedule or exhibit.", 0.85

            # Check substantive licensing mechanisms (royalties, metrics) combined with license grant
            subst_m = re.search(r"(?:grant\s+of\s+license|license\s+grant).{0,100}?(?:royalties|royalty\s+rate|per-user\s+fee|seat\s+license|source\s+code\s+escrow)", text, re.IGNORECASE | re.DOTALL)
            if subst_m:
                evidence = subst_m.group(0).strip()
                return True, evidence, "Document contains commercial software licensing metrics and royalty mechanisms.", 0.80

            # Otherwise, standard IP clause in services/employment is NOT a licensing agreement
            return False, None, None, 0.0

        # 2. NDA secondary evaluation
        elif candidate_type == ContractType.NDA.value:
            # Check dual title in header
            m = re.search(r"\b(?:and|&)\s+(?:non[- ]disclosure|confidentiality|proprietary\s+information)\s+agreement\b", title_snippet, re.IGNORECASE)
            if not m:
                m = re.search(r"\b(?:non[- ]disclosure|confidentiality)\s+and\s+(?:services?|consulting)\b", title_snippet, re.IGNORECASE)
            if m:
                evidence = title_snippet[m.start():min(len(title_snippet), m.end() + 80)].strip()
                return True, evidence, "Contract title explicitly establishes a co-equal non-disclosure agreement.", 0.90

            # Check dedicated standalone NDA schedule / exhibit
            sched_m = re.search(r"(?:Schedule|Exhibit|Addendum|Part)\s+[A-Z0-9].{0,50}?(?:Non[- ]Disclosure\s+Agreement|Confidentiality\s+Agreement)", text, re.IGNORECASE)
            if sched_m:
                evidence = sched_m.group(0).strip()
                return True, evidence, "Document incorporates a dedicated standalone confidentiality schedule or exhibit.", 0.85

            # Standard confidentiality section in a service/employment agreement is NOT an NDA
            return False, None, None, 0.0

        # 3. Indemnity secondary evaluation
        elif candidate_type == ContractType.INDEMNITY.value:
            m = re.search(r"\b(?:and|&)\s+(?:indemnity|defense\s+and\s+indemnification)\s+agreement\b", title_snippet, re.IGNORECASE)
            if m:
                evidence = title_snippet[m.start():min(len(title_snippet), m.end() + 80)].strip()
                return True, evidence, "Contract title explicitly establishes a standalone indemnification undertaking.", 0.90
            return False, None, None, 0.0

        # 4. Service secondary evaluation (when primary is Licensing or Contractor)
        elif candidate_type == ContractType.SERVICE.value:
            m = re.search(r"\b(?:master\s+services?|services?|professional\s+services)\b", title_snippet, re.IGNORECASE)
            if m:
                evidence = title_snippet[m.start():min(len(title_snippet), m.end() + 80)].strip()
                return True, evidence, "Contract title explicitly establishes commercial services alongside primary agreement.", 0.85
            return False, None, None, 0.0

        # 5. Contractor secondary evaluation
        elif candidate_type == ContractType.CONTRACTOR.value and primary_type == ContractType.SERVICE.value:
            m = re.search(r"\b(?:independent\s+contractor\s+and\s+master\s+services)\b", title_snippet, re.IGNORECASE)
            if m:
                evidence = title_snippet[m.start():min(len(title_snippet), m.end() + 80)].strip()
                return True, evidence, "Document title explicitly establishes dual contractor and services relationship.", 0.85
            return False, None, None, 0.0

        else:
            # Check if title explicitly names the secondary type
            for c_t, t_regex, _, _ in cls.DETERMINISTIC_RULES:
                if c_t == candidate_type:
                    m = t_regex.search(title_snippet)
                    if m:
                        evidence = title_snippet[m.start():min(len(title_snippet), m.end() + 80)].strip()
                        return True, evidence, f"Title explicitly includes indicators for {cls.get_type_label(candidate_type)}.", 0.85
            return False, None, None, 0.0

    def classify_with_rules(self, text: str) -> ContractClassificationResult:
        """
        Deterministic, rule-based contract classification based on title,
        preamble definitions, and legal terms. Prevents standard ancillary clauses
        from triggering false secondary NDA/licensing classifications.
        """
        if not text or len(text.strip()) < 20:
            return ContractClassificationResult(
                contract_type=ContractType.UNKNOWN.value,
                contract_type_label=self.get_type_label(ContractType.UNKNOWN.value),
                secondary_types=[],
                secondary_classifications=[],
                confidence=0.0,
                evidence_text=None,
                evidence_verified=False,
                reasoning="Text is empty or too short to extract classification evidence.",
                review_required=True,
                review_reason="Document text is empty or extraction failed.",
                classifier_version=self.VERSION,
                classified_by="rules",
                classified_at=datetime.utcnow().isoformat(),
                relevant_risk_categories=self.get_relevant_risk_checks(ContractType.UNKNOWN.value)
            )

        snippet, title_line = self.extract_classification_context(text)
        title_snippet = snippet[:800]

        # 1. Identify primary candidates via title and structural preamble
        title_matches: List[Tuple[str, str, float, int]] = []  # (type, evidence, score, start_pos)
        keyword_matches: List[Tuple[str, str, float, int]] = []

        for c_type, title_regex, keyword_regex, reasoning in self.DETERMINISTIC_RULES:
            t_m = title_regex.search(title_snippet)
            kw_m = keyword_regex.search(snippet)

            if t_m:
                ev = title_snippet[t_m.start():min(len(title_snippet), t_m.end() + 150)].strip()
                score = 0.95 if kw_m else 0.85
                title_matches.append((c_type, ev, score, t_m.start()))
            elif kw_m:
                ev = snippet[kw_m.start():min(len(snippet), kw_m.end() + 120)].strip()
                keyword_matches.append((c_type, ev, 0.65, kw_m.start()))

        primary_type = None
        primary_evidence = None
        primary_conf = 0.0

        if title_matches:
            # Sort by earliest title match position, then highest score
            title_matches.sort(key=lambda x: (x[3], -x[2]))
            primary_type, primary_evidence, primary_conf, _ = title_matches[0]
        elif keyword_matches:
            # Operational priority: prioritize core commercial relationship over ancillary clauses
            def kw_rank(item):
                c = item[0]
                if c in (ContractType.SERVICE.value, ContractType.EMPLOYMENT.value, ContractType.CONTRACTOR.value,
                         ContractType.LEASE.value, ContractType.SALES.value, ContractType.HIRE_PURCHASE.value,
                         ContractType.LOAN.value, ContractType.PARTNERSHIP.value):
                    return (0, -item[2])
                elif c in (ContractType.LICENSING.value, ContractType.NDA.value, ContractType.INDEMNITY.value):
                    return (1, -item[2])
                return (2, -item[2])

            keyword_matches.sort(key=kw_rank)
            primary_type, primary_evidence, primary_conf, _ = keyword_matches[0]

        if not primary_type:
            # Check for generic contract header
            if re.search(r"\bthis\s+(?:agreement|contract)\s+is\s+(?:made|entered)\b", snippet, re.IGNORECASE) or re.search(r"^\s*(?:general\s+)?(?:contract|agreement)\b", snippet, re.IGNORECASE | re.MULTILINE):
                evidence = snippet[:150].strip()
                return ContractClassificationResult(
                    contract_type=ContractType.OTHER.value,
                    contract_type_label=self.get_type_label(ContractType.OTHER.value),
                    secondary_types=[],
                    secondary_classifications=[],
                    confidence=0.50,
                    evidence_text=evidence,
                    evidence_verified=True,
                    reasoning="Generic contract detected without matching specialized category indicators.",
                    review_required=True,
                    review_reason="General contract detected; confirm specific subtype.",
                    classifier_version=self.VERSION,
                    classified_by="rules",
                    classified_at=datetime.utcnow().isoformat(),
                    relevant_risk_categories=self.get_relevant_risk_checks(ContractType.OTHER.value)
                )

            return ContractClassificationResult(
                contract_type=ContractType.UNKNOWN.value,
                contract_type_label=self.get_type_label(ContractType.UNKNOWN.value),
                secondary_types=[],
                secondary_classifications=[],
                confidence=0.20,
                evidence_text=None,
                evidence_verified=False,
                reasoning="No recognized contract title or structural preamble patterns found.",
                review_required=True,
                review_reason="Insufficient contract cues detected.",
                classifier_version=self.VERSION,
                classified_by="rules",
                classified_at=datetime.utcnow().isoformat(),
                relevant_risk_categories=self.get_relevant_risk_checks(ContractType.UNKNOWN.value)
            )

        # 2. Evaluate Secondary Possibilities using Meaningful Supporting Signals
        secondary_types: List[str] = []
        secondary_classifications: List[SecondaryClassification] = []

        # Check candidate types from title matches or keyword matches
        candidate_secondary_types = set()
        for t_item in title_matches[1:]:
            if t_item[0] != primary_type:
                candidate_secondary_types.add(t_item[0])
        for kw_item in keyword_matches:
            if kw_item[0] != primary_type:
                candidate_secondary_types.add(kw_item[0])

        for c_cand in candidate_secondary_types:
            qualified, s_ev, s_reason, s_conf = self.has_meaningful_secondary_signal(
                candidate_type=c_cand,
                primary_type=primary_type,
                text=text,
                title_snippet=title_snippet
            )
            if qualified:
                secondary_types.append(c_cand)
                secondary_classifications.append(
                    SecondaryClassification(
                        contract_type=c_cand,
                        contract_type_label=self.get_type_label(c_cand),
                        confidence=s_conf,
                        evidence_text=s_ev,
                        reasoning=s_reason
                    )
                )

        review_required = primary_conf < 0.70 or len(secondary_types) > 0
        if len(secondary_types) > 0:
            sec_labels = [self.get_type_label(s) for s in secondary_types]
            review_reason = f"Mixed-purpose contract detected with secondary types: {', '.join(sec_labels)}."
            reasoning = f"Primary contract type is {self.get_type_label(primary_type)}, with co-equal secondary purpose in {', '.join(sec_labels)}."
        elif review_required:
            review_reason = "Confidence below 0.70; manual verification recommended."
            reasoning = f"Matched preliminary signals for {self.get_type_label(primary_type)}."
        else:
            review_reason = None
            reasoning = (
                f"Document is classified as {self.get_type_label(primary_type)} based on title and operative commercial terms. "
                "Standard ancillary clauses (such as confidentiality and intellectual property rights) are integrated provisions "
                "of the primary agreement and do not constitute independent or mixed-purpose agreements."
            )

        return ContractClassificationResult(
            contract_type=primary_type,
            contract_type_label=self.get_type_label(primary_type),
            secondary_types=secondary_types,
            secondary_classifications=secondary_classifications,
            confidence=primary_conf,
            evidence_text=primary_evidence,
            evidence_verified=True,
            reasoning=reasoning,
            review_required=review_required,
            review_reason=review_reason,
            classifier_version=self.VERSION,
            classified_by="rules",
            classified_at=datetime.utcnow().isoformat(),
            relevant_risk_categories=self.get_relevant_risk_checks(primary_type)
        )

    def classify_with_llm(self, text: str) -> ContractClassificationResult:
        """
        Classify contract type using the configured LLM provider with structured JSON validation.
        """
        if not self.client:
            raise ValueError("LLM provider not configured or unavailable")

        snippet, _ = self.extract_classification_context(text)
        if not snippet or len(snippet.strip()) < 20:
            return self.classify_with_rules(text)

        allowed_types_str = ", ".join([f"'{t.value}' ({self.get_type_label(t.value)})" for t in ContractType])

        prompt = f"""You are a senior contract analyst. Classify the following contract text snippet into exactly ONE primary contract type and optional secondary types.

Allowed contract types:
{allowed_types_str}

CRITICAL RULES:
1. Select the primary 'contract_type' strictly from: 'nda', 'employment', 'service', 'contractor', 'lease', 'sales', 'hire_purchase', 'loan', 'partnership', 'indemnity', 'licensing', 'other', 'unknown'.
2. DO NOT classify a document as an NDA merely because it contains a confidentiality clause. Standard confidentiality provisions in Service, Employment, Sales, Lease, or Contractor agreements are ancillary clauses, NOT separate agreements.
3. DO NOT classify a document as a licensing agreement merely because it mentions intellectual property ownership, assignment of deliverables, or standard software licenses.
4. ONLY classify a document as mixed-purpose (with 'secondary_types' and 'secondary_classifications') if there are meaningful supporting signals, such as an explicit dual title (e.g. 'Master Services and Software License Agreement'), a dedicated standalone license/NDA schedule, or co-equal primary commercial purposes.
5. If the document is a standard commercial agreement (e.g. Master Services Agreement) containing routine confidentiality and IP terms, 'secondary_types' and 'secondary_classifications' MUST be empty [].
6. 'evidence_text' for primary and secondary classifications MUST be an exact verbatim quotation from the contract text supporting the classification.
7. Return confidence scores (0.0 to 1.0) and clear reasoning.

Contract text excerpt:
\"\"\"{snippet}\"\"\"

Return ONLY valid JSON matching this schema:
{{
  "contract_type": "string",
  "secondary_types": ["string"],
  "secondary_classifications": [
    {{
      "contract_type": "string",
      "confidence": 0.85,
      "evidence_text": "verbatim quoted text",
      "reasoning": "brief explanation"
    }}
  ],
  "confidence": 0.85,
  "evidence_text": "verbatim quoted text",
  "reasoning": "brief explanation",
  "review_required": false,
  "review_reason": null
}}"""

        raw_response = ""
        if self.provider == "gemini":
            response = self.client.generate_content(prompt)
            raw_response = response.text
        elif self.provider == "openai":
            response = self.client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": "You are a legal contract classifier. Return only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0
            )
            raw_response = response.choices[0].message.content

        # Parse JSON
        clean_json = raw_response.strip()
        if clean_json.startswith("```"):
            clean_json = re.sub(r"^```(?:json)?\n?", "", clean_json)
            clean_json = re.sub(r"\n?```$", "", clean_json)

        data = json.loads(clean_json)
        validated = LLMClassificationOutput(**data)

        # Validate contract_type against enum
        c_type = validated.contract_type.strip().lower()
        valid_types = {t.value for t in ContractType}
        if c_type not in valid_types:
            c_type = ContractType.UNKNOWN.value

        sec_types = [s.strip().lower() for s in validated.secondary_types if s.strip().lower() in valid_types and s.strip().lower() != c_type]

        # Verify evidence text verbatim in original document
        ev_verified = False
        ev_text = validated.evidence_text
        if ev_text:
            if ev_text in text:
                ev_verified = True
            else:
                norm_ev = EvidenceVerifier.normalize_for_matching(ev_text)
                norm_doc = EvidenceVerifier.normalize_for_matching(text)
                if norm_ev in norm_doc:
                    ev_verified = True
                else:
                    ev_verified = False

        # Parse and verify secondary classifications
        sec_classifications: List[SecondaryClassification] = []
        for sec_item in validated.secondary_classifications:
            stype = sec_item.contract_type.strip().lower()
            if stype in valid_types and stype != c_type:
                sec_ev = sec_item.evidence_text
                sec_verified = False
                if sec_ev:
                    if sec_ev in text or EvidenceVerifier.normalize_for_matching(sec_ev) in EvidenceVerifier.normalize_for_matching(text):
                        sec_verified = True
                sec_classifications.append(
                    SecondaryClassification(
                        contract_type=stype,
                        contract_type_label=self.get_type_label(stype),
                        confidence=sec_item.confidence,
                        evidence_text=sec_ev if sec_verified else None,
                        reasoning=sec_item.reasoning
                    )
                )

        for st in sec_types:
            if not any(sc.contract_type == st for sc in sec_classifications):
                sec_classifications.append(
                    SecondaryClassification(
                        contract_type=st,
                        contract_type_label=self.get_type_label(st),
                        confidence=0.75,
                        evidence_text=None,
                        reasoning=f"Identified as secondary contract type: {self.get_type_label(st)}"
                    )
                )

        sec_types = [sc.contract_type for sc in sec_classifications]

        review_required = validated.review_required
        review_reason = validated.review_reason

        # Safeguard: if evidence could not be verified in original text, flag review
        if ev_text and not ev_verified:
            review_required = True
            review_reason = "Quoted classification evidence could not be verified verbatim in contract text."
            confidence = min(validated.confidence, 0.40)
        else:
            confidence = validated.confidence

        if c_type == ContractType.UNKNOWN.value:
            review_required = True
            if not review_reason:
                review_reason = "Contract type is uncertain; human review required."

        return ContractClassificationResult(
            contract_type=c_type,
            contract_type_label=self.get_type_label(c_type),
            secondary_types=sec_types,
            secondary_classifications=sec_classifications,
            confidence=round(confidence, 2),
            evidence_text=ev_text,
            evidence_verified=ev_verified,
            reasoning=validated.reasoning,
            review_required=review_required,
            review_reason=review_reason,
            classifier_version=self.VERSION,
            classified_by="llm",
            classified_at=datetime.utcnow().isoformat(),
            relevant_risk_categories=self.get_relevant_risk_checks(c_type)
        )

    def classify(self, text: str, use_llm: bool = True) -> ContractClassificationResult:
        """
        Main classification entrypoint: attempts LLM classification if configured,
        with automatic deterministic rule fallback on error or timeout.
        """
        if not text or len(text.strip()) < 20:
            return self.classify_with_rules(text)

        if use_llm and self.use_llm:
            try:
                return self.classify_with_llm(text)
            except Exception as e:
                logger.warning("LLM contract classification failed or timed out: %s. Using rule-based fallback.", str(e))
                return self.classify_with_rules(text)
        else:
            return self.classify_with_rules(text)
