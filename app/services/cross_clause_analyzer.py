"""
Cross-Clause Risk Analysis Service for ContractRisk AI.

Identifies contractual risks that arise only when two or more clauses are considered together:
- Confidentiality restrictions vs broad permitted use/disclosure rights
- Liability cap in one clause vs uncapped indemnity in another
- Data deletion obligations on termination vs indefinite retention rights
- IP ownership transfer vs conflicting rights reservation or broad licensing
- Contradictory termination rights and notice requirements
"""
import re
import json
import logging
from typing import List, Dict, Any, Optional, Tuple, Set
from pydantic import BaseModel, Field, ValidationError

from app.core.config import settings
from app.models.document import SeverityLevel
from app.services.evidence_verifier import EvidenceVerifier, EvidenceVerificationResult
from app.services.severity_calibrator import SeverityCalibrator, ImpactCategory, SeverityLevelName

logger = logging.getLogger(__name__)

# Import LLM clients based on provider
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    import google.generativeai as genai
except ImportError:
    genai = None


class ExtractedClause(BaseModel):
    """Structured representation of an extracted contract clause"""
    clause_id: str = Field(..., description="Stable unique identifier for clause")
    heading: Optional[str] = Field(default=None, description="Section heading or title")
    text: str = Field(..., description="Full text of clause")
    page_start: Optional[int] = Field(default=None, description="Starting PDF page")
    page_end: Optional[int] = Field(default=None, description="Ending PDF page")
    page_number: Optional[int] = Field(default=None, description="Primary PDF page")
    char_start: int = Field(..., description="Start character offset in document")
    char_end: int = Field(..., description="End character offset in document")
    boundary_confidence: float = Field(default=1.0, description="Boundary detection confidence")
    boundary_review_required: bool = Field(default=False, description="Whether boundary is uncertain")


class LLMCrossClauseItem(BaseModel):
    """Pydantic model for validating LLM cross-clause interaction analysis"""
    has_conflict: bool = Field(default=False, description="Whether genuine risk or contradiction exists")
    finding_type: str = Field(default="cross_clause_conflict", description="Type of cross-clause finding")
    title: str = Field(default="Cross-Clause Interaction Risk", description="Descriptive title")
    description: str = Field(default="", description="Summary of interaction")
    interaction_explanation: str = Field(default="", description="Detailed explanation of how the two clauses interact or conflict")
    severity: str = Field(default="medium", description="low, medium, high, or critical")
    severity_reason: Optional[str] = Field(default=None, description="Why this severity level applies")
    impact_category: Optional[str] = Field(default=None, description="Category of contractual impact")
    recommendation: Optional[str] = Field(default=None, description="How to resolve or harmonize the clauses")
    passage_1: str = Field(default="", description="Exact quotation from first clause")
    passage_2: str = Field(default="", description="Exact quotation from second clause")
    context_dependent: bool = Field(default=False, description="Whether conflict depends on context")
    review_required: bool = Field(default=False, description="Whether human review is required")
    review_reason: Optional[str] = Field(default=None, description="Reason human review is needed")


class LLMCrossClauseOutput(BaseModel):
    """Container for LLM cross-clause response"""
    findings: List[LLMCrossClauseItem] = Field(default_factory=list)


class ClauseExtractor:
    """
    Extracts individual clauses and sections from contract text with exact page mapping,
    character offsets, and structural boundary detection.
    """

    HEADING_PATTERNS = [
        # 1. Section / Article / Clause Numbering (e.g. "Section 8. Indemnification", "8.1 Limitation of Liability", inline or multiline)
        re.compile(
            r"(?:^|\n)\s*(?:(SECTION|Section|ARTICLE|Article|CLAUSE|Clause)\s+)?(\d+(?:\.\d+)*|[A-Z]|[IVXLCDM]+)[\.\:\-\s]+([A-Za-z0-9\s,\-_/&]{2,60}?)(?:(?:\.|\:)(?=\s|$)|(?:\n|\r|\s{2,}|$|\Z))",
            re.MULTILINE
        ),
        # 2. Standalone Capitalized Headings (e.g. "8. LIMITATION OF LIABILITY", "INDEMNIFICATION")
        re.compile(
            r"(?:^|\n)\s*(\d+[\.\:\-\s]+)?([A-Z\s]{4,60})(?:\n|$)",
            re.MULTILINE
        )
    ]

    STANDARD_TITLES = {
        "limitation of liability", "indemnification", "indemnity", "confidentiality",
        "confidential information", "termination", "term and termination", "intellectual property",
        "data protection", "data privacy", "governing law", "dispute resolution", "arbitration",
        "warranties", "representation and warranties", "payment terms", "assignment", "force majeure"
    }

    @classmethod
    def extract_clauses(cls, text: str, document_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Extract structured clauses from document text with page boundaries and character offsets.
        """
        if not text or not text.strip():
            return []

        page_boundaries = EvidenceVerifier.get_page_boundaries(text)

        # 1. Detect candidate headings
        matches: List[Tuple[int, int, str]] = []  # (start_char, end_char, heading_text)

        # Try numbered section pattern first
        for m in cls.HEADING_PATTERNS[0].finditer(text):
            prefix = m.group(1) or ""
            number = m.group(2) or ""
            title = (m.group(3) or "").strip().rstrip(".:- ")
            full_heading = f"{prefix} {number}. {title}".strip() if prefix else f"{number}. {title}".strip()
            # Avoid matching standard sentences as headings
            words = title.split()
            if 0 < len(words) <= 10 and not any(title.lower().startswith(w) for w in ["the ", "this ", "each ", "either ", "neither ", "any "]):
                matches.append((m.start(), m.end(), full_heading))

        # Check for standard capitalized headings if few numbered headings found
        if len(matches) < 2:
            for m in cls.HEADING_PATTERNS[1].finditer(text):
                num = (m.group(1) or "").strip()
                title = (m.group(2) or "").strip()
                if title.lower() in cls.STANDARD_TITLES or (len(title.split()) <= 6 and title.isupper() and len(title) >= 5):
                    full_heading = f"{num} {title}".strip() if num else title
                    # Avoid duplicates
                    if not any(abs(start - m.start()) < 20 for start, _, _ in matches):
                        matches.append((m.start(), m.end(), full_heading))

        matches.sort(key=lambda x: x[0])

        clauses: List[Dict[str, Any]] = []

        # If headings found, segment document into structured clauses
        if len(matches) >= 2:
            for i, (start, h_end, heading) in enumerate(matches):
                c_start = start
                c_end = matches[i + 1][0] if i + 1 < len(matches) else len(text)
                clause_text = text[c_start:c_end].strip()

                if not clause_text:
                    continue

                page_start, span_meta = EvidenceVerifier.determine_page_number(c_start, c_end, page_boundaries)
                page_end = span_meta.get("page_span", [page_start, page_start])[-1] if page_start else None

                # Clean heading number for clause_id
                num_clean = re.sub(r"[^\w\d]", "_", heading.split()[0] if heading.split() else str(i + 1))
                clause_id = f"clause_{i + 1}_{num_clean}".lower().rstrip("_")

                clauses.append({
                    "clause_id": clause_id,
                    "heading": heading,
                    "text": clause_text,
                    "page_start": page_start,
                    "page_end": page_end,
                    "page_number": page_start,
                    "char_start": c_start,
                    "char_end": c_end,
                    "boundary_confidence": 0.95,
                    "boundary_review_required": False
                })

        # Fallback: paragraph or single-block extraction
        if not clauses:
            paragraphs = [p for p in re.split(r"\n\s*\n", text) if len(p.strip()) > 40]
            if not paragraphs:
                paragraphs = [text.strip()] if text.strip() else []

            curr_offset = 0
            for idx, p in enumerate(paragraphs):
                p_clean = p.strip()
                p_start = text.find(p_clean, curr_offset)
                if p_start == -1:
                    p_start = curr_offset
                p_end = p_start + len(p_clean)
                curr_offset = p_end

                page_num, _ = EvidenceVerifier.determine_page_number(p_start, p_end, page_boundaries)
                # First line as heading if short
                lines = [line.strip() for line in p_clean.split("\n") if line.strip()]
                first_line = lines[0] if lines else f"Paragraph {idx + 1}"
                heading = first_line[:60] if len(first_line) <= 60 else f"Clause {idx + 1}"

                clauses.append({
                    "clause_id": f"clause_p_{idx + 1}",
                    "heading": heading,
                    "text": p_clean,
                    "page_start": page_num,
                    "page_end": page_num,
                    "page_number": page_num,
                    "char_start": p_start,
                    "char_end": p_end,
                    "boundary_confidence": 0.75,
                    "boundary_review_required": len(paragraphs) <= 1
                })

        return clauses


class CrossClauseAnalyzer:
    """
    Dedicated analyzer for detecting cross-clause risks, contradictions, and interactions.
    """

    TOPIC_PATTERNS = {
        "liability_cap": [
            r"limitation\s+of\s+liability",
            r"general\s+liability",
            r"(?:total|aggregate|cumulative)\s+liability.{0,60}?(?:exceed|capped|limited)",
            r"in\s+no\s+event\s+shall.{0,60}?liability",
            r"liability.{0,50}?(?:exceed|capped|limited|cap|without\s+limit|unlimited)",
            r"unlimited\s+liability"
        ],
        "indemnity": [
            r"indemnif(?:y|ication|ies)",
            r"defend\s+and\s+hold\s+harmless",
            r"hold\s+harmless\s+from\s+and\s+against"
        ],
        "confidentiality": [
            r"confidential\s+information",
            r"non-disclosure",
            r"duty\s+of\s+confidentiality",
            r"strictly\s+confidential",
            r"shall\s+not\s+disclose"
        ],
        "data_use_or_license": [
            r"license\s+to\s+use.{0,120}?(?:data|information|content)",
            r"commercial\s+use\s+of\s+(?:data|information)",
            r"commercially\s+exploit",
            r"right\s+to\s+(?:exploit|publicize|market)",
            r"may\s+disclose.{0,60}?(?:third\s+parties|affiliates|marketing)",
            r"analytics\s+and\s+marketing"
        ],
        "data_deletion": [
            r"(?:delete|destroy|purge).{0,60}?(?:all\s+data|customer\s+data|personal\s+data)",
            r"return\s+or\s+(?:destroy|delete)",
            r"upon\s+termination.{0,60}?(?:delete|destroy)",
            r"within\s+\d+\s+days\s+of\s+termination.{0,60}?delete"
        ],
        "data_retention": [
            r"(?:retain|store|keep).{0,60}?(?:indefinite|perpetual|without\s+limit|forever)",
            r"right\s+to\s+retain.{0,60}?(?:records|information|customer\s+data)",
            r"retained\s+indefinitely"
        ],
        "ip_assignment": [
            r"(?:assigns?|transfer|own)\s+all\s+(?:right,\s+title\s+and\s+interest|worldwide\s+rights)",
            r"(?:customer|client|company)\s+shall\s+(?:own|hold)\s+all\s+right",
            r"work\s+(?:made\s+)?for\s+hire",
            r"transfer\s+all\s+intellectual\s+property",
            r"exclusive\s+property\s+of\s+(?:customer|client|company)"
        ],
        "ip_reservation": [
            r"(?:retains?|retaining)\s+all\s+(?:right,\s+title|ownership)",
            r"exclusive\s+license\s+back",
            r"sole\s+and\s+exclusive\s+owner\s+of\s+all\s+technology",
            r"vendor\s+background\s+ip"
        ],
        "termination_convenience": [
            r"terminate\s+(?:this\s+agreement\s+)?at\s+any\s+time\s+without\s+cause",
            r"immediate\s+termination\s+for\s+convenience",
            r"at\s+any\s+time\s+upon\s+written\s+notice"
        ],
        "termination_notice_or_lockin": [
            r"initial\s+term.{0,50}?non-cancelable",
            r"(?:prior\s+written\s+notice\s+of\s+at\s+least|advance\s+notice\s+of)\s+(\d+)\s+days?\s+for\s+(?:any\s+)?termination",
            r"cannot\s+be\s+terminated\s+prior\s+to"
        ]
    }

    COMPATIBLE_PAIRS = [
        ("liability_cap", "indemnity"),
        ("confidentiality", "data_use_or_license"),
        ("data_deletion", "data_retention"),
        ("ip_assignment", "ip_reservation"),
        ("termination_convenience", "termination_notice_or_lockin")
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

    def tag_clause_topics(self, clause_text: str) -> Set[str]:
        """Tag a clause with applicable contractual topics."""
        topics = set()
        lower = clause_text.lower()
        for topic, patterns in self.TOPIC_PATTERNS.items():
            if any(re.search(p, lower, re.DOTALL) for p in patterns):
                topics.add(topic)
        return topics

    def select_candidate_pairs(self, clauses: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any], str]]:
        """
        Lightweight candidate pair selection:
        Finds pairs of clauses that address related or conflicting topics.
        Avoids O(N^2) combinatorial explosion.
        """
        if len(clauses) < 2:
            return []

        tagged = []
        for c in clauses:
            topics = self.tag_clause_topics(c["text"])
            tagged.append((c, topics))

        candidates = []
        seen_pairs = set()

        for i in range(len(tagged)):
            c1, topics1 = tagged[i]
            for j in range(i + 1, len(tagged)):
                c2, topics2 = tagged[j]

                for t1, t2 in self.COMPATIBLE_PAIRS:
                    has_match = (t1 in topics1 and t2 in topics2) or (t2 in topics1 and t1 in topics2)
                    if has_match:
                        pair_key = tuple(sorted([c1["clause_id"], c2["clause_id"]]))
                        if pair_key not in seen_pairs:
                            seen_pairs.add(pair_key)
                            pair_type = f"{t1}_vs_{t2}"
                            candidates.append((c1, c2, pair_type))

        return candidates

    def analyze_cross_clauses(
        self,
        text: str,
        clauses: Optional[List[Dict[str, Any]]] = None,
        use_llm: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Execute cross-clause risk analysis across extracted contract clauses.

        Args:
            text: Full contract text
            clauses: Optional pre-extracted clauses list
            use_llm: Whether to use LLM (True) or deterministic rule fallback (False)

        Returns:
            List of evidence-backed cross-clause findings
        """
        if not text:
            return []

        if clauses is None:
            clauses = ClauseExtractor.extract_clauses(text)

        if len(clauses) < 2:
            return []

        candidate_pairs = self.select_candidate_pairs(clauses)
        if not candidate_pairs:
            return []

        findings: List[Dict[str, Any]] = []

        for c1, c2, pair_type in candidate_pairs:
            finding = None
            if use_llm and self.use_llm and self.client:
                try:
                    finding = self._analyze_pair_with_llm(c1, c2, pair_type, text)
                except Exception as e:
                    logger.warning("LLM cross-clause evaluation failed, falling back to rule analysis: %s", str(e))
                    finding = self._analyze_pair_with_rules(c1, c2, pair_type, text)
            else:
                finding = self._analyze_pair_with_rules(c1, c2, pair_type, text)

            if finding and finding.get("has_conflict", True):
                verified_finding = self._verify_and_structure_finding(finding, c1, c2, text)
                if verified_finding:
                    findings.append(verified_finding)

        return findings

    @staticmethod
    def _extract_exact_sentence_or_span(clause_text: str, patterns: List[str]) -> str:
        """
        Extract an exact, complete sentence or clause substring from clause_text
        matching one of the patterns. Guarantees that the returned quote is an exact,
        untruncated substring of clause_text without synthetic slicing.
        """
        if not clause_text or not clause_text.strip():
            return ""

        # First try to find a full sentence containing the pattern
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clause_text.strip()) if s.strip()]
        for p in patterns:
            regex = re.compile(p, re.IGNORECASE)
            for s in sentences:
                if regex.search(s) and s in clause_text:
                    return s

        # Second try: expand regex match to line boundaries within clause_text
        for p in patterns:
            m = re.search(p, clause_text, re.IGNORECASE)
            if m:
                start = clause_text.rfind("\n", 0, m.start())
                start = 0 if start == -1 else start + 1
                end = clause_text.find("\n", m.end())
                end = len(clause_text) if end == -1 else end
                candidate = clause_text[start:end].strip()
                if candidate and candidate in clause_text:
                    return candidate

        # Fallback: first non-empty line of the clause
        for line in clause_text.splitlines():
            clean_l = line.strip()
            if clean_l and clean_l in clause_text:
                return clean_l

        return clause_text.strip()

    @classmethod
    def sanitize_user_facing_text(cls, text: Optional[str]) -> str:
        """
        Strip detector prompts, internal notes, and formatting artifacts
        from user-facing explanations.
        """
        if not text:
            return ""
        cleaned_lines = []
        for line in str(text).splitlines():
            line_s = line.strip()
            if re.search(r"^(?:critical\s+rules?|detector\s+notes?|prompt\s*:|internal\s+analysis|additional\s+detection\s+notes?|rule\s+fallback)", line_s, re.IGNORECASE):
                continue
            cleaned_lines.append(line)
        cleaned = "\n".join(cleaned_lines).strip()
        # Clean double spaces
        cleaned = re.sub(r" +", " ", cleaned)
        return cleaned

    @classmethod
    def validate_and_sanitize_finding(cls, item_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate and sanitize structured cross-clause finding:
        - Removes internal prompts, detector notes, and raw detection comments.
        - Resolves contradictory recommendations (e.g., retaining vs amending).
        - Flags unsupported legal conclusions (claims of unlawfulness or illegality).
        - Ensures dual-perspective recommendations and explanations when user role is unknown.
        - Enforces mutual consistency among title, description, severity, and recommendation.
        """
        # Sanitize text fields
        item_dict["title"] = cls.sanitize_user_facing_text(item_dict.get("title"))
        item_dict["description"] = cls.sanitize_user_facing_text(item_dict.get("description"))
        item_dict["interaction_explanation"] = cls.sanitize_user_facing_text(item_dict.get("interaction_explanation"))
        item_dict["severity_reason"] = cls.sanitize_user_facing_text(item_dict.get("severity_reason"))
        rec = cls.sanitize_user_facing_text(item_dict.get("recommendation"))

        # Check for contradictory recommendations (e.g., retain unchanged vs amend)
        rec_lower = rec.lower()
        if ("retain" in rec_lower or "leave unchanged" in rec_lower) and ("amend" in rec_lower or "delete" in rec_lower or "modify" in rec_lower or "negotiate" in rec_lower):
            # Check if it already separates client vs provider perspectives
            if "if representing" not in rec_lower and "perspective" not in rec_lower:
                rec = (
                    "Reconcile the interacting clauses: If representing the party benefiting from the clause, "
                    "preserve the protection; if representing the burdened party, negotiate an express qualification or amendment."
                )

        # Check for unsupported legal claims
        unsupported_legal = bool(re.search(
            r"\b(?:is\s+unlawful|is\s+illegal|is\s+void|is\s+per\s+se\s+unenforceable|unenforceable\s+under\s+the\s+law)\b",
            item_dict["description"] + " " + item_dict.get("interaction_explanation", ""),
            re.IGNORECASE
        ))
        if unsupported_legal:
            item_dict["review_required"] = True
            if not item_dict.get("review_reason"):
                item_dict["review_reason"] = "Contains assertions regarding statutory unlawfulness/enforceability requiring formal legal jurisdiction review."

        item_dict["recommendation"] = rec
        return item_dict

    def _analyze_pair_with_llm(
        self,
        c1: Dict[str, Any],
        c2: Dict[str, Any],
        pair_type: str,
        full_text: str
    ) -> Optional[Dict[str, Any]]:
        """Evaluate interaction of two candidate clauses using configured LLM."""
        prompt = f"""You are a senior contract attorney analyzing how two clauses interact in an agreement.
Evaluate ONLY these two clauses and determine if they contain a genuine contradiction, inconsistent obligations, or risk-creating gap.

CLAUSE 1 [{c1['clause_id']}] Heading: {c1.get('heading') or 'Unspecified'}
{c1['text']}

CLAUSE 2 [{c2['clause_id']}] Heading: {c2.get('heading') or 'Unspecified'}
{c2['text']}

CRITICAL RULES:
1. Distinguish genuine contradictions/gaps from standard, harmless clauses discussing the same topic.
2. If there is NO genuine conflict, return "has_conflict": false.
3. DO NOT claim a liability cap exists if the clause states that liability is unlimited, uncapped, or not limited.
4. DO NOT claim indemnification is carved out or outside a cap unless the contract text explicitly contains carve-out language (e.g. 'notwithstanding', 'without limitation', 'except for Section X').
5. If one clause has a dollar cap and the indemnity clause is silent on the cap, classify it as an interpretive AMBIGUITY requiring review, NOT a direct contradiction.
6. If both clauses have unlimited liability or uncapped exposure, report compound uncapped exposure; DO NOT invent a cap-versus-indemnity conflict.
7. Extract EXACT, VERBATIM quotes from Clause 1 (passage_1) and Clause 2 (passage_2). Quotations must be exact substrings of the text. Do not invent, combine, or truncate passages.
8. Do not assume whether the user represents the Client or Provider. State clearly how the interaction impacts both sides, and provide a single coherent recommendation covering both perspectives.
9. Do not include internal prompts, detector instructions, or raw detection notes in the user-facing text.
10. Return ONLY a valid JSON object matching this schema:
{{
  "has_conflict": true or false,
  "finding_type": "cross_clause_conflict" | "cross_clause_liability_indemnity_mismatch" | "unlimited_liability_and_uncapped_indemnity" | "cross_clause_confidentiality_use_leak" | "cross_clause_retention_deletion_conflict" | "cross_clause_ip_transfer_reservation_conflict" | "cross_clause_termination_notice_discrepancy",
  "title": "Short descriptive title of the conflict",
  "description": "Summary of the cross-clause risk",
  "interaction_explanation": "Detailed explanation of how Clause 1 and Clause 2 interact, explaining both Client and Provider perspectives",
  "severity": "low", "medium", "high", or "critical",
  "severity_reason": "Why this severity was chosen",
  "impact_category": "financial_exposure" | "operational_disruption" | "data_privacy_security" | "restrictive_covenants" | "compliance_governance",
  "recommendation": "One coherent recommendation addressing both party perspectives",
  "passage_1": "Exact verbatim quote from Clause 1",
  "passage_2": "Exact verbatim quote from Clause 2",
  "context_dependent": true or false,
  "review_required": false
}}"""

        response_text = ""
        if self.provider == "gemini":
            response = self.client.generate_content(
                prompt,
                generation_config={"temperature": 0.1, "max_output_tokens": 1024}
            )
            response_text = response.text
        elif self.provider == "openai":
            response = self.client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=1024,
                response_format={"type": "json_object"}
            )
            response_text = response.choices[0].message.content

        # Clean JSON markdown fences
        clean_text = re.sub(r"^```(?:json)?\s*", "", response_text.strip(), flags=re.MULTILINE)
        clean_text = re.sub(r"\s*```$", "", clean_text, flags=re.MULTILINE)

        parsed = json.loads(clean_text)
        item = LLMCrossClauseItem(**parsed)
        if not item.has_conflict:
            return None
        sanitized = self.validate_and_sanitize_finding(item.model_dump())
        return sanitized

    def _analyze_pair_with_rules(
        self,
        c1: Dict[str, Any],
        c2: Dict[str, Any],
        pair_type: str,
        full_text: str
    ) -> Optional[Dict[str, Any]]:
        """
        Deterministic rule-based evaluation of candidate clause pairs.
        Accurately identifies contradictions, gaps, and permitted-use leaks
        with dual-perspective reasoning and exact quotation extraction.
        """
        text1 = c1["text"]
        text2 = c2["text"]

        # 1. Liability vs Indemnity
        if "liability_cap" in pair_type and "indemnity" in pair_type:
            # Distinguish liability clause from indemnity clause
            c1_is_ind = bool(re.search(r"indemnif|hold\s+harmless|defend", c1["text"], re.IGNORECASE))
            c2_is_ind = bool(re.search(r"indemnif|hold\s+harmless|defend", c2["text"], re.IGNORECASE))

            if not c1_is_ind and c2_is_ind:
                liab_clause, ind_clause = c1, c2
            elif c1_is_ind and not c2_is_ind:
                liab_clause, ind_clause = c2, c1
            elif "liability" in (c1.get("heading") or "").lower():
                liab_clause, ind_clause = c1, c2
            else:
                liab_clause, ind_clause = c2, c1

            unlimited_patterns = [
                r"unlimited\s+liability",
                r"no\s+(?:limit|cap)\s+on\s+liability",
                r"liability.{0,60}?without\s+(?:limit|limitation)",
                r"neither\s+party(?:'s)?\s+liability\s+shall\s+be\s+limited",
                r"in\s+no\s+event\s+shall.{0,60}?liability.{0,60}?subject\s+to\s+any\s+(?:limit|cap)",
                r"liability.{0,60}?subject\s+to\s+any\s+(?:limit|cap)"
            ]
            is_explicitly_unlimited = any(re.search(p, liab_clause["text"], re.IGNORECASE) for p in unlimited_patterns)

            cap_patterns = [
                r"(?:total|aggregate|cumulative)\s+liability.{0,60}?(?:exceed|capped|limited|shall\s+not\s+exceed)",
                r"in\s+no\s+event\s+shall.{0,60}?liability.{0,50}?exceed",
                r"liability\s+is\s+limited\s+to",
                r"liability\s+cap\s+of"
            ]
            has_real_cap = any(re.search(p, liab_clause["text"], re.IGNORECASE) for p in cap_patterns) and not is_explicitly_unlimited

            has_indemnity_carveout = bool(re.search(
                r"(?:shall\s+not\s+apply\s+to|except\s+(?:for|with\s+respect\s+to)|notwithstanding.{0,30}?).{0,60}?indemnif",
                liab_clause["text"],
                re.IGNORECASE
            )) or bool(re.search(
                r"without\s+limitation|notwithstanding\s+any\s+(?:other\s+provision|limitation\s+of\s+liability|limitation\s+herein)|notwithstanding\s+section",
                ind_clause["text"],
                re.IGNORECASE
            ))

            is_indemnity_subject_to_cap = bool(re.search(
                r"subject\s+to\s+section.{0,20}?liability|subject\s+to\s+the\s+limitation\s+of\s+liability|including\s+indemnif.{0,40}?shall\s+not\s+exceed",
                ind_clause["text"] + " " + liab_clause["text"],
                re.IGNORECASE
            ))

            # Scenario A: Explicit unlimited liability in liability clause
            if is_explicitly_unlimited:
                p1 = self._extract_exact_sentence_or_span(liab_clause["text"], unlimited_patterns)
                p2 = self._extract_exact_sentence_or_span(ind_clause["text"], [r"indemnif", r"hold\s+harmless"])
                raw = {
                    "has_conflict": True,
                    "finding_type": "unlimited_liability_and_uncapped_indemnity",
                    "title": "Compound Uncapped Liability and Broad Indemnification Exposure",
                    "description": "The agreement combines an explicitly unlimited general liability clause with broad indemnification obligations, eliminating any monetary liability ceiling across all contractual and third-party claims.",
                    "interaction_explanation": (
                        f"{liab_clause.get('heading') or 'The liability clause'} explicitly disclaims any cap on general contractual liability, "
                        f"while {ind_clause.get('heading') or 'the indemnity clause'} imposes broad indemnification obligations without a stated monetary ceiling. "
                        "Together, these clauses compound uncapped financial exposure rather than establishing a cap-versus-indemnity conflict. "
                        "The legal and commercial impact depends on whether representing the Client or Provider: for the performing or indemnifying party, this creates severe balance-sheet risk across both direct and third-party claims; for the protected or indemnified party, it secures full, unconstrained recovery."
                    ),
                    "severity": SeverityLevelName.CRITICAL,
                    "severity_reason": "Direct general liability is explicitly unlimited and third-party indemnity is uncapped, leaving the performing or indemnifying party fully exposed to catastrophic financial claims.",
                    "impact_category": ImpactCategory.FINANCIAL_EXPOSURE,
                    "recommendation": (
                        "If representing the indemnifying or performing party: Seek to negotiate a comprehensive aggregate liability cap (e.g., total fees paid in the prior 12 months) and clarify that indemnification obligations are governed by this cap or a negotiated super-cap. "
                        "If representing the customer or indemnified party: Confirm whether uncapped exposure aligns with organizational risk standards or if reciprocal protections are warranted."
                    ),
                    "passage_1": p1,
                    "passage_2": p2,
                    "context_dependent": True,
                    "review_required": False
                }
                return self.validate_and_sanitize_finding(raw)

            # Scenario B: Indemnity is expressly subject to cap -> harmonized, no conflict
            if is_indemnity_subject_to_cap:
                return None

            # Scenario C: Real cap exists and indemnity is expressly carved out
            if has_real_cap and has_indemnity_carveout:
                p1 = self._extract_exact_sentence_or_span(liab_clause["text"], cap_patterns)
                p2 = self._extract_exact_sentence_or_span(ind_clause["text"], [r"without\s+limitation", r"notwithstanding", r"indemnif"])
                raw = {
                    "has_conflict": True,
                    "finding_type": "cross_clause_liability_indemnity_mismatch",
                    "title": "Liability Cap Carve-Out for Indemnification",
                    "description": "Indemnification obligations expressly operate outside the contractual aggregate liability limitation.",
                    "interaction_explanation": (
                        f"While {liab_clause.get('heading') or 'the liability clause'} establishes an aggregate dollar limitation, "
                        f"the agreement explicitly carves out {ind_clause.get('heading') or 'indemnification obligations'} from that cap. "
                        "The legal and commercial impact depends on whether representing the Client or Provider: for the indemnifying party, this leaves exposure to third-party claims and defense costs uncapped; for the indemnified party, it preserves full third-party cost recovery without prematurely exhausting the general contract cap."
                    ),
                    "severity": SeverityLevelName.HIGH,
                    "severity_reason": "Indemnity obligation expressly bypasses the general liability cap, creating open-ended third-party financial exposure for the indemnifying party.",
                    "impact_category": ImpactCategory.FINANCIAL_EXPOSURE,
                    "recommendation": (
                        "If representing the indemnifying party: Propose subjecting indemnification obligations to a designated 'super-cap' (e.g., 2x to 3x annual contract fees) rather than leaving third-party exposure completely uncapped. "
                        "If representing the indemnified party: Maintain the carve-out to ensure third-party liabilities and defense costs can be fully recovered without exhausting the general contract cap."
                    ),
                    "passage_1": p1,
                    "passage_2": p2,
                    "context_dependent": True,
                    "review_required": False
                }
                return self.validate_and_sanitize_finding(raw)

            # Scenario D: Real cap exists, but indemnity is silent (True Ambiguity)
            if has_real_cap and not has_indemnity_carveout:
                p1 = self._extract_exact_sentence_or_span(liab_clause["text"], cap_patterns)
                p2 = self._extract_exact_sentence_or_span(ind_clause["text"], [r"indemnif", r"hold\s+harmless"])
                raw = {
                    "has_conflict": True,
                    "finding_type": "cross_clause_liability_indemnity_mismatch",
                    "title": "Ambiguous Interaction Between Liability Cap and Indemnity Scope",
                    "description": "The agreement contains an aggregate liability limitation and an indemnification clause, but does not clarify whether indemnification is subject to or excluded from the cap.",
                    "interaction_explanation": (
                        f"{liab_clause.get('heading') or 'The liability limitation clause'} specifies an aggregate ceiling, but "
                        f"{ind_clause.get('heading') or 'the indemnification clause'} contains broad defense obligations without cross-referencing that cap. "
                        "In litigation, courts vary on whether a general liability cap governs indemnity obligations absent explicit language. "
                        "The impact depends on whether representing the Client or Provider: the indemnifying party faces potential uncapped exposure if the cap is held inapplicable, while the indemnified party faces capped recovery if the cap is held applicable."
                    ),
                    "severity": SeverityLevelName.MEDIUM,
                    "severity_reason": "Absence of express cross-reference creates legal ambiguity regarding whether indemnity obligations are subject to the liability cap.",
                    "impact_category": ImpactCategory.FINANCIAL_EXPOSURE,
                    "recommendation": (
                        "Clarify party intent with an explicit cross-reference. "
                        "If representing the indemnifying party: Add 'Except as expressly provided herein, liabilities under Section [Indemnity] shall be subject to the limitations of Section [Liability]'. "
                        "If representing the indemnified party: Add 'Notwithstanding Section [Liability], indemnification obligations shall not be subject to the limitation of liability'."
                    ),
                    "passage_1": p1,
                    "passage_2": p2,
                    "context_dependent": True,
                    "review_required": True,
                    "review_reason": "Contractual ambiguity: agreement lacks an express cross-reference stating whether indemnification liabilities are subject to the aggregate liability limitation."
                }
                return self.validate_and_sanitize_finding(raw)

            # If neither cap nor unlimited liability is found, do not invent a conflict
            return None

        # 2. Confidentiality vs Permitted Use / Commercial Exploitation
        if "confidentiality" in pair_type and "data_use_or_license" in pair_type:
            conf_clause = c1 if "confidentiality" in self.tag_clause_topics(text1) else c2
            use_clause = c2 if conf_clause == c1 else c1

            p1 = self._extract_exact_sentence_or_span(
                conf_clause["text"],
                [r"shall\s+not\s+disclose", r"strictly\s+confidential", r"non-disclosure", r"strict\s+confidence"]
            )
            p2 = self._extract_exact_sentence_or_span(
                use_clause["text"],
                [r"license\s+to\s+use", r"commercial\s+use", r"publicize", r"commercially\s+exploit"]
            )

            raw = {
                "has_conflict": True,
                "finding_type": "cross_clause_confidentiality_use_leak",
                "title": "Confidentiality Restriction Clashes with Broad Data Use Rights",
                "description": "Strict confidentiality restrictions conflict with a separate clause granting broad commercial or disclosure rights.",
                "interaction_explanation": (
                    f"{conf_clause.get('heading') or 'Confidentiality clause'} prohibits disclosure and commercial use of confidential information, "
                    f"whereas {use_clause.get('heading') or 'Data Use clause'} permits broad utilization, analytics, or third-party sharing of customer data. "
                    "The legal and commercial impact depends on whether representing the Client or Provider: for the disclosing party (typically Customer), this creates risk of proprietary data leakage or unauthorized commercialization; for the recipient (typically Vendor), it creates compliance risk regarding permitted analytics."
                ),
                "severity": SeverityLevelName.HIGH,
                "severity_reason": "Conflicting obligations create legal uncertainty over proprietary data rights and commercialization boundaries.",
                "impact_category": ImpactCategory.RESTRICTIVE_COVENANTS,
                "recommendation": (
                    "Reconcile permitted use with confidentiality obligations. "
                    "If representing the customer or disclosing party: Expressly carve out confidential proprietary information and customer personal data from any commercial licensing or marketing rights. "
                    "If representing the vendor or provider: Clarify that rights are limited to aggregated, anonymized benchmarking data that cannot identify the customer."
                ),
                "passage_1": p1,
                "passage_2": p2,
                "context_dependent": True,
                "review_required": False
            }
            return self.validate_and_sanitize_finding(raw)

        # 3. Data Deletion vs Indefinite Data Retention
        if "data_deletion" in pair_type and "data_retention" in pair_type:
            del_clause = c1 if "data_deletion" in self.tag_clause_topics(text1) else c2
            ret_clause = c2 if del_clause == c1 else c1

            p1 = self._extract_exact_sentence_or_span(
                del_clause["text"],
                [r"delete", r"destroy", r"purge", r"return\s+or\s+destroy"]
            )
            p2 = self._extract_exact_sentence_or_span(
                ret_clause["text"],
                [r"indefinite", r"perpetual", r"retain", r"keep", r"store"]
            )

            raw = {
                "has_conflict": True,
                "finding_type": "cross_clause_retention_deletion_conflict",
                "title": "Data Deletion Mandate Directly Conflicts with Indefinite Retention",
                "description": "One clause mandates complete data destruction upon termination while another permits indefinite retention.",
                "interaction_explanation": (
                    f"{del_clause.get('heading') or 'Termination deletion clause'} requires prompt deletion, return, or destruction of all customer data, "
                    f"directly contradicting {ret_clause.get('heading') or 'Retention clause'} which permits indefinite retention without a disposal deadline. "
                    "The legal and commercial impact depends on whether representing the Client or Provider: for the customer, indefinite vendor retention creates severe regulatory compliance exposure under data protection laws; for the vendor, immediate destruction obligations may conflict with legal archiving and disaster-recovery backup retention."
                ),
                "severity": SeverityLevelName.HIGH,
                "severity_reason": "Direct contractual contradiction creating regulatory compliance exposure under privacy minimization standards.",
                "impact_category": ImpactCategory.DATA_PRIVACY_SECURITY,
                "recommendation": (
                    "Harmonize data retention standards. "
                    "If representing the customer: Subordinate retention rights to termination deletion obligations and require written certification of destruction. "
                    "If representing the vendor: Carve out routine electronic backups and statutory archiving requirements from immediate destruction covenants."
                ),
                "passage_1": p1,
                "passage_2": p2,
                "context_dependent": True,
                "review_required": False
            }
            return self.validate_and_sanitize_finding(raw)

        # 4. IP Assignment vs IP Reservation / Retained Rights
        if "ip_assignment" in pair_type and "ip_reservation" in pair_type:
            assign_clause = c1 if "ip_assignment" in self.tag_clause_topics(text1) else c2
            res_clause = c2 if assign_clause == c1 else c1

            p1 = self._extract_exact_sentence_or_span(
                assign_clause["text"],
                [r"assigns?\s+all\s+right", r"own\s+all\s+right", r"exclusive\s+property", r"work\s+(?:made\s+)?for\s+hire"]
            )
            p2 = self._extract_exact_sentence_or_span(
                res_clause["text"],
                [r"retains?\s+all\s+right", r"ownership", r"vendor\s+background"]
            )

            raw = {
                "has_conflict": True,
                "finding_type": "cross_clause_ip_transfer_reservation_conflict",
                "title": "IP Ownership Transfer Clashes with Vendor Rights Reservation",
                "description": "Deliverable assignment is contradicted by a broad reservation of ownership or exclusive rights.",
                "interaction_explanation": (
                    f"{assign_clause.get('heading') or 'Deliverable assignment clause'} purports to transfer exclusive ownership of deliverables to Customer, "
                    f"while {res_clause.get('heading') or 'IP reservation clause'} states that Vendor retains all right, title, and ownership of the underlying technology. "
                    "The legal impact depends on whether representing the Client or Provider: for the customer, broad vendor reservations create cloud on title for custom work; for the vendor, unqualified assignment risks inadvertently transferring pre-existing proprietary tools."
                ),
                "severity": SeverityLevelName.HIGH,
                "severity_reason": "Direct conflict over intellectual property ownership creates cloud on title and licensing uncertainty.",
                "impact_category": ImpactCategory.RESTRICTIVE_COVENANTS,
                "recommendation": (
                    "Clearly delineate intellectual property boundaries. "
                    "If representing the customer: Ensure all custom work and bespoke deliverables are assigned exclusively to customer. "
                    "If representing the vendor: Expressly define pre-existing background technology and tools as retained vendor IP, granting customer a non-exclusive license instead of full assignment."
                ),
                "passage_1": p1,
                "passage_2": p2,
                "context_dependent": True,
                "review_required": False
            }
            return self.validate_and_sanitize_finding(raw)

        # 5. Termination for Convenience vs Termination Notice / Lock-in
        if "termination_convenience" in pair_type and "termination_notice_or_lockin" in pair_type:
            conv_clause = c1 if "termination_convenience" in self.tag_clause_topics(text1) else c2
            notice_clause = c2 if conv_clause == c1 else c1

            p1 = self._extract_exact_sentence_or_span(
                conv_clause["text"],
                [r"terminate\s+(?:at\s+any\s+time|without\s+cause)"]
            )
            p2 = self._extract_exact_sentence_or_span(
                notice_clause["text"],
                [r"non-cancelable", r"advance\s+notice", r"notice\s+of\s+at\s+least"]
            )

            raw = {
                "has_conflict": True,
                "finding_type": "cross_clause_termination_notice_discrepancy",
                "title": "Convenience Termination Discrepancy with Fixed Term or Notice Period",
                "description": "Right to terminate for convenience conflicts with a fixed non-cancelable term or extended notice requirement.",
                "interaction_explanation": (
                    f"{conv_clause.get('heading') or 'Convenience clause'} allows termination at any time, "
                    f"whereas {notice_clause.get('heading') or 'Term section'} specifies a non-cancelable commitment or conflicting notice duration. "
                    "The legal impact depends on whether representing the Client or Provider: for the party seeking early exit, lock-in terms create dispute risk; for the party relying on committed revenue, immediate termination undermines financial forecasting."
                ),
                "severity": SeverityLevelName.MEDIUM,
                "severity_reason": "Inconsistent termination standards create uncertainty over exit rights and early termination damages.",
                "impact_category": ImpactCategory.OPERATIONAL_DISRUPTION,
                "recommendation": (
                    "Reconcile termination standards. "
                    "If representing the client or customer: Confirm that convenience termination is permissible following initial notice without liability for future unaccrued fees. "
                    "If representing the vendor or provider: Clarify that convenience termination during the initial term requires payment of an agreed early termination fee or committed baseline charges."
                ),
                "passage_1": p1,
                "passage_2": p2,
                "context_dependent": True,
                "review_required": True,
                "review_reason": "Contradictory contractual termination timelines require legal clarification."
            }
            return self.validate_and_sanitize_finding(raw)

        return None

    def _verify_and_structure_finding(
        self,
        raw_finding: Dict[str, Any],
        c1: Dict[str, Any],
        c2: Dict[str, Any],
        full_text: str
    ) -> Optional[Dict[str, Any]]:
        """
        Verify both passage quotations verbatim against document text and build
        a fully structured, calibrated cross-clause finding.

        Strict Safeguards:
        - Every quotation must be an exact substring of the original extracted document text.
        - Never use generated labels, comparison text ('vs'), truncated snippets ('...'),
          or LLM-written summaries as verified quotations.
        - If either source passage cannot be verified, mark the finding unverified
          and set review_required = True.
        """
        page_boundaries = EvidenceVerifier.get_page_boundaries(full_text)

        p1_raw = (raw_finding.get("passage_1") or "").strip()
        p2_raw = (raw_finding.get("passage_2") or "").strip()

        # Reject generated labels, comparison markers, or ellipsis-truncated snippets
        def is_clean_candidate(q: str) -> bool:
            if not q or len(q) < 5:
                return False
            # Check for generated labels like [Heading]:
            if q.startswith("[") and "]:" in q:
                return False
            # Check for comparison connectors
            if " vs " in q.lower() or " versus " in q.lower():
                return False
            # Check for ellipsis truncation
            if "..." in q or "…" in q:
                return False
            return True

        p1_clean = p1_raw if is_clean_candidate(p1_raw) else ""
        p2_clean = p2_raw if is_clean_candidate(p2_raw) else ""

        # Verify Passage 1
        dummy_f1 = {"evidence_text": p1_clean}
        v1 = EvidenceVerifier.verify_finding(full_text, dummy_f1, page_boundaries)

        # Verify Passage 2
        dummy_f2 = {"evidence_text": p2_clean}
        v2 = EvidenceVerifier.verify_finding(full_text, dummy_f2, page_boundaries)

        # Strictest requirement: each quotation must be an exact substring of the document text
        p1_is_exact_substr = bool(v1.verified and v1.evidence_text and (v1.evidence_text in full_text))
        p2_is_exact_substr = bool(v2.verified and v2.evidence_text and (v2.evidence_text in full_text))

        both_verified = p1_is_exact_substr and p2_is_exact_substr

        # Structured evidence passages list
        passages = [
            {
                "clause_id": c1["clause_id"],
                "heading": c1.get("heading"),
                "text": v1.evidence_text if p1_is_exact_substr else p1_raw,
                "page_number": v1.page_number if p1_is_exact_substr else c1.get("page_number"),
                "char_start": v1.char_start if p1_is_exact_substr else None,
                "char_end": v1.char_end if p1_is_exact_substr else None,
                "verified": p1_is_exact_substr,
                "match_type": v1.match_type if p1_is_exact_substr else "unverified"
            },
            {
                "clause_id": c2["clause_id"],
                "heading": c2.get("heading"),
                "text": v2.evidence_text if p2_is_exact_substr else p2_raw,
                "page_number": v2.page_number if p2_is_exact_substr else c2.get("page_number"),
                "char_start": v2.char_start if p2_is_exact_substr else None,
                "char_end": v2.char_end if p2_is_exact_substr else None,
                "verified": p2_is_exact_substr,
                "match_type": v2.match_type if p2_is_exact_substr else "unverified"
            }
        ]

        # Source clauses metadata
        source_clauses = [
            {
                "clause_id": c1["clause_id"],
                "heading": c1.get("heading"),
                "text": c1["text"][:300],
                "page_start": c1.get("page_start"),
                "page_end": c1.get("page_end"),
                "char_start": c1.get("char_start"),
                "char_end": c1.get("char_end"),
                "boundary_confidence": c1.get("boundary_confidence", 1.0)
            },
            {
                "clause_id": c2["clause_id"],
                "heading": c2.get("heading"),
                "text": c2["text"][:300],
                "page_start": c2.get("page_start"),
                "page_end": c2.get("page_end"),
                "char_start": c2.get("char_start"),
                "char_end": c2.get("char_end"),
                "boundary_confidence": c2.get("boundary_confidence", 1.0)
            }
        ]

        # Evidence confidence decoupled from legal severity
        if both_verified:
            conf_val = round((v1.confidence + v2.confidence) / 2.0, 2)
        else:
            conf_val = 0.30

        # Check review required
        review_required = bool(raw_finding.get("review_required")) or not both_verified
        review_reason = raw_finding.get("review_reason")
        if not both_verified and not review_reason:
            review_reason = "One or more supporting quotations could not be verified verbatim in original contract text."

        # Primary location metadata (from first passage)
        primary_page = v1.page_number if p1_is_exact_substr else c1.get("page_number")
        primary_start = v1.char_start if p1_is_exact_substr else c1.get("char_start")
        primary_end = v1.char_end if p1_is_exact_substr else c1.get("char_end")
        primary_evidence = v1.evidence_text if p1_is_exact_substr else (p1_raw or p2_raw)

        finding_dict = {
            "finding_type": raw_finding.get("finding_type", "cross_clause_conflict"),
            "title": raw_finding.get("title", "Cross-Clause Interaction Risk"),
            "description": raw_finding.get("description", ""),
            "severity": raw_finding.get("severity", SeverityLevelName.MEDIUM).lower(),
            "severity_reason": raw_finding.get("severity_reason") or f"Calibrated severity reflecting interaction between {c1.get('heading') or c1['clause_id']} and {c2.get('heading') or c2['clause_id']}.",
            "impact_category": raw_finding.get("impact_category") or ImpactCategory.COMMERCIAL_TERMS,
            "context_dependent": bool(raw_finding.get("context_dependent", True)),
            "evidence_text": primary_evidence,
            "page": primary_page,
            "page_number": primary_page,
            "char_start": primary_start,
            "char_end": primary_end,
            "recommendation": raw_finding.get("recommendation", "Review and harmonize the interacting clauses."),
            "risk_explanation": raw_finding.get("interaction_explanation") or raw_finding.get("description", ""),
            "interaction_explanation": raw_finding.get("interaction_explanation") or raw_finding.get("description", ""),
            "evidence_verified": both_verified,
            "evidence_match_type": "exact" if (p1_is_exact_substr and p2_is_exact_substr and v1.match_type == "exact" and v2.match_type == "exact") else ("normalized" if both_verified else "unverified"),
            "confidence": conf_val,
            "evidence_confidence": conf_val,
            "review_required": review_required,
            "review_reason": review_reason,
            "is_cross_clause": True,
            "source_clauses": source_clauses,
            "evidence_passages": passages,
            "finding_metadata": {
                "is_cross_clause": True,
                "source_clause_ids": [c1["clause_id"], c2["clause_id"]],
                "source_clause_headings": [c1.get("heading"), c2.get("heading")],
                "passage_count": len(passages),
                "interaction_explanation": raw_finding.get("interaction_explanation"),
                "severity_reason": raw_finding.get("severity_reason"),
                "impact_category": raw_finding.get("impact_category"),
                "context_dependent": raw_finding.get("context_dependent", True),
                "evidence_confidence": conf_val
            }
        }

        # Calibrate with SeverityCalibrator
        safeguards = SeverityCalibrator.detect_contract_safeguards(full_text)
        calibrated = SeverityCalibrator.calibrate_finding(finding_dict, contract_text=full_text, contract_safeguards=safeguards)
        return calibrated
