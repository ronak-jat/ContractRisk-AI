"""Service for auditing contracts and detecting risky clauses"""
import json
import re
import logging
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, ValidationError

from app.core.config import settings
from app.models.document import SeverityLevel
from app.services.evidence_verifier import EvidenceVerifier, EvidenceVerificationResult
from app.services.risk_consolidator import RiskConsolidator
from app.services.contract_classifier import ContractClassifier
from app.services.severity_calibrator import SeverityCalibrator, ImpactCategory, SeverityLevelName
from app.services.cross_clause_analyzer import CrossClauseAnalyzer, ClauseExtractor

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


class LLMFindingItem(BaseModel):
    """Pydantic model for structured LLM finding validation"""
    finding_type: str = Field(..., description="Type of risk finding")
    title: Optional[str] = Field(default=None, description="Short title")
    description: str = Field(..., description="Detailed description")
    severity: str = Field(default="medium", description="low, medium, high, or critical")
    severity_reason: Optional[str] = Field(default=None, description="Detailed justification of calibrated risk severity")
    impact_category: Optional[str] = Field(default=None, description="Category of contractual impact")
    context_dependent: bool = Field(default=False, description="Whether severity depends on context")
    evidence_text: Optional[str] = Field(default=None, description="Exact verbatim quote from contract")
    risk_explanation: Optional[str] = Field(default=None, description="Why this evidence indicates a risk")
    recommendation: Optional[str] = Field(default=None, description="Actionable recommendation")


class LLMAuditOutput(BaseModel):
    """Container for LLM findings list"""
    findings: List[LLMFindingItem] = Field(default_factory=list)


class AuditService:
    """Audit contracts for risky clauses backed by verified evidence"""

    SEVERITY_WEIGHTS = {
        "critical": 40.0,
        "high": 25.0,
        "medium": 12.0,
        "low": 5.0
    }

    TITLES = {
        "auto_renewal_short_notice": "Auto-Renewal with Short Notice Period",
        "unlimited_liability": "Unlimited Liability Exposure",
        "broad_indemnity": "Overly Broad Indemnification Obligations",
        "unilateral_termination": "One-Sided Termination Rights",
        "convenience_termination": "Termination for Convenience",
        "unfavorable_jurisdiction": "Governing Law / Jurisdiction Disadvantage",
        "governing_law_disadvantage": "Governing Law / Jurisdiction Disadvantage",
        "automatic_price_increase": "Uncapped Automatic Price Increase",
        "data_retention_risk": "Unclear or Excessive Data Retention",
        "security_incident_notification": "Missing or Vague Security Incident Notification",
        "ip_transfer": "Broad Intellectual Property Assignment",
        "non_compete_overreach": "Overly Restrictive Non-Compete",
        "force_majeure_imbalance": "Imbalanced Force Majeure Protections",
        # Cross-Clause Risk Types
        "cross_clause_liability_indemnity_mismatch": "Liability Cap and Indemnification Mismatch",
        "unlimited_liability_and_uncapped_indemnity": "Compound Uncapped Liability and Broad Indemnification Exposure",
        "cross_clause_confidentiality_use_leak": "Confidentiality and Permitted-Use Contradiction",
        "cross_clause_retention_deletion_conflict": "Data Deletion and Retention Contradiction",
        "cross_clause_ip_transfer_reservation_conflict": "IP Assignment and Rights Reservation Conflict",
        "cross_clause_termination_notice_discrepancy": "Termination Notice and Exit Rights Discrepancy",
        "cross_clause_conflict": "Cross-Clause Interaction Conflict",
    }

    def __init__(self):
        self.provider = settings.LLM_PROVIDER

        if self.provider == "gemini" and settings.GEMINI_API_KEY:
            if genai:
                genai.configure(api_key=settings.GEMINI_API_KEY)
                self.client = genai.GenerativeModel(settings.GEMINI_MODEL)
                self.use_llm = True
            else:
                self.client = None
                self.use_llm = False
        elif self.provider == "openai" and settings.OPENAI_API_KEY:
            if OpenAI:
                self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
                self.use_llm = True
            else:
                self.client = None
                self.use_llm = False
        else:
            self.client = None
            self.use_llm = False

    def _generate_title(self, finding_type: str) -> str:
        """Generate human-readable title for a finding type"""
        return self.TITLES.get(finding_type, finding_type.replace("_", " ").title())

    def audit_with_llm(
        self,
        text: str,
        relevant_checks: Optional[List[str]] = None,
        contract_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Audit contract using LLM with strict evidence extraction and validation.

        Args:
            text: Contract text to audit
            relevant_checks: Specific risk types tailored for the detected contract type
            contract_type: Primary classification of contract

        Returns:
            List of raw findings
        """
        if not self.client:
            raise ValueError(f"{self.provider.upper()} API key not configured")

        type_context = ""
        if contract_type:
            label = ContractClassifier.get_type_label(contract_type)
            checks_list = ", ".join(relevant_checks) if relevant_checks else "standard checks"
            type_context = f"\nCONTRACT TYPE CONTEXT: The contract has been classified as '{label}'. Focus especially on risk areas relevant to this category: {checks_list}. You must also flag any other critical or unlimited liability exposures present in the document.\n"

        prompt = f"""You are a senior contract risk analyst. Analyze ONLY the provided contract text and identify risky clauses.{type_context}
CRITICAL RULES:
1. Every risk finding MUST be backed by exact evidence quoted verbatim from the provided contract text.
2. Do NOT invent, assume, or fabricate any clauses, quotations, facts, or page numbers.
3. If an evidence passage does not exist word-for-word in the text, DO NOT include that finding.
4. Separate the exact quoted evidence ('evidence_text') from your explanation ('risk_explanation').

Risk Types to inspect:
1. auto_renewal_short_notice: Auto-renewal requiring notice period of less than 30 days
2. unlimited_liability: Clauses with no liability cap or explicit unlimited liability
3. broad_indemnity: Overly broad indemnification obligations (e.g. defending any/all claims)
4. unilateral_termination: One-sided termination rights without cause
5. unfavorable_jurisdiction: Jurisdiction or governing law heavily favoring one party
6. automatic_price_increase: Automatic price escalation clauses without reasonable caps
7. data_retention_risk: Unclear, unilateral, or excessive data retention/use
8. ip_transfer: Broad assignment or transfer of pre-existing or created IP
9. non_compete_overreach: Overly restrictive non-compete covenants
10. force_majeure_imbalance: One-sided force majeure terms

For each finding, return a JSON object with:
- "finding_type": One of the risk types above
- "title": Short descriptive title
- "description": Clear explanation of the legal risk
- "severity": "low", "medium", "high", or "critical"
- "evidence_text": Exact verbatim excerpt from the contract (max 250 characters)
- "risk_explanation": Why this specific clause poses a risk to the client
- "recommendation": Actionable negotiation recommendation

Return JSON with a "findings" array. Return empty array if no genuine risks are present.

Contract text:
"""

        try:
            sample_text = text[:12000]
            if self.provider == "gemini":
                full_prompt = f"{prompt}\n\n{sample_text}"
                response = self.client.generate_content(full_prompt)
                result_text = response.text

                # Clean markdown fences
                if "```json" in result_text:
                    result_text = result_text.split("```json")[1].split("```")[0].strip()
                elif "```" in result_text:
                    result_text = result_text.split("```")[1].split("```")[0].strip()

                parsed_json = json.loads(result_text)
            else:
                response = self.client.chat.completions.create(
                    model=settings.OPENAI_MODEL,
                    messages=[
                        {"role": "system", "content": "You are a contract risk analyzer. Return only valid JSON."},
                        {"role": "user", "content": f"{prompt}\n\n{sample_text}"}
                    ],
                    temperature=0.1,
                    response_format={"type": "json_object"}
                )
                parsed_json = json.loads(response.choices[0].message.content)

            # Validate structured JSON using Pydantic
            validated_output = LLMAuditOutput.model_validate(parsed_json)
            findings = [item.model_dump() for item in validated_output.findings]

            return [self._normalize_finding(f) for f in findings]

        except (json.JSONDecodeError, ValidationError) as ve:
            logger.warning("LLM output validation failed, falling back to rule-based audit: %s", str(ve))
            raise ValueError(f"LLM output validation error: {str(ve)}")
        except Exception as e:
            logger.warning("LLM audit failed: %s", str(e))
            raise ValueError(f"LLM audit failed: {str(e)}")

    def audit_with_rules(
        self,
        text: str,
        relevant_checks: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Audit contract using rule-based patterns with exact character location tracking.
        When relevant_checks is specified, category-relevant checks are prioritized while
        ensuring clearly relevant critical/high risks are never suppressed.
        """
        findings: List[Dict[str, Any]] = []

        findings.extend(self._check_auto_renewal(text))
        findings.extend(self._check_unlimited_liability(text))
        findings.extend(self._check_broad_indemnity(text))
        findings.extend(self._check_unilateral_termination(text))
        findings.extend(self._check_price_increases(text))
        findings.extend(self._check_governing_law(text))
        findings.extend(self._check_data_retention(text))
        findings.extend(self._check_security_incident_notification(text))
        findings.extend(self._check_ip_transfer(text))

        if not relevant_checks:
            return findings

        # Filter: retain category-relevant checks OR critical/high severity risks
        filtered = []
        for f in findings:
            ftype = f.get("finding_type")
            sev = f.get("severity", "medium").lower()
            is_relevant = ftype in relevant_checks
            is_critical = sev in ("critical", "high")
            if is_relevant or is_critical:
                f_copy = dict(f)
                meta = dict(f_copy.get("finding_metadata") or {})
                meta["category_relevant"] = is_relevant
                f_copy["finding_metadata"] = meta
                filtered.append(f_copy)

        return filtered

    def _check_auto_renewal(self, text: str) -> List[Dict[str, Any]]:
        """Check for auto-renewal with short notice"""
        findings = []
        patterns = [
            r"(auto(?:matic)?(?:ally)?\s+renew.{0,140}?(?:(?:\((\d+)\)|\b(\d+)\b))\s*(?:\))?\s*days?)",
            r"(renew(?:s|al)?\s+automatic.{0,140}?(?:(?:\((\d+)\)|\b(\d+)\b))\s*(?:\))?\s*days?)"
        ]

        for pattern in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE | re.DOTALL):
                evidence = match.group(1)
                try:
                    days_str = match.group(2) or match.group(3)
                    days = int(days_str)
                    if days <= 30:
                        findings.append({
                            "finding_type": "auto_renewal_short_notice",
                            "title": "Auto-Renewal with Short Notice Period",
                            "description": f"Auto-renewal clause with only {days} days notice (less than 30 days recommended)",
                            "severity": "high" if days <= 15 else "medium",
                            "evidence_text": evidence,
                            "char_start": match.start(1),
                            "char_end": match.end(1),
                            "risk_explanation": f"Notice window of {days} days increases likelihood of inadvertent contract renewal.",
                            "recommendation": "Negotiate for at least 30-60 days written notice prior to auto-renewal date."
                        })
                except (ValueError, IndexError):
                    pass

        return findings

    def _check_unlimited_liability(self, text: str) -> List[Dict[str, Any]]:
        """Check for unlimited liability exposure"""
        findings = []

        # Check for explicit unlimited liability language
        unlimited_patterns = [
            r"(unlimited\s+liability)",
            r"(no\s+limit\s+on\s+liability)",
            r"(liability.{0,50}?without\s+limit)",
            r"(in\s+no\s+event\s+shall.{0,50}?liability\s+be\s+subject\s+to\s+any\s+(?:limit|cap))"
        ]

        for pattern in unlimited_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE | re.DOTALL):
                findings.append({
                    "finding_type": "unlimited_liability",
                    "title": "Unlimited Liability Exposure",
                    "description": "Contract contains explicit unlimited liability exposure",
                    "severity": "critical",
                    "evidence_text": match.group(1),
                    "char_start": match.start(1),
                    "char_end": match.end(1),
                    "risk_explanation": "Exposes the company to uncapped damages that could exceed contract value.",
                    "recommendation": "Insert a comprehensive liability cap (e.g., aggregate fees paid in last 12 months)."
                })
        if findings:
            return findings

        # Check if there is an explicit liability cap
        cap_pattern = r"(?:liability.{0,200}?(?:limit|cap|shall\s+not\s+exceed).{0,100}?(?:(?:\$|USD|EUR)?\s*[\d,]+|fees\s+paid)|(?:aggregate|total|cumulative)\s+liability.{0,80}?(?:shall\s+not\s+exceed|limited\s+to|capped\s+at))"
        has_cap = bool(re.search(cap_pattern, text, re.IGNORECASE | re.DOTALL))

        # If liability is mentioned but no cap is found
        if not has_cap and re.search(r"liability", text, re.IGNORECASE):
            findings.append({
                "finding_type": "unlimited_liability",
                "title": "No Liability Limitation Identified",
                "description": "No explicit liability cap was identified in the contract text",
                "severity": "high",
                "evidence_text": "No liability limitation clause identified",
                "char_start": None,
                "char_end": None,
                "risk_explanation": "Without an express limitation of liability, common law damages may be uncapped.",
                "recommendation": "Add an explicit limitation of liability clause capping direct damages.",
                "finding_metadata": {"negative_inference": True}
            })

        return findings

    def _check_ip_transfer(self, text: str) -> List[Dict[str, Any]]:
        """Check for broad or overreaching intellectual property transfer"""
        findings = []
        patterns = [
            r"((?:assigns?|transfers?)\s+all\s+(?:intellectual\s+property|ip|inventions|proprietary\s+tools|background\s+creations).{0,120}?(?:without\s+(?:any\s+)?limitation|without\s+reservation))",
            r"((?:all|any)\s+background\s+(?:ip|intellectual\s+property|tools|technology)\s+(?:shall\s+become|shall\s+be\s+owned\s+by|assigned\s+to)\s+(?:client|company|customer))"
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                findings.append({
                    "finding_type": "ip_transfer",
                    "title": "Broad Pre-Existing IP Assignment",
                    "description": "Contract assigns pre-existing or background intellectual property to the other party without reservation.",
                    "severity": "high",
                    "evidence_text": match.group(1).strip(),
                    "char_start": match.start(1),
                    "char_end": match.end(1),
                    "risk_explanation": "Broad IP assignment clauses can inadvertently transfer ownership of proprietary background tools or pre-existing technology.",
                    "recommendation": "Carve out pre-existing background IP and grant a non-exclusive license instead of full ownership assignment.",
                    "impact_category": "intellectual_property"
                })
                break
        return findings

    def _check_broad_indemnity(self, text: str) -> List[Dict[str, Any]]:
        """
        Check for broad indemnification obligations with evidence-based scope analysis:
        responsible parties, covered claims, triggering conduct, exclusions, and presence
        or absence of liability caps. Avoids claiming indemnity is uncapped unless expressly supported.
        """
        findings = []
        broad_patterns = [
            r"(indemnif.{0,120}?(?:any|all)\s+(?:claims|losses|damages|liabilities|expenses|costs))",
            r"(indemnif.{0,100}?(?:defend|hold harmless).{0,100}?(?:any|all))",
            r"(defend,\s+indemnify,?\s+and\s+hold\s+harmless.{0,120}?(?:claims|damages))"
        ]

        matched_span = None
        for pattern in broad_patterns:
            m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if m:
                matched_span = m
                break

        if not matched_span:
            return findings

        # Extract context window around indemnity for scope evaluation
        c_start = matched_span.start(1)
        c_end = matched_span.end(1)
        context_start = max(0, c_start - 100)
        context_end = min(len(text), c_end + 300)
        surrounding_clause = text[context_start:context_end]

        # 1. Scope Analysis: Responsible Party
        is_mutual = bool(re.search(r"\b(?:each\s+party|mutually|both\s+parties)\b", surrounding_clause, re.IGNORECASE))
        provider_indemnifies = bool(re.search(r"\b(?:provider|supplier|vendor|contractor)\s+(?:shall|agrees\s+to)\s+indemnify\b", surrounding_clause, re.IGNORECASE))
        customer_indemnifies = bool(re.search(r"\b(?:customer|client|buyer)\s+(?:shall|agrees\s+to)\s+indemnify\b", surrounding_clause, re.IGNORECASE))

        if is_mutual:
            party_scope = "Mutual indemnification by both parties"
        elif provider_indemnifies:
            party_scope = "Unilateral indemnification by Provider/Supplier"
        elif customer_indemnifies:
            party_scope = "Unilateral indemnification by Customer/Client"
        else:
            party_scope = "Indemnification undertaking (party role depends on client representation)"

        # 2. Scope Analysis: Covered Claims & Triggering Conduct
        covers_ip = bool(re.search(r"\b(?:intellectual\s+property|infringement|copyright|patent|trade\s+secret)\b", surrounding_clause, re.IGNORECASE))
        covers_all_claims = bool(re.search(r"\b(?:any\s+and\s+all|all\s+claims|any\s+claim|losses|damages)\b", surrounding_clause, re.IGNORECASE))
        trigger_breach = bool(re.search(r"\b(?:breach\s+of\s+(?:this\s+)?agreement|material\s+breach|negligence|willful\s+misconduct)\b", surrounding_clause, re.IGNORECASE))

        covered_summary = []
        if covers_ip:
            covered_summary.append("third-party intellectual property claims")
        if covers_all_claims:
            covered_summary.append("broad direct and third-party liabilities")
        if trigger_breach:
            covered_summary.append("claims arising from contractual breach or misconduct")

        scope_details = "; ".join(covered_summary) if covered_summary else "broad third-party claims and liabilities"

        # 3. Scope Analysis: Exclusions
        has_exclusions = bool(re.search(r"\b(?:except\s+to\s+the\s+extent|excluding|shall\s+not\s+apply\s+to\s+the\s+extent|provided\s+that\s+indemnitor\s+shall\s+have\s+no\s+liability)\b", surrounding_clause, re.IGNORECASE))
        exclusion_note = "Contains express exclusions (e.g. contributory fault or unauthorized use)" if has_exclusions else "No express exclusions identified in the reviewed clause text"

        # 4. Scope Analysis: Monetary limits and separate liability cap
        is_expressly_uncapped = bool(re.search(
            r"\b(?:without\s+(?:any\s+)?(?:limit|limitation|cap)|notwithstanding\s+any\s+(?:other\s+)?provision|shall\s+not\s+be\s+subject\s+to\s+any\s+liability\s+(?:cap|limit))\b",
            surrounding_clause,
            re.IGNORECASE
        ))

        # Check full text for general liability cap
        cap_pattern = r"(?:aggregate|total|cumulative)\s+liability.{0,80}?(?:shall\s+not\s+exceed|limited\s+to|capped\s+at)|liability.{0,60}?(?:limited\s+to|capped\s+at).{0,60}?(?:\$|usd|eur|fees\s+paid)"
        has_separate_cap = bool(re.search(cap_pattern, text, re.IGNORECASE | re.DOTALL))

        if is_expressly_uncapped:
            cap_status = "Clause is expressly excluded from liability limitations in the examined provisions."
            severity = "critical"
        elif has_separate_cap:
            cap_status = "A general liability limitation was identified elsewhere in the agreement, which may bound overall financial exposure unless indemnification is carved out."
            severity = "medium"
        else:
            cap_status = "No applicable cap identified in the reviewed provisions."
            severity = "high"

        evidence_text = matched_span.group(1).strip()

        findings.append({
            "finding_type": "broad_indemnity",
            "title": "Broad Indemnification Obligations",
            "description": f"Indemnification clause ({party_scope}) covers {scope_details}. {cap_status}",
            "severity": severity,
            "evidence_text": evidence_text,
            "char_start": c_start,
            "char_end": c_end,
            "risk_explanation": (
                f"Scope of indemnity: {party_scope}; covered claims: {scope_details}. "
                f"Exclusions: {exclusion_note}. Cap status: {cap_status} "
                "Risk depends on which party the user represents: If representing the indemnifying party, this clause creates substantial financial exposure and obligation to fund legal defense for covered claims. "
                "If representing the indemnified party, broad coverage is commercially protective but must be verified against reciprocal exposure and practical enforceability."
            ),
            "recommendation": (
                "When user's role is unknown: If representing the indemnifying party, narrow covered claims to third-party actions directly resulting from material breach or gross negligence, "
                "ensure claims are subject to the contract's aggregate liability cap, and insert express exclusions for client contributory fault. "
                "If representing the indemnified party, ensure defense obligations include prompt written notice, right to associate counsel, and reasonable settlement control."
            ),
            "context_dependent": True,
            "impact_category": "financial_exposure",
            "finding_metadata": {
                "party_scope": party_scope,
                "scope_details": scope_details,
                "has_exclusions": has_exclusions,
                "cap_status": cap_status,
                "is_expressly_uncapped": is_expressly_uncapped,
                "has_separate_cap": has_separate_cap,
                "role_dependent": True
            }
        })

        return findings

    def _check_unilateral_termination(self, text: str) -> List[Dict[str, Any]]:
        """Check for one-sided termination rights"""
        findings = []
        patterns = [
            r"(\[Other Party\].{0,100}?may terminate.{0,100}?at any time)",
            r"(terminate\s+(?:this\s+)?agreement\s+at\s+any\s+time\s+(?:with\s+or\s+without|with|without)\s+cause)"
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                findings.append({
                    "finding_type": "unilateral_termination",
                    "title": "One-Sided Termination Without Cause",
                    "description": "Contract permits termination without cause, creating commercial uncertainty",
                    "severity": "medium",
                    "evidence_text": match.group(1),
                    "char_start": match.start(1),
                    "char_end": match.end(1),
                    "risk_explanation": "Enables termination on short notice after investments have been made.",
                    "recommendation": "Require cause for early termination or negotiate reciprocal notice with fee recoupment."
                })
                break

        return findings

    def _check_price_increases(self, text: str) -> List[Dict[str, Any]]:
        """Check for automatic price increases"""
        findings = []
        patterns = [
            r"(price.{0,100}?(?:increase|escalat).{0,100}?automatic)",
            r"(automatic.{0,100}?price.{0,100}?increase)",
            r"(increase\s+fees\s+automatically)"
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                has_cap = bool(re.search(r"(?:not\s+(?:to\s+)?exceed|maximum|cap).{0,50}?\d+%", text, re.IGNORECASE | re.DOTALL))
                severity = "low" if has_cap else "medium"
                findings.append({
                    "finding_type": "automatic_price_increase",
                    "title": "Automatic Price Escalation Clause",
                    "description": "Contract allows automatic price increases" + (" without a defined cap" if not has_cap else " with cap"),
                    "severity": severity,
                    "evidence_text": match.group(1),
                    "char_start": match.start(1),
                    "char_end": match.end(1),
                    "risk_explanation": "Automatic fee escalation can lead to compounding cost increases over multi-year terms.",
                    "recommendation": "Cap increases to CPI or max 3-5% annually and require advance written notice."
                })
                break

        return findings

    def _check_governing_law(self, text: str) -> List[Dict[str, Any]]:
        """
        Check for governing law, jurisdiction, venue, and arbitration clauses.
        Evaluates distinct legal concepts and avoids labeling standard commercial forums
        (including Indian law) as inherently unfavorable without context or mismatch.
        """
        findings = []

        gov_law_pattern = r"((?:governed\s+by|construed\s+in\s+accordance\s+with)\s+the\s+laws\s+of\s+([a-zA-Z\s]+?)(?:\.|;|,|\n|$))"
        jurisdiction_pattern = (
            r"((?:exclusive\s+|non-exclusive\s+)?(?:jurisdiction|venue)\s+of\s+(?:the\s+)?courts\s+(?:of|in)\s+([a-zA-Z\s]+?)(?:\.|;|,|\n|$)|"
            r"(?:the\s+)?courts\s+(?:of|in)\s+([a-zA-Z\s]+?).{0,50}?(?:exclusive\s+|non-exclusive\s+)?jurisdiction(?:\.|;|,|\n|$)|"
            r"(?:jurisdiction|venue)\b.{0,40}?courts?\s+(?:of|in)\s+([a-zA-Z\s]+?)(?:\.|;|,|\n|$))"
        )
        arbitration_pattern = r"((?:disputes?\s+shall\s+be\s+)?(?:resolved\s+by\s+|submitted\s+to\s+)?arbitration\s+(?:in|under|administered\s+by)\s+([a-zA-Z\s]+?)(?:\.|;|,|\n|$))"

        gov_match = re.search(gov_law_pattern, text, re.IGNORECASE)
        jur_match = re.search(jurisdiction_pattern, text, re.IGNORECASE)
        arb_match = re.search(arbitration_pattern, text, re.IGNORECASE)

        primary_match = gov_match or jur_match or arb_match
        if not primary_match:
            return findings

        # Identify distinct concepts present in text
        identified_concepts = []
        if gov_match:
            identified_concepts.append("governing law")
        if jur_match:
            identified_concepts.append("jurisdiction / venue")
        if arb_match:
            identified_concepts.append("arbitration / dispute resolution")

        concepts_str = ", ".join(identified_concepts) if identified_concepts else "dispute resolution"

        # Determine designated forum/jurisdiction name
        jurisdiction_name = ""
        if gov_match:
            jurisdiction_name = gov_match.group(2).strip()
        elif jur_match:
            jurisdiction_name = (jur_match.group(2) or jur_match.group(3) or jur_match.group(4) or "").strip()
        elif arb_match:
            jurisdiction_name = arb_match.group(2).strip()

        evidence_text = primary_match.group(1).strip()
        char_start = primary_match.start(1)
        char_end = primary_match.end(1)

        # Evaluate whether text contains an expressly inconvenient, remote offshore, or unilateral forum
        lower_text = text.lower()
        is_unilateral_forum = bool(re.search(
            r"(?:only\s+party\s+[a-z]|one\s+party\s+may|exclusive\s+right\s+to\s+bring\s+action\s+in\s+any)",
            lower_text
        ))
        is_offshore_forum = any(
            x in jurisdiction_name.lower() for x in ["cayman", "bermuda", "bvi", "british virgin islands", "panama", "seychelles"]
        )

        is_demonstrably_unfavorable = is_unilateral_forum or is_offshore_forum

        if is_demonstrably_unfavorable:
            findings.append({
                "finding_type": "unfavorable_jurisdiction",
                "title": "Inconvenient or One-Sided Forum Selection",
                "description": f"Contract establishes an inconvenient or one-sided forum ({jurisdiction_name}) for {concepts_str}.",
                "severity": "medium",
                "evidence_text": evidence_text,
                "char_start": char_start,
                "char_end": char_end,
                "risk_explanation": (
                    f"Clause establishes forum selection in {jurisdiction_name}. "
                    "Unilateral or remote offshore forum selection imposes disproportionate litigation costs and enforcement hurdles."
                ),
                "recommendation": "Negotiate a mutually convenient forum, reciprocal court access, or neutral international arbitration.",
                "context_dependent": True,
                "impact_category": "compliance_governance",
                "finding_metadata": {
                    "identified_concepts": identified_concepts,
                    "designated_jurisdiction": jurisdiction_name,
                    "is_unfavorable": True
                }
            })
        else:
            # Standard jurisdiction / governing law (India, Delaware, UK, California, New York, etc.)
            findings.append({
                "finding_type": "unfavorable_jurisdiction",
                "title": "Governing Law and Forum Selection (Context-Dependent)",
                "description": f"Contract specifies {concepts_str} designating {jurisdiction_name}.",
                "severity": "low",
                "evidence_text": evidence_text,
                "char_start": char_start,
                "char_end": char_end,
                "risk_explanation": (
                    f"The contract identifies {concepts_str} in {jurisdiction_name}. "
                    "Governing law determines substantive legal interpretation, whereas jurisdiction and venue determine the dispute forum. "
                    f"Designating {jurisdiction_name} is a standard commercial choice of law and is not inherently unfavorable under applicable law. "
                    "Whether this presents an operational or legal disadvantage depends on your organization's primary place of business, "
                    "local counsel presence, and enforcement capabilities. Missing context: User's home jurisdiction and operational domicile are unknown."
                ),
                "recommendation": (
                    f"Evaluate whether {jurisdiction_name} aligns with your organization's physical domicile and legal resources. "
                    "If operations are outside this territory, assess cross-border litigation costs or propose your home jurisdiction or neutral arbitration."
                ),
                "context_dependent": True,
                "impact_category": "compliance_governance",
                "finding_metadata": {
                    "identified_concepts": identified_concepts,
                    "designated_jurisdiction": jurisdiction_name,
                    "missing_context": ["user_home_jurisdiction", "user_role"],
                    "is_unfavorable": False
                }
            })

        return findings

    def _check_data_retention(self, text: str) -> List[Dict[str, Any]]:
        """Check for indefinite or excessive data retention"""
        findings = []
        patterns = [
            r"((?:retain|store|keep).{0,60}?(?:personal\s+data|customer\s+data|user\s+data|information|records).{0,60}?(?:indefinite(?:ly)?|perpetual(?:ly)?|without\s+(?:any\s+)?time\s+limit|forever))",
            r"((?:right\s+to\s+retain|retained\s+indefinitely).{0,60}?(?:personal|customer|data|records))"
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                findings.append({
                    "finding_type": "data_retention_risk",
                    "title": "Unclear or Excessive Data Retention",
                    "description": "Contract permits indefinite or excessive data retention without defined disposal schedule",
                    "severity": "high",
                    "evidence_text": match.group(1).strip(),
                    "char_start": match.start(1),
                    "char_end": match.end(1),
                    "risk_explanation": "Indefinite data retention conflicts with privacy compliance standards (e.g. GDPR storage limitation).",
                    "recommendation": "Specify maximum retention periods (e.g., 30-90 days post-termination) and secure deletion procedures.",
                    "impact_category": "data_privacy_security"
                })
                break
        return findings

    def _check_security_incident_notification(self, text: str) -> List[Dict[str, Any]]:
        """
        Check for security incident notification obligations across 3 distinct tiers:
        1. No notification obligation
        2. Obligation present without a defined deadline
        3. Obligation present with a defined deadline
        Avoids claiming GDPR universally mandates 72-hour customer notification;
        presents 24-72 hours as a recommended contractual negotiation target.
        """
        findings = []

        incident_clause_patterns = [
            # Express disclaimer of notification
            r"((?:no\s+obligation\s+to\s+notify|not\s+(?:be\s+)?required\s+to\s+notify)\b.{0,60}?(?:security\s+incidents?|data\s+breach(?:es)?|breach\s+of\s+security|unauthorized\s+(?:access|disclosure)))",
            # Notification followed by incident (capturing full clause up to sentence end)
            r"((?:notify|notification|inform|report)\b.{0,80}?(?:security\s+incidents?|data\s+breach(?:es)?|breach\s+of\s+security|unauthorized\s+(?:access|disclosure)).{0,150}?(?:\.|\n|;|$))",
            # Incident followed by notification (capturing full clause up to sentence end)
            r"((?:security\s+incidents?|data\s+breach(?:es)?|breach\s+of\s+security|unauthorized\s+(?:access|disclosure)).{0,80}?(?:notify|notification|inform|report)\b.{0,150}?(?:\.|\n|;|$))"
        ]

        found_match = None
        for pattern in incident_clause_patterns:
            m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if m:
                found_match = m
                break

        # Check for explicit disclaimer of notification
        if found_match and re.search(r"\b(?:no\s+obligation\s+to\s+notify|not\s+(?:be\s+)?required\s+to\s+notify)\b", found_match.group(1), re.IGNORECASE):
            findings.append({
                "finding_type": "security_incident_notification",
                "title": "Express Exclusion of Security Incident Notification",
                "description": "Agreement explicitly disclaims any obligation to notify in the event of a security incident or data breach.",
                "severity": "critical",
                "evidence_text": found_match.group(1).strip(),
                "char_start": found_match.start(1),
                "char_end": found_match.end(1),
                "risk_explanation": (
                    "Disclaiming security incident notification eliminates operational transparency and severely impairs "
                    "incident containment, regulatory notification compliance, and liability mitigation."
                ),
                "recommendation": "Reject this disclaimer and require written notification within 24–72 hours of any confirmed security incident.",
                "impact_category": "data_privacy_security",
                "context_dependent": False,
                "finding_metadata": {"notification_tier": "disclaimed_obligation", "has_deadline": False}
            })
            return findings

        # Check if contract is an operational cloud hosting, SaaS, or active data processing agreement
        # Unrelated clauses (such as isolated data retention schedules, general confidentiality,
        # or leases with security deposits) must NOT trigger a false positive missing notification obligation.
        is_cloud_or_hosting = bool(re.search(
            r"\b(?:cloud\s+hosting|hosted\s+services?|saas|data\s+hosting|software\s+as\s+a\s+service)\b",
            text,
            re.IGNORECASE
        ))
        has_active_processing = bool(re.search(
            r"\b(?:host|store|process)\s+(?:customer\s+data|personal\s+data|client\s+data|user\s+data)\b",
            text,
            re.IGNORECASE
        ))
        has_security_safeguards = bool(re.search(
            r"\b(?:technical\s+(?:and\s+organizational\s+)?safeguards|security\s+safeguards|data\s+security\s+(?:measures|obligations|standards))\b",
            text,
            re.IGNORECASE
        ))
        is_unrelated_commercial = bool(re.search(
            r"\b(?:security\s+deposit|security\s+interest|pledge\s+of\s+security|collateral)\b",
            text,
            re.IGNORECASE
        ))

        has_data_context = (is_cloud_or_hosting or has_active_processing or has_security_safeguards) and not is_unrelated_commercial

        gdpr_mentioned = bool(re.search(r"\b(?:gdpr|general\s+data\s+protection\s+regulation|data\s+protection\s+act)\b", text, re.IGNORECASE))
        gdpr_context_note = (
            " Under applicable statutory frameworks such as GDPR Article 33(1), a data controller must notify the supervisory authority "
            "within 72 hours where feasible, while a processor must notify the controller without undue delay (Article 33(2)). "
            "However, GDPR does not universally mandate a 72-hour customer notification across all commercial agreements unless applicable. "
        ) if gdpr_mentioned else (
            " While certain regulations like the GDPR require controllers to report breaches to supervisory authorities within 72 hours, "
            "that statutory rule concerns regulatory reporting rather than a universal contractual mandate for all commercial vendors. "
        )

        if not found_match:
            # Tier 1: No notification obligation identified in a data/services contract
            if has_data_context:
                findings.append({
                    "finding_type": "security_incident_notification",
                    "title": "No Security Incident Notification Obligation Identified",
                    "description": "The agreement contains no express contractual obligation to notify in the event of a security incident or data breach.",
                    "severity": "high",
                    "evidence_text": "No security incident notification obligation identified in reviewed provisions",
                    "char_start": None,
                    "char_end": None,
                    "risk_explanation": (
                        "Without an express notification clause, the client may experience unmitigated delays before learning of an incident "
                        f"affecting systems or data.{gdpr_context_note}"
                        "A 24-72 hours notice window serves as a recommended contractual negotiation target for prompt operational visibility."
                    ),
                    "recommendation": "Incorporate a security incident clause requiring written notification within 24-72 hours of confirmation, including root cause and remediation details.",
                    "impact_category": "data_privacy_security",
                    "context_dependent": True,
                    "finding_metadata": {
                        "notification_tier": "no_obligation",
                        "has_deadline": False,
                        "negative_inference": True
                    }
                })
            return findings

        # Check for defined deadline (e.g. 24 hours, 48 hours, 72 hours, 3 business days)
        clause_text = found_match.group(1).strip()
        deadline_m = re.search(
            r"\b(?:within\s+)?(\d+\s+(?:hours?|business\s+days?|days?)|(?:twenty[- ]four|forty[- ]eight|seventy[- ]two)\s+hours?)\b",
            clause_text,
            re.IGNORECASE
        )

        if deadline_m:
            # Tier 3: Obligation present WITH a defined deadline
            deadline_str = deadline_m.group(1)
            findings.append({
                "finding_type": "security_incident_notification",
                "title": "Security Incident Notification With Defined Deadline",
                "description": f"Contract specifies security incident reporting with an express deadline ({deadline_str}).",
                "severity": "low",
                "evidence_text": clause_text,
                "char_start": found_match.start(1),
                "char_end": found_match.end(1),
                "risk_explanation": (
                    f"The agreement establishes an express timeframe ({deadline_str}) for security incident notification, providing defined operational expectations. "
                    "A 24-72 hours timeframe is a standard contractual negotiation target."
                ),
                "recommendation": f"Confirm that internal incident response workflows can adhere to the stipulated {deadline_str} notification requirement.",
                "impact_category": "data_privacy_security",
                "context_dependent": True,
                "finding_metadata": {
                    "notification_tier": "obligation_with_deadline",
                    "has_deadline": True,
                    "deadline": deadline_str
                }
            })
        else:
            # Tier 2: Obligation present WITHOUT a defined deadline
            findings.append({
                "finding_type": "security_incident_notification",
                "title": "Security Incident Notification Without Defined Deadline",
                "description": "Security incident reporting is required, but lacks an express hourly or daily notification deadline.",
                "severity": "medium",
                "evidence_text": clause_text,
                "char_start": found_match.start(1),
                "char_end": found_match.end(1),
                "risk_explanation": (
                    "Subjective standards such as 'promptly', 'without undue delay', or 'as soon as practicable' lack definitive contractual enforcement timelines. "
                    f"{gdpr_context_note}"
                    "A defined 24-72 hours notice window is recommended as a practical contractual negotiation target rather than a statutory requirement."
                ),
                "recommendation": "Negotiate a specific timeframe (e.g., within 24-72 hours of confirmed discovery) to establish measurable incident response accountability.",
                "impact_category": "data_privacy_security",
                "context_dependent": True,
                "finding_metadata": {
                    "notification_tier": "obligation_without_deadline",
                    "has_deadline": False
                }
            })

        return findings

    def _normalize_finding(self, finding: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize finding to standard dictionary format"""
        finding_type = finding.get("finding_type", "unknown")
        sev = str(finding.get("severity", "medium")).lower()
        if sev not in ["low", "medium", "high", "critical"]:
            sev = "medium"

        return {
            "finding_type": finding_type,
            "title": finding.get("title") or self._generate_title(finding_type),
            "description": finding.get("description", ""),
            "severity": sev,
            "severity_reason": finding.get("severity_reason"),
            "impact_category": finding.get("impact_category"),
            "context_dependent": bool(finding.get("context_dependent", False)),
            "evidence_text": finding.get("evidence_text") or "",
            "risk_explanation": finding.get("risk_explanation") or "",
            "recommendation": finding.get("recommendation", "")
        }

    def _deduplicate_findings(self, findings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Consolidate duplicate risk findings using RiskConsolidator.
        Merges duplicate detections of the same underlying risk while preserving:
        - Strongest verified evidence and source coordinates
        - Distinct explanations and actionable recommendations
        - Traceable original severities and justification metadata
        """
        return RiskConsolidator.consolidate_findings(findings)

    def audit(
        self,
        text: str,
        use_llm: bool = True,
        contract_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Audit contract for risky clauses with full evidence verification and page mapping.

        Args:
            text: Original document text content
            use_llm: Whether to use LLM (True) or rule-based (False)
            contract_type: Optional pre-classified contract type to focus risk checks

        Returns:
            List of evidence-verified and consolidated findings
        """
        if not contract_type:
            try:
                classifier = ContractClassifier()
                classification = classifier.classify(text, use_llm=use_llm)
                contract_type = classification.contract_type
            except Exception:
                contract_type = "unknown"

        relevant_checks = ContractClassifier.get_relevant_risk_checks(contract_type)

        raw_findings: List[Dict[str, Any]] = []

        if use_llm and self.use_llm:
            try:
                raw_findings = self.audit_with_llm(
                    text,
                    relevant_checks=relevant_checks,
                    contract_type=contract_type
                )
            except Exception as e:
                logger.warning("LLM audit failed, falling back to rule-based audit: %s", str(e))
                raw_findings = self.audit_with_rules(text, relevant_checks=relevant_checks)
        else:
            raw_findings = self.audit_with_rules(text, relevant_checks=relevant_checks)

        # Run Evidence Verification & Page Mapping on every finding
        page_boundaries = EvidenceVerifier.get_page_boundaries(text)
        safeguards = SeverityCalibrator.detect_contract_safeguards(text)
        enriched_findings: List[Dict[str, Any]] = []

        for f in raw_findings:
            ver_res = EvidenceVerifier.verify_finding(text, f, page_boundaries)

            enriched = {
                "finding_type": f.get("finding_type", "unknown"),
                "title": f.get("title") or self._generate_title(f.get("finding_type", "unknown")),
                "description": f.get("description", ""),
                "severity": f.get("severity", "medium").lower(),
                "severity_reason": f.get("severity_reason"),
                "impact_category": f.get("impact_category"),
                "context_dependent": bool(f.get("context_dependent", False)),
                "evidence_text": ver_res.evidence_text,
                "page": ver_res.page_number,
                "page_number": ver_res.page_number,
                "char_start": ver_res.char_start,
                "char_end": ver_res.char_end,
                "recommendation": f.get("recommendation", ""),
                "risk_explanation": f.get("risk_explanation") or f.get("description", ""),
                "evidence_verified": ver_res.verified,
                "evidence_match_type": ver_res.match_type,
                "confidence": ver_res.confidence,
                "evidence_confidence": ver_res.confidence,
                "review_required": ver_res.review_required,
                "review_reason": ver_res.review_reason,
                "finding_metadata": {
                    **ver_res.metadata,
                    **(f.get("finding_metadata") or {})
                }
            }

            # Run Severity Calibration with context awareness
            calibrated = SeverityCalibrator.calibrate_finding(
                enriched,
                contract_text=text,
                contract_safeguards=safeguards
            )
            enriched_findings.append(calibrated)

        # Run Cross-Clause Risk Analysis
        cross_clause_findings: List[Dict[str, Any]] = []
        try:
            clauses = ClauseExtractor.extract_clauses(text)
            if len(clauses) >= 2:
                cross_analyzer = CrossClauseAnalyzer()
                cross_clause_findings = cross_analyzer.analyze_cross_clauses(
                    text=text,
                    clauses=clauses,
                    use_llm=use_llm
                )
        except Exception as e:
            logger.warning("Cross-clause analysis failed: %s", str(e))
            cross_clause_findings = []

        all_findings = enriched_findings + cross_clause_findings

        # Deduplicate to prevent score inflation
        return self._deduplicate_findings(all_findings)

    def calculate_risk_score(self, findings: List[Dict[str, Any]]) -> float:
        """
        Calculate an explainable, confidence-weighted risk score from 0.0 to 100.0.

        Scoring Methodology:
        1. Duplicate Consolidation: Findings of the same underlying risk and overlapping evidence
           are consolidated before scoring via RiskConsolidator so duplicate detections never
           stack or inflate the risk score.
        2. Base Severity Impact:
           - Critical: 40 points
           - High: 25 points
           - Medium: 12 points
           - Low: 5 points
        3. Confidence & Verification Weighting:
           - Verified finding: Multiplier = (0.60 + 0.40 * confidence). High-confidence
             verified evidence contributes ~85-100% of base severity.
           - Unverified finding: Multiplier = (0.25 * confidence). Unconfirmed findings
             are down-weighted to ~7-10% of base impact to prevent false score spikes.
        4. Diminishing-Returns Aggregation (Asymptotic Curve):
           Multiple distinct risks combine using independent probability accumulation:
             Risk Score = 100 * (1 - Product(1 - Impact_i / 100))
           This ensures multiple risks logically combine toward 100 without instant
           single-finding saturation or arbitrary linear caps.

        Args:
            findings: List of audit findings

        Returns:
            Risk score float rounded to 1 decimal place (0.0 to 100.0)
        """
        if not findings:
            return 0.0

        deduped = self._deduplicate_findings(findings)
        if not deduped:
            return 0.0

        prob_no_risk = 1.0

        for f in deduped:
            sev = str(f.get("severity", "low")).lower()
            base_impact = self.SEVERITY_WEIGHTS.get(sev, 5.0)

            confidence = float(f.get("confidence") if f.get("confidence") is not None else 0.5)
            verified = bool(f.get("evidence_verified", False))

            # Weight by verification and confidence
            if verified:
                multiplier = 0.60 + (0.40 * confidence)
            else:
                multiplier = 0.25 * confidence

            impact = base_impact * multiplier
            prob_no_risk *= (1.0 - (impact / 100.0))

        final_score = round(min(100.0, 100.0 * (1.0 - prob_no_risk)), 1)
        return final_score
