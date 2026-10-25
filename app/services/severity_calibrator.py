"""
Severity Calibration Engine for ContractRisk AI.

Provides consistent, explainable, and context-aware risk severity assessments
(low, medium, high, critical) decoupled from evidence verification confidence.
"""
import re
import logging
from typing import Dict, Any, Optional, Tuple, List

logger = logging.getLogger(__name__)


class ImpactCategory:
    FINANCIAL_EXPOSURE = "financial_exposure"
    OPERATIONAL_DISRUPTION = "operational_disruption"
    DATA_PRIVACY_SECURITY = "data_privacy_security"
    COMPLIANCE_GOVERNANCE = "compliance_governance"
    RESTRICTIVE_COVENANTS = "restrictive_covenants"
    COMMERCIAL_TERMS = "commercial_terms"


class SeverityLevelName:
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SeverityCalibrator:
    """
    Evaluates contractual risks against objective legal/operational impact criteria:
    - Potential financial exposure (unlimited damages, broad indemnities, uncapped penalties)
    - Operational disruption (abrupt termination, unilateral modifications, service cessation)
    - Data privacy & security impact (indefinite PII retention, absent breach notification)
    - Duration and reversibility (involuntary auto-renewal lock-in, perpetual IP assignment)
    - Scope of obligations (unilateral vs mutual, broad vs narrow)
    - Contractual safeguards elsewhere in the agreement (liability caps, carve-outs, cure periods)
    - Direct legal risk vs context-dependent commercial preference
    """

    SEVERITY_ORDER = {
        SeverityLevelName.LOW: 0,
        SeverityLevelName.MEDIUM: 1,
        SeverityLevelName.HIGH: 2,
        SeverityLevelName.CRITICAL: 3,
    }

    STANDARD_JURISDICTIONS = {
        "delaware", "new york", "california", "england", "wales", "united kingdom",
        "london", "illinois", "texas", "massachusetts", "singapore", "ontario",
        "india", "mumbai", "delhi", "new delhi", "bengaluru", "bangalore", "karnataka", "maharashtra"
    }

    # Default category mapping by finding type
    TYPE_TO_CATEGORY = {
        "unlimited_liability": ImpactCategory.FINANCIAL_EXPOSURE,
        "broad_indemnity": ImpactCategory.FINANCIAL_EXPOSURE,
        "automatic_price_increase": ImpactCategory.FINANCIAL_EXPOSURE,
        "unilateral_termination": ImpactCategory.OPERATIONAL_DISRUPTION,
        "convenience_termination": ImpactCategory.OPERATIONAL_DISRUPTION,
        "force_majeure_imbalance": ImpactCategory.OPERATIONAL_DISRUPTION,
        "auto_renewal_short_notice": ImpactCategory.COMMERCIAL_TERMS,
        "unfavorable_jurisdiction": ImpactCategory.COMPLIANCE_GOVERNANCE,
        "governing_law_disadvantage": ImpactCategory.COMPLIANCE_GOVERNANCE,
        "data_retention_risk": ImpactCategory.DATA_PRIVACY_SECURITY,
        "security_incident_notification": ImpactCategory.DATA_PRIVACY_SECURITY,
        "ip_transfer": ImpactCategory.RESTRICTIVE_COVENANTS,
        "non_compete_overreach": ImpactCategory.RESTRICTIVE_COVENANTS,
    }

    @classmethod
    def detect_contract_safeguards(cls, text: str) -> Dict[str, Any]:
        """
        Scan full contract text for overarching protective provisions, caps, and remedies.
        """
        if not text:
            return {
                "has_liability_cap": False,
                "cap_amount_mentioned": False,
                "has_cure_period": False,
                "has_mutual_remedies": False,
                "has_standard_carveouts": False
            }

        # 1. Liability cap detection (e.g. aggregate liability shall not exceed fees paid / $amount)
        cap_patterns = [
            r"(?:aggregate|total|cumulative)\s+liability.{0,80}?(?:shall\s+not\s+exceed|limited\s+to|capped\s+at)",
            r"in\s+no\s+event\s+shall.{0,80}?liability.{0,50}?(?:exceed|surpass)",
            r"liability.{0,60}?(?:limited\s+to|capped\s+at).{0,60}?(?:\$|usd|eur|fees\s+paid|amounts\s+paid)",
            r"limitation\s+of\s+liability\s+clause"
        ]
        has_liability_cap = any(re.search(p, text, re.IGNORECASE | re.DOTALL) for p in cap_patterns)

        # 2. Specific dollar/fee cap mentioned
        cap_amount_mentioned = bool(re.search(
            r"liability.{0,100}?(?:\$|usd|eur)\s*[\d,]+|fees\s+paid\s+(?:in|during)\s+the\s+(?:prior|preceding)\s+\d+\s+months",
            text,
            re.IGNORECASE | re.DOTALL
        ))

        # 3. Cure period detection
        cure_patterns = [
            r"\b(?:\d+|thirty|fifteen|ten)\s+days?(?:'?\s+)?(?:written\s+)?notice\s+and\s+(?:opportunity\s+to\s+cure|cure\s+period)",
            r"promptly\s+cure.{0,50}?\d+\s+days",
            r"opportunity\s+to\s+cure\s+such\s+breach"
        ]
        has_cure_period = any(re.search(p, text, re.IGNORECASE | re.DOTALL) for p in cure_patterns)

        # 4. Standard carve-outs from liability limitation (fraud, gross negligence, confidentiality)
        carveout_patterns = [
            r"except\s+(?:for|in\s+case\s+of|with\s+respect\s+to).{0,60}?(?:gross\s+negligence|willful\s+misconduct|breach\s+of\s+confidentiality)",
            r"shall\s+not\s+apply\s+to.{0,60}?(?:gross\s+negligence|willful\s+misconduct|indemnification)"
        ]
        has_standard_carveouts = any(re.search(p, text, re.IGNORECASE | re.DOTALL) for p in carveout_patterns)

        return {
            "has_liability_cap": has_liability_cap or cap_amount_mentioned,
            "cap_amount_mentioned": cap_amount_mentioned,
            "has_cure_period": has_cure_period,
            "has_mutual_remedies": bool(re.search(r"either\s+party\s+may|mutually\s+agreed", text, re.IGNORECASE)),
            "has_standard_carveouts": has_standard_carveouts
        }

    @classmethod
    def calibrate_finding(
        cls,
        finding: Dict[str, Any],
        contract_text: str = "",
        contract_safeguards: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Calibrate finding severity based on objective criteria, surrounding contract text,
        and overarching safeguards. Preserves evidence confidence independently.

        Returns an enriched dictionary containing:
        - severity: 'low' | 'medium' | 'high' | 'critical'
        - severity_reason: Clear human-readable justification of calibrated severity
        - impact_category: Documented impact category
        - context_dependent: bool
        - review_required: bool
        - review_reason: Optional[str]
        - evidence_confidence: Optional[float]
        """
        result = dict(finding)
        ftype = str(result.get("finding_type", "unknown")).lower()
        title = result.get("title") or ""
        evidence = result.get("evidence_text") or ""
        desc = result.get("description") or ""
        initial_sev = str(result.get("severity", SeverityLevelName.MEDIUM)).lower()

        # Decouple evidence confidence: preserve whatever was measured by EvidenceVerifier
        confidence_val = result.get("confidence")
        if confidence_val is not None:
            result["evidence_confidence"] = float(confidence_val)
        else:
            result["evidence_confidence"] = None

        if contract_safeguards is None:
            contract_safeguards = cls.detect_contract_safeguards(contract_text)

        # Determine Impact Category
        impact_category = cls.TYPE_TO_CATEGORY.get(ftype)
        if not impact_category:
            if any(k in ftype for k in ["liability", "indemnity", "price", "fee", "damage"]):
                impact_category = ImpactCategory.FINANCIAL_EXPOSURE
            elif any(k in ftype for k in ["terminat", "disrupt", "suspension"]):
                impact_category = ImpactCategory.OPERATIONAL_DISRUPTION
            elif any(k in ftype for k in ["data", "privacy", "security", "retention", "breach"]):
                impact_category = ImpactCategory.DATA_PRIVACY_SECURITY
            elif any(k in ftype for k in ["jurisdiction", "governing", "law", "dispute", "audit"]):
                impact_category = ImpactCategory.COMPLIANCE_GOVERNANCE
            elif any(k in ftype for k in ["non_compete", "ip_", "patent", "confidential"]):
                impact_category = ImpactCategory.RESTRICTIVE_COVENANTS
            else:
                impact_category = ImpactCategory.COMMERCIAL_TERMS

        result["impact_category"] = impact_category

        # Default context flag and review flag
        context_dependent = bool(result.get("context_dependent", False))
        review_required = bool(result.get("review_required", False))
        review_reason = result.get("review_reason")

        calibrated_sev = initial_sev
        severity_reason = ""

        # Check for ambiguity in clause text
        is_ambiguous = cls._check_ambiguity(evidence)
        if is_ambiguous:
            review_required = True
            context_dependent = True
            if not review_reason:
                review_reason = "Clause text contains discretionary or contradictory terms requiring human legal review."

        # Scenario-specific Calibration Rules
        if ftype == "auto_renewal_short_notice":
            calibrated_sev, severity_reason, context_dependent = cls._calibrate_auto_renewal(
                evidence, contract_safeguards
            )

        elif ftype in ("unilateral_termination", "convenience_termination"):
            calibrated_sev, severity_reason, context_dependent, review_req = cls._calibrate_termination(
                evidence, contract_safeguards
            )
            if review_req:
                review_required = True

        elif ftype in ("unfavorable_jurisdiction", "governing_law_disadvantage"):
            calibrated_sev, severity_reason, context_dependent = cls._calibrate_governing_law(
                evidence
            )

        elif ftype == "broad_indemnity":
            calibrated_sev, severity_reason, context_dependent = cls._calibrate_indemnity(
                evidence, contract_safeguards, contract_text=contract_text, finding=result
            )

        elif ftype == "unlimited_liability":
            calibrated_sev, severity_reason, context_dependent = cls._calibrate_unlimited_liability(
                evidence, contract_safeguards
            )

        elif ftype == "data_retention_risk":
            calibrated_sev, severity_reason, context_dependent = cls._calibrate_data_retention(
                evidence
            )

        elif ftype == "security_incident_notification":
            calibrated_sev, severity_reason, context_dependent = cls._calibrate_security_incident(
                evidence
            )

        elif ftype == "automatic_price_increase":
            calibrated_sev, severity_reason, context_dependent = cls._calibrate_price_increase(
                evidence, contract_safeguards
            )

        else:
            # Fallback general calibration
            if initial_sev == SeverityLevelName.CRITICAL and not cls._is_truly_critical_text(evidence):
                # Avoid assigning critical merely for words like sole discretion or indefinite
                calibrated_sev = SeverityLevelName.HIGH
                severity_reason = (
                    f"Assigned '{calibrated_sev}' based on potential operational/financial impact; "
                    "reserved 'critical' for unmitigated catastrophic exposures."
                )
            else:
                calibrated_sev = initial_sev
                severity_reason = (
                    f"Calibrated severity '{calibrated_sev}' reflecting potential impact in category "
                    f"'{impact_category}'."
                )

        # If clause was ambiguous, ensure reason reflects that
        if is_ambiguous and "ambiguous" not in severity_reason.lower():
            severity_reason += " Marked for human review due to ambiguous contractual phrasing."

        result["severity"] = calibrated_sev
        result["severity_reason"] = severity_reason
        result["context_dependent"] = context_dependent
        result["review_required"] = review_required
        if review_reason:
            result["review_reason"] = review_reason

        # Also store calibration details in finding_metadata for complete audit traceability
        meta = dict(result.get("finding_metadata") or {})
        meta["severity_calibrated"] = True
        meta["initial_severity"] = initial_sev
        meta["calibrated_severity"] = calibrated_sev
        meta["severity_reason"] = severity_reason
        meta["impact_category"] = impact_category
        meta["context_dependent"] = context_dependent
        result["finding_metadata"] = meta

        return result

    @classmethod
    def _check_ambiguity(cls, text: str) -> bool:
        """
        Detect whether a clause contains inherently contradictory or discretionary language.
        """
        if not text:
            return False
        ambiguity_indicators = [
            r"sole\s+discretion.{0,60}?good\s+faith",
            r"subject\s+to\s+mutual\s+agreement.{0,60}?unless\s+otherwise\s+determined",
            r"commercially\s+reasonable.{0,60}?sole\s+judgment",
            r"as\s+may\s+be\s+agreed\s+from\s+time\s+to\s+time",
            r"may\s+or\s+may\s+not",
            r"without\s+liability.{0,60}?subject\s+to\s+applicable\s+statute"
        ]
        return any(re.search(p, text, re.IGNORECASE | re.DOTALL) for p in ambiguity_indicators)

    @classmethod
    def _is_truly_critical_text(cls, text: str) -> bool:
        """
        Check if text warrants critical severity (catastrophic financial exposure or complete loss of rights).
        """
        lower = text.lower()
        critical_markers = [
            "unlimited liability for all damages",
            "no limit on liability whatsoever",
            "strictly uncapped liability",
            "indemnify and hold harmless against any and all claims without limitation or cap"
        ]
        return any(m in lower for m in critical_markers)

    @classmethod
    def _calibrate_auto_renewal(
        cls,
        evidence: str,
        safeguards: Dict[str, Any]
    ) -> Tuple[str, str, bool]:
        """
        Auto-renewal severity depends strictly on the notice window length and reversibility:
        - Notice <= 10 days: High (imminent deadline, high risk of involuntary multi-year lock-in).
        - Notice 11-29 days: Medium (compressed window, moderate operational risk).
        - Notice >= 30 days: Low / Medium with context_dependent = True (standard commercial window).
        """
        days_match = re.search(r"(\d+)\s+days?", evidence, re.IGNORECASE)
        days = int(days_match.group(1)) if days_match else None

        if days is not None:
            if days <= 10:
                return (
                    SeverityLevelName.HIGH,
                    f"Notice period of only {days} days provides an unreasonably short window to evaluate renewal, "
                    "creating a high probability of inadvertent contractual lock-in.",
                    False
                )
            elif days < 30:
                return (
                    SeverityLevelName.MEDIUM,
                    f"Notice period of {days} days is narrower than the standard 30-60 day threshold, "
                    "requiring proactive calendar tracking to avoid unintended auto-renewal.",
                    True
                )
            else:
                return (
                    SeverityLevelName.LOW,
                    f"Notice period of {days} days provides adequate commercial lead time to terminate or renegotiate.",
                    True
                )

        return (
            SeverityLevelName.MEDIUM,
            "Auto-renewal notice period duration is unspecified or ambiguous in cited text, "
            "presenting moderate operational renewal uncertainty.",
            True
        )

    @classmethod
    def _calibrate_termination(
        cls,
        evidence: str,
        safeguards: Dict[str, Any]
    ) -> Tuple[str, str, bool, bool]:
        """
        Convenience / Unilateral termination notice duration:
        - Immediate / <= 7 days: High (severe disruption, immediate service or revenue loss).
        - 8 to 30 days: Medium (moderate disruption with limited transition planning).
        - >= 60 days: Low (sufficient commercial transition period).
        """
        days_match = re.search(r"(\d+)\s+days?", evidence, re.IGNORECASE)
        days = int(days_match.group(1)) if days_match else None

        is_immediate = bool(re.search(
            r"at\s+any\s+time\s+without\s+(?:prior\s+)?notice|immediately\s+upon\s+(?:written\s+)?notice",
            evidence,
            re.IGNORECASE
        ))

        has_cure = safeguards.get("has_cure_period", False) or bool(re.search(r"cure", evidence, re.IGNORECASE))

        if is_immediate or (days is not None and days <= 7):
            return (
                SeverityLevelName.HIGH,
                f"Termination for convenience permitted on {'immediate' if is_immediate else f'{days} days'} notice, "
                "posing severe operational disruption and investment stranded risk.",
                False,
                False
            )
        elif days is not None and days <= 30:
            return (
                SeverityLevelName.MEDIUM,
                f"Termination for convenience notice of {days} days allows limited transition planning, "
                "posing moderate operational risk.",
                True,
                False
            )
        elif days is not None and days >= 60:
            return (
                SeverityLevelName.LOW,
                f"Termination for convenience provides {days} days advance notice, "
                "aligning with standard commercial transition windows.",
                True,
                False
            )

        # Ambiguous termination
        return (
            SeverityLevelName.MEDIUM,
            "Unilateral termination right identified without explicit transition safeguards or notice timeframe.",
            True,
            True
        )

    @classmethod
    def _calibrate_governing_law(
        cls,
        evidence: str
    ) -> Tuple[str, str, bool]:
        """
        Governing law is NOT an inherent contractual risk merely because it names a jurisdiction.
        Indian law, Delaware, UK, California, Singapore, New York, etc. are established commercial frameworks.
        Flag a disadvantage only when supported by context (expressly inconvenient/one-sided or foreign offshore forum).
        When user's role or preferred jurisdiction is unknown, label 'Context-dependent' and explain missing information.
        """
        lower = evidence.lower()
        is_one_sided = bool(re.search(r"\b(?:only\s+party|exclusive\s+right\s+to\s+bring|unilateral)\b", lower))
        is_offshore = any(x in lower for x in ["cayman", "bermuda", "bvi", "british virgin islands", "panama", "seychelles"])

        if is_one_sided or is_offshore:
            return (
                SeverityLevelName.MEDIUM,
                "Governing law / forum selection establishes an inconvenient, remote offshore, or unilateral forum "
                "that may impose substantial cross-border litigation expense.",
                True
            )

        # Standard commercial jurisdiction (India, Delaware, UK, California, etc.)
        return (
            SeverityLevelName.LOW,
            "Governing law specifies a standard, well-established commercial jurisdiction. "
            "Whether this presents a disadvantage depends on the client's domicile, physical presence, "
            "and dispute resolution capabilities. Missing context: user's preferred jurisdiction and operational domicile.",
            True
        )

    @classmethod
    def _calibrate_indemnity(
        cls,
        evidence: str,
        safeguards: Dict[str, Any],
        contract_text: str = "",
        finding: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, str, bool]:
        """
        Broad indemnification obligations evaluated with evidence-based scope:
        - If contract has an overall liability cap: Mitigated to Medium.
        - If indemnity is expressly excluded from liability caps: Critical.
        - If no applicable cap is identified in the reviewed provisions: High.
        Risk depends on which party the user represents when that role is unknown.
        """
        finding_meta = finding.get("finding_metadata", {}) if finding else {}
        is_metadata_uncapped = finding_meta.get("is_expressly_uncapped", False)

        has_carveout_in_text = bool(re.search(
            r"(?:indemnif\w*|obligations?\s+under\s+section\s+\d+).{0,120}?(?:shall\s+not\s+be\s+subject\s+to|not\s+subject\s+to|excluded\s+from|carved\s+out|without\s+(?:any\s+)?(?:limit|cap))",
            contract_text,
            re.IGNORECASE
        )) or bool(re.search(
            r"(?:liability\s+cap|limitation\s+of\s+liability|aggregate\s+liability).{0,120}?(?:shall\s+not\s+apply\s+to|does\s+not\s+apply\s+to|excluding|except\s+(?:for)?).{0,80}?indemnif",
            contract_text,
            re.IGNORECASE
        ))

        is_expressly_uncapped = (
            is_metadata_uncapped
            or has_carveout_in_text
            or bool(re.search(
                r"without\s+(?:any\s+)?(?:limit|limitation|cap)|notwithstanding\s+any\s+(?:other\s+)?provision|shall\s+not\s+be\s+subject\s+to\s+any\s+liability\s+(?:cap|limit)",
                evidence,
                re.IGNORECASE
            ))
        )

        has_cap = safeguards.get("has_liability_cap", False) and not is_expressly_uncapped

        if is_expressly_uncapped:
            return (
                SeverityLevelName.CRITICAL,
                "Overly broad indemnification obligation is expressly uncapped and excluded from liability limits in the reviewed text, "
                "exposing the indemnifying party to uncapped third-party claims and defense costs.",
                False
            )
        elif has_cap:
            return (
                SeverityLevelName.MEDIUM,
                "Broad indemnification obligation identified; general liability cap identified in the reviewed provisions "
                "may bound overall financial exposure unless indemnification is carved out. Risk depends on which party the user represents.",
                True
            )
        else:
            return (
                SeverityLevelName.HIGH,
                "Broad indemnification clause with no applicable cap identified in the reviewed provisions. "
                "Potential financial exposure depends on which party the user represents.",
                True
            )

    @classmethod
    def _calibrate_unlimited_liability(
        cls,
        evidence: str,
        safeguards: Dict[str, Any]
    ) -> Tuple[str, str, bool]:
        """
        Unlimited liability clauses:
        - Do not blindly assign Critical for words like 'unlimited' if the clause is merely an exclusion
        - to a cap (e.g. standard carve-outs for confidentiality, gross negligence, or willful misconduct).
        - Pure unmitigated unlimited direct liability with no cap anywhere: Critical.
        - Unlimited liability with contractual cap or standard exclusions: High or Medium.
        """
        lower = evidence.lower()

        # Check if this is a standard carve-out from a liability limitation
        is_carveout = bool(re.search(
            r"(?:shall\s+not\s+apply\s+to|except\s+for|exclusion).{0,80}?(?:confidential|gross\s+negligence|willful|fraud|indemnif)",
            evidence,
            re.IGNORECASE | re.DOTALL
        )) or "gross negligence" in lower or "confidentiality" in lower

        has_cap = safeguards.get("has_liability_cap", False)

        if is_carveout and has_cap:
            return (
                SeverityLevelName.MEDIUM,
                "Clause specifies customary exclusions (e.g., gross negligence or confidentiality) from an otherwise "
                "capped liability framework, rather than open-ended unlimited direct liability.",
                True
            )
        elif is_carveout and not has_cap:
            return (
                SeverityLevelName.HIGH,
                "Clause lists exclusions from liability limitation, but contract lacks a clear overall dollar cap "
                "for ordinary direct damages.",
                False
            )
        elif has_cap:
            return (
                SeverityLevelName.HIGH,
                "Liability clause contains aggressive exposure terms, but overall agreement provides a liability cap "
                "limiting total cumulative recovery.",
                False
            )
        else:
            return (
                SeverityLevelName.CRITICAL,
                "Contract exposes the party to unlimited direct liability without an aggregate dollar cap or safeguard, "
                "creating catastrophic financial exposure.",
                False
            )

    @classmethod
    def _calibrate_data_retention(
        cls,
        evidence: str
    ) -> Tuple[str, str, bool]:
        """
        Data retention:
        - Indefinite retention of personal data: High severity (data privacy & security category).
        - Indefinite retention of general telemetry or business records: Medium severity.
        - Standard statutory retention: Low severity, context-dependent.
        """
        lower = evidence.lower()
        is_pii = bool(re.search(r"personal\s+data|pii|customer\s+data|user\s+data", lower))
        is_indefinite = bool(re.search(r"indefinite|perpetual|forever|without\s+time\s+limit", lower))

        if is_indefinite and is_pii:
            return (
                SeverityLevelName.HIGH,
                "Clause permits indefinite retention of personal data, violating privacy minimization principles "
                "(e.g., GDPR Article 5(1)(e)) and exposing the company to regulatory sanctions.",
                False
            )
        elif is_indefinite:
            return (
                SeverityLevelName.MEDIUM,
                "Clause allows indefinite retention of contract or business data without a defined disposal timeline.",
                True
            )
        else:
            return (
                SeverityLevelName.LOW,
                "Data retention terms are specified with bounded retention schedules.",
                True
            )

    @classmethod
    def _calibrate_security_incident(
        cls,
        evidence: str
    ) -> Tuple[str, str, bool]:
        """
        Security incident notification calibrated across 3 tiers:
        - Defined deadline (24-72h, days): Low severity, context-dependent.
        - Obligation without defined deadline: High/Medium severity, context-dependent.
        - Absent or disclaimed obligation: High or Critical severity.
        Explains that 24-72 hours is a recommended contractual negotiation target, not a universal statutory rule.
        """
        lower = evidence.lower()
        has_defined_hours = bool(re.search(r"(?:24|48|72)\s+hours?|\b\d+\s+(?:days?|business\s+days?)\b", lower))
        is_disclaimed = "no obligation to notify" in lower
        is_absent = "no security incident" in lower or "not identified" in lower or not evidence

        if is_disclaimed:
            return (
                SeverityLevelName.CRITICAL,
                "Clause expressly disclaims security incident notification obligations, eliminating incident visibility.",
                False
            )
        elif has_defined_hours:
            return (
                SeverityLevelName.LOW,
                "Security incident notification provides an express, defined reporting deadline (e.g. 24–72 hours), "
                "establishing measurable operational expectations.",
                True
            )
        elif is_absent:
            return (
                SeverityLevelName.HIGH,
                "Absence of an express security incident notification obligation creates operational risk. "
                "A 24–72 hour notice window is a recommended contractual negotiation target for prompt operational visibility.",
                True
            )
        else:
            # Obligation exists but lacks a specific deadline
            return (
                SeverityLevelName.MEDIUM,
                "Security incident notification obligation exists but lacks a defined contractual deadline (such as 24–72 hours), "
                "leaving response timing subjective. A 24–72 hour notice window is recommended for operational certainty.",
                True
            )

    @classmethod
    def _calibrate_price_increase(
        cls,
        evidence: str,
        safeguards: Dict[str, Any]
    ) -> Tuple[str, str, bool]:
        """
        Automatic price increases:
        - Uncapped automatic increase: Medium.
        - Capped (e.g. <= 5% or CPI): Low.
        """
        has_cap = bool(re.search(r"(?:not\s+(?:to\s+)?exceed|maximum|cap|cpi).{0,50}?\d+%", evidence, re.IGNORECASE))
        if has_cap:
            return (
                SeverityLevelName.LOW,
                "Automatic price increase is subject to an express percentage cap or consumer price index (CPI) limit.",
                True
            )
        return (
            SeverityLevelName.MEDIUM,
            "Automatic price increase without a contractually defined cap or renegotiation right.",
            False
        )
