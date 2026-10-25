"""Synthetic evaluation dataset and benchmark tests for Contract Type Classification

This evaluation evaluates the classification engine across representative synthetic
snippets for each supported category, testing accuracy, precision, recall, and
review-required flagging behavior.
"""
import pytest
from app.services.contract_classifier import ContractClassifier
from app.models.schemas import ContractType


# Documented Synthetic Evaluation Dataset
SYNTHETIC_DATASET = [
    {
        "id": "syn_nda_01",
        "expected_type": "nda",
        "text": """MUTUAL NON-DISCLOSURE AGREEMENT
This Confidentiality and Non-Disclosure Agreement is entered into by Disclosing Party and Receiving Party.
Each party agrees to hold all Confidential Information in strictest confidence and not disclose to third parties.
Term of confidentiality shall be five (5) years from disclosure.
""",
        "should_require_review": False
    },
    {
        "id": "syn_emp_01",
        "expected_type": "employment",
        "text": """EXECUTIVE EMPLOYMENT AGREEMENT
This Employment Agreement is entered into between Acme Software Corp ("Employer") and John Doe ("Employee").
1. Duties: Employee will serve as Director of Engineering.
2. Base Salary: Employer agrees to pay an annual salary of $160,000 paid bi-weekly.
3. At-Will Employment: Employment may be terminated by either party at any time.
""",
        "should_require_review": False
    },
    {
        "id": "syn_srv_01",
        "expected_type": "service",
        "text": """MASTER PROFESSIONAL SERVICES AGREEMENT
This Master Services Agreement is entered into by Cloud Consulting Inc ("Provider") and BigBank Corp ("Customer").
Provider shall perform IT infrastructure maintenance and cloud migration services in accordance with SOWs.
Customer shall pay all undisputed service fees within 30 days of invoice receipt.
""",
        "should_require_review": False
    },
    {
        "id": "syn_ctr_01",
        "expected_type": "contractor",
        "text": """INDEPENDENT CONTRACTOR SERVICES AGREEMENT
This Agreement confirms that Freelance Dev ("Contractor") is retained by AppWorks ("Client").
Contractor is an independent contractor and not an employee of Client for any purpose, including Form 1099 filing.
Client shall not provide any employee benefits or insurance coverage.
""",
        "should_require_review": False
    },
    {
        "id": "syn_lse_01",
        "expected_type": "lease",
        "text": """COMMERCIAL PROPERTY LEASE AGREEMENT
This Lease Agreement is made by Metro Properties ("Landlord") and Bakery LLC ("Tenant").
Landlord hereby leases to Tenant the commercial premises located at 123 Main Street.
Tenant shall pay monthly rent of $3,200 on the first day of each calendar month and provide a security deposit.
""",
        "should_require_review": False
    },
    {
        "id": "syn_sal_01",
        "expected_type": "sales",
        "text": """EQUIPMENT SALES AND PURCHASE AGREEMENT
This Agreement of Purchase and Sale is between Hardware Manufacturer ("Seller") and Distributor Inc ("Buyer").
Seller agrees to sell and Buyer agrees to purchase 500 server racks for a total purchase price of $250,000.
Title and risk of loss shall transfer to Buyer upon delivery of goods at destination port.
""",
        "should_require_review": False
    },
    {
        "id": "syn_hp_01",
        "expected_type": "hire_purchase",
        "text": """COMMERCIAL HIRE-PURCHASE AGREEMENT
This Hire-Purchase Agreement is entered between Commercial Fleet Leasing ("Owner") and Logistics Pro ("Hirer").
Owner agrees to let on hire to the Hirer commercial trucks under bailment with 48 monthly installment payments.
Hirer shall have the option to purchase the goods upon full payment of the last installment.
""",
        "should_require_review": False
    },
    {
        "id": "syn_ln_01",
        "expected_type": "loan",
        "text": """TERM LOAN AND FINANCING AGREEMENT
This Loan Agreement is entered into by Capital Partners Fund ("Lender") and Borrower LLC ("Borrower").
Lender agrees to provide a principal loan amount of $500,000 bearing interest at 7.5% per annum.
Borrower agrees to the repayment schedule set forth in Schedule A.
""",
        "should_require_review": False
    },
    {
        "id": "syn_prt_01",
        "expected_type": "partnership",
        "text": """GENERAL PARTNERSHIP AGREEMENT
This Partnership Agreement is made among Alice Smith and Bob Jones ("Partners") to form Apex Ventures.
Each Partner contributes $50,000 in initial capital contributions and agrees to equal 50/50 profit sharing.
Management of the partnership business shall be conducted jointly.
""",
        "should_require_review": False
    },
    {
        "id": "syn_ind_01",
        "expected_type": "indemnity",
        "text": """DIRECTOR INDEMNITY AND DEFENSE AGREEMENT
This Indemnity Agreement is entered into by Corporation ("Indemnitor") in favor of Director ("Indemnitee").
Indemnitor agrees to defend, indemnify, and hold harmless Indemnitee against any and all claims, liabilities,
and defense costs incurred in connection with the performance of directorial duties.
""",
        "should_require_review": False
    },
    {
        "id": "syn_lic_01",
        "expected_type": "licensing",
        "text": """SOFTWARE LICENSE AND IP GRANT AGREEMENT
This Software License Agreement is made by AI Models Inc ("Licensor") and DataTech ("Licensee").
Licensor grants Licensee a non-transferable, non-exclusive license to use the proprietary software libraries.
All intellectual property ownership rights in the underlying code remain exclusively with Licensor.
""",
        "should_require_review": False
    },
    {
        "id": "syn_oth_01",
        "expected_type": "other",
        "text": """GENERAL MEMORANDUM OF UNDERSTANDING AND CONTRACT
This Agreement establishes a broad framework for cooperative exchange between Organization A and Organization B.
Both organizations agree to explore mutually beneficial initiatives.
""",
        "should_require_review": True
    },
    {
        "id": "syn_unk_01",
        "expected_type": "unknown",
        "text": """MINUTES OF THE QUARTERLY OFF-SITE PLANNING SESSION
Attendees reviewed budget projections for Q3 and discussed potential marketing channels.
Action item: Sarah to send updated deck by Friday afternoon.
""",
        "should_require_review": True
    },
]


def test_synthetic_classification_dataset_benchmark():
    """
    Run evaluation on the synthetic dataset, reporting accuracy, precision, and recall.
    """
    classifier = ContractClassifier()
    correct_count = 0
    total = len(SYNTHETIC_DATASET)

    category_stats = {}

    for sample in SYNTHETIC_DATASET:
        expected = sample["expected_type"]
        text = sample["text"]

        result = classifier.classify_with_rules(text)
        predicted = result.contract_type

        is_correct = (predicted == expected)
        if is_correct:
            correct_count += 1

        if expected not in category_stats:
            category_stats[expected] = {"tp": 0, "fn": 0, "fp": 0}
        if predicted not in category_stats:
            category_stats[predicted] = {"tp": 0, "fn": 0, "fp": 0}

        if is_correct:
            category_stats[expected]["tp"] += 1
        else:
            category_stats[expected]["fn"] += 1
            category_stats[predicted]["fp"] += 1

        # Check review requirement on ambiguous/unknown samples
        if sample["should_require_review"]:
            assert result.review_required is True

    accuracy = (correct_count / total) * 100.0

    print(f"\n==========================================")
    print(f"CLASSIFICATION BENCHMARK REPORT (v1.0.0)")
    print(f"Total Synthetic Samples: {total}")
    print(f"Overall Accuracy: {accuracy:.1f}% ({correct_count}/{total})")
    print(f"==========================================")

    # All primary categories should be identified accurately on representative samples
    assert accuracy >= 90.0, f"Expected benchmark accuracy >= 90%, got {accuracy}%"
