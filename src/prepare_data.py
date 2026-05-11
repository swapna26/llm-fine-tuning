"""
Prepare Training Data
======================
Generates procurement domain Q&A pairs in the chat format
that mlx-lm expects for LoRA fine-tuning.

Format (JSONL with "messages" key):
  {"messages": [
    {"role": "system", "content": "You are a procurement expert."},
    {"role": "user", "content": "What is procurement?"},
    {"role": "assistant", "content": "Procurement is the process of..."}
  ]}

Usage:
  uv run python -m src.prepare_data

Output:
  data/train.jsonl  (80%)
  data/valid.jsonl  (10%)
  data/test.jsonl   (10%)
"""

import json
import random
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a procurement domain expert with deep knowledge of "
    "procurement policies, approval processes, supplier management, "
    "contract lifecycle, and public sector procurement regulations."
)

# Procurement Q&A pairs — domain-specific training data
QA_PAIRS = [
    {
        "question": "What is procurement?",
        "answer": "Procurement is the process of acquiring goods, services, or works from external sources. It involves identifying needs, selecting suppliers, negotiating contracts, and managing the purchasing lifecycle to ensure organizations obtain the best value while meeting quality and compliance requirements."
    },
    {
        "question": "What are the main stages of the procurement lifecycle?",
        "answer": "The procurement lifecycle consists of six main stages: 1) Need identification and requirement definition, 2) Supplier research and market analysis, 3) Solicitation through RFP/RFQ/ITB, 4) Evaluation and supplier selection, 5) Contract negotiation and award, 6) Contract management and performance monitoring."
    },
    {
        "question": "What is the difference between RFP, RFQ, and RFI?",
        "answer": "RFP (Request for Proposal) asks suppliers to propose a solution including methodology and pricing for complex requirements. RFQ (Request for Quotation) requests specific pricing for well-defined goods or services. RFI (Request for Information) gathers general information about supplier capabilities without commitment to purchase."
    },
    {
        "question": "What is a procurement approval matrix?",
        "answer": "A procurement approval matrix defines the authority levels required to approve purchases based on their value. It specifies who can authorize spending at different thresholds. For example, a department head may approve up to $10,000, a director up to $50,000, and a VP up to $250,000. Purchases above certain thresholds typically require board or committee approval."
    },
    {
        "question": "What is sole source procurement?",
        "answer": "Sole source procurement is when an organization purchases from a single supplier without competitive bidding. It is justified when only one supplier can meet the requirement, such as proprietary technology, patent restrictions, or emergency situations. Sole source requires documented justification and higher-level approval due to the absence of price competition."
    },
    {
        "question": "What is vendor management?",
        "answer": "Vendor management is the process of overseeing and managing relationships with third-party suppliers. It includes vendor selection, onboarding, performance monitoring through KPIs and SLAs, risk assessment, contract compliance, and periodic reviews. Effective vendor management ensures suppliers deliver quality goods and services on time and within budget."
    },
    {
        "question": "What is a purchase order?",
        "answer": "A purchase order (PO) is a formal document issued by a buyer to a supplier authorizing a purchase. It specifies the items, quantities, agreed prices, delivery dates, and payment terms. Once accepted by the supplier, it becomes a legally binding contract. POs provide audit trails and help organizations track spending and commitments."
    },
    {
        "question": "What is the difference between direct and indirect procurement?",
        "answer": "Direct procurement involves purchasing raw materials and goods that are directly used in manufacturing or producing the company's products. Indirect procurement covers goods and services needed for operations but not part of the final product, such as office supplies, IT services, maintenance, and professional services."
    },
    {
        "question": "What are procurement KPIs?",
        "answer": "Key procurement KPIs include: cost savings percentage (actual vs budget), purchase order cycle time, supplier defect rate, contract compliance rate, spend under management, supplier lead time, procurement ROI, maverick spending rate, and supplier diversity percentage. These metrics help measure procurement efficiency and effectiveness."
    },
    {
        "question": "What is e-procurement?",
        "answer": "E-procurement is the use of electronic systems and platforms to automate and streamline the procurement process. It includes online requisitioning, electronic catalogs, automated approval workflows, e-sourcing, e-auctions, and electronic purchase orders. Benefits include reduced processing time, lower administrative costs, better spend visibility, and improved compliance."
    },
    {
        "question": "What is a framework agreement in procurement?",
        "answer": "A framework agreement is a long-term arrangement between a buyer and one or more suppliers that establishes terms and conditions for future purchases. It pre-negotiates pricing, delivery terms, and quality standards without committing to specific quantities. Individual orders are placed as needed under the framework, reducing procurement cycle time for recurring needs."
    },
    {
        "question": "What is procurement fraud and how can it be prevented?",
        "answer": "Procurement fraud includes bid rigging, kickbacks, invoice fraud, phantom vendors, and conflict of interest. Prevention measures include segregation of duties, mandatory competitive bidding above thresholds, vendor verification and due diligence, regular audits, whistleblower programs, rotation of procurement staff, and automated controls in procurement systems."
    },
    {
        "question": "What is sustainable procurement?",
        "answer": "Sustainable procurement integrates environmental, social, and economic considerations into procurement decisions. It involves selecting suppliers with responsible practices, considering lifecycle costs rather than just purchase price, reducing waste and emissions in the supply chain, supporting local businesses, and ensuring fair labor practices. Many governments mandate sustainable procurement criteria."
    },
    {
        "question": "What is contract management in procurement?",
        "answer": "Contract management covers all activities from contract execution through completion. It includes monitoring deliverables, tracking milestones, managing changes and amendments, ensuring compliance with terms and conditions, handling disputes, processing payments, evaluating supplier performance, and documenting lessons learned for future contracts."
    },
    {
        "question": "What is the total cost of ownership in procurement?",
        "answer": "Total Cost of Ownership (TCO) is a financial estimate that includes the purchase price plus all costs associated with acquiring, using, maintaining, and disposing of an asset over its entire lifecycle. TCO components include acquisition cost, installation, training, maintenance, operating costs, downtime costs, and disposal. TCO analysis helps make better procurement decisions beyond the lowest bid price."
    },
    {
        "question": "What is a procurement audit?",
        "answer": "A procurement audit is a systematic examination of procurement activities to verify compliance with policies, procedures, and regulations. It reviews purchasing records, contract files, vendor selection processes, approval workflows, and spending patterns. Audits identify irregularities, inefficiencies, and areas for improvement, and ensure accountability in the use of funds."
    },
    {
        "question": "What is supplier due diligence?",
        "answer": "Supplier due diligence is the process of evaluating potential suppliers before entering a business relationship. It includes financial stability assessment, legal compliance verification, quality certifications review, references and past performance, ESG (Environmental, Social, Governance) practices, cybersecurity posture, and insurance coverage. Due diligence reduces supply chain risks."
    },
    {
        "question": "What is spend analysis in procurement?",
        "answer": "Spend analysis is the process of collecting, categorizing, and analyzing procurement spending data to identify savings opportunities, improve efficiency, and negotiate better contracts. It involves data extraction from various systems, cleansing and classification, and reporting. Key outputs include spend by category, supplier, department, and contract, enabling strategic sourcing decisions."
    },
    {
        "question": "What is a service level agreement in procurement?",
        "answer": "A Service Level Agreement (SLA) is a formal document that defines the expected performance standards between a buyer and supplier. It specifies measurable metrics such as response time, availability, quality levels, and resolution times. SLAs include penalties for non-compliance and bonuses for exceeding targets. They are essential for managing outsourced services and holding suppliers accountable."
    },
    {
        "question": "What is strategic sourcing?",
        "answer": "Strategic sourcing is a systematic approach to procurement that goes beyond transactional purchasing. It involves analyzing spending patterns, assessing supply markets, evaluating total cost of ownership, developing sourcing strategies, conducting competitive bidding, and building long-term supplier relationships. The goal is to optimize value, reduce risk, and align procurement with organizational objectives."
    },
    {
        "question": "What are the ethical considerations in procurement?",
        "answer": "Ethical procurement principles include transparency in decision-making, fair and equal treatment of all suppliers, avoiding conflicts of interest, maintaining confidentiality of commercial information, not accepting gifts or inducements, ensuring competitive processes, supporting anti-corruption policies, and complying with applicable laws and regulations. Ethics build trust and protect organizational reputation."
    },
    {
        "question": "What is category management in procurement?",
        "answer": "Category management is a strategic approach that segments procurement spending into groups of similar products or services. Each category is managed as a business unit with its own strategy, market analysis, and supplier base. Benefits include better leverage in negotiations, deeper market knowledge, reduced supply risk, and standardized specifications across the organization."
    },
    {
        "question": "What is the role of procurement in risk management?",
        "answer": "Procurement plays a critical role in risk management by identifying and mitigating supply chain risks. This includes supplier financial risk assessment, diversifying the supplier base, maintaining safety stock for critical items, developing contingency plans, monitoring geopolitical risks, ensuring business continuity through alternative suppliers, and including risk allocation clauses in contracts."
    },
    {
        "question": "What is public sector procurement?",
        "answer": "Public sector procurement is the process by which government entities acquire goods, services, and works using public funds. It is governed by strict regulations emphasizing transparency, fairness, competition, and accountability. Key requirements include public advertising of tenders, formal evaluation criteria, documented justification for decisions, and compliance with international trade agreements."
    },
    {
        "question": "What is a reverse auction in procurement?",
        "answer": "A reverse auction is an online bidding event where suppliers compete by offering progressively lower prices in real-time. Unlike traditional auctions where buyers bid up, sellers bid down. The buyer sets specifications and suppliers can see competing bids (without identifying competitors). Reverse auctions work best for commoditized goods and services with clear specifications and multiple qualified suppliers."
    },
    {
        "question": "What is procurement compliance?",
        "answer": "Procurement compliance ensures all purchasing activities adhere to organizational policies, legal requirements, and regulatory standards. It covers approval authorities, competitive bidding thresholds, documentation requirements, contract terms, supplier eligibility, and reporting obligations. Non-compliance can result in financial penalties, audit findings, legal liability, and reputational damage."
    },
    {
        "question": "What is supplier relationship management?",
        "answer": "Supplier Relationship Management (SRM) is a systematic approach to managing supplier interactions and performance. It involves segmenting suppliers by strategic importance, conducting regular performance reviews, collaborative improvement programs, joint innovation initiatives, and building partnerships with key suppliers. SRM aims to maximize value from the supply base while managing risks."
    },
    {
        "question": "What is maverick spending?",
        "answer": "Maverick spending, also called rogue or off-contract spending, occurs when employees purchase goods or services outside established procurement processes or contracts. It bypasses negotiated pricing, approved suppliers, and compliance controls. Maverick spending leads to higher costs, reduced buying power, compliance risks, and poor spend visibility. Organizations combat it through user-friendly procurement systems, training, and policy enforcement."
    },
    {
        "question": "What is the difference between centralized and decentralized procurement?",
        "answer": "Centralized procurement consolidates all purchasing activities under one department, providing better leverage, standardization, and compliance control. Decentralized procurement distributes buying authority to individual departments or locations, offering faster response and local market knowledge. Many organizations use a hybrid model combining central strategic sourcing with local operational purchasing."
    },
    {
        "question": "What is an evaluation committee in procurement?",
        "answer": "An evaluation committee is a group of qualified individuals appointed to assess bids or proposals received in response to a procurement solicitation. Members typically include technical experts, end users, procurement professionals, and finance representatives. The committee scores submissions against pre-defined criteria, ensures objectivity, documents the evaluation process, and recommends the winning bidder."
    },
    {
        "question": "How does procurement handle emergency purchases?",
        "answer": "Emergency procurement allows expedited purchasing when normal timelines would cause unacceptable harm or risk. It typically involves reduced competition requirements, simplified approval processes, and post-facto documentation. Emergency triggers include natural disasters, equipment failures affecting safety, public health crises, and security threats. Organizations must define what constitutes an emergency and require after-action documentation."
    },
    {
        "question": "What is a blanket purchase order?",
        "answer": "A blanket purchase order (BPO) is a standing agreement with a supplier to provide goods or services at predetermined prices over a set period. Unlike standard POs for one-time purchases, BPOs cover recurring needs without issuing individual orders each time. They specify maximum quantities or dollar amounts, and releases are made as needed. BPOs reduce administrative burden and lock in pricing."
    },
    {
        "question": "What is procurement planning?",
        "answer": "Procurement planning is the process of identifying, scheduling, and budgeting for anticipated purchases over a specific period. It involves analyzing organizational needs, forecasting demand, assessing market conditions, determining procurement methods, and establishing timelines. A procurement plan ensures adequate lead time for competitive processes and aligns purchasing with budget cycles and organizational priorities."
    },
    {
        "question": "What is the three-way match in procurement?",
        "answer": "Three-way matching is an accounts payable control that compares three documents before approving payment: the purchase order (what was ordered), the goods receipt note (what was received), and the supplier invoice (what was billed). All three must match in terms of quantities, prices, and descriptions. Discrepancies must be resolved before payment, preventing overpayment and fraud."
    },
    {
        "question": "What is supplier performance evaluation?",
        "answer": "Supplier performance evaluation systematically assesses how well suppliers meet contractual obligations and organizational expectations. Common evaluation criteria include delivery timeliness, quality of goods or services, pricing competitiveness, responsiveness to issues, innovation, compliance with terms, and financial stability. Evaluations use scorecards with weighted metrics and are conducted quarterly or annually to drive continuous improvement."
    },
    {
        "question": "What is a make-or-buy decision in procurement?",
        "answer": "A make-or-buy decision determines whether an organization should produce goods or services internally or purchase them from external suppliers. Factors include core competency alignment, cost comparison (including overhead), quality requirements, available capacity, intellectual property concerns, supply chain risk, and strategic importance. Organizations typically outsource non-core activities while retaining strategic capabilities."
    },
    {
        "question": "What is green procurement?",
        "answer": "Green procurement, also called environmentally preferable purchasing, prioritizes products and services with reduced environmental impact. Criteria include recycled content, energy efficiency, reduced packaging, lower carbon emissions, biodegradability, and sustainable sourcing. Green procurement considers the full environmental lifecycle from raw material extraction through disposal, supporting organizational sustainability goals and regulatory compliance."
    },
    {
        "question": "What is the role of technology in modern procurement?",
        "answer": "Technology transforms procurement through automation of routine tasks, AI-powered spend analysis, predictive analytics for demand forecasting, blockchain for supply chain transparency, robotic process automation for invoice processing, cloud-based procurement platforms, digital contract management, and real-time supplier collaboration tools. Technology reduces cycle times, improves accuracy, and enables data-driven decision making."
    },
    {
        "question": "What is a procurement policy?",
        "answer": "A procurement policy is a formal document that establishes rules, guidelines, and procedures for purchasing activities within an organization. It defines authority levels, competitive bidding thresholds, approved procurement methods, ethical standards, documentation requirements, and compliance obligations. The policy ensures consistent, transparent, and accountable procurement practices across all departments and locations."
    },
    {
        "question": "What is best value procurement?",
        "answer": "Best value procurement selects suppliers based on the optimal combination of price and non-price factors rather than the lowest price alone. Evaluation criteria may include technical capability, past performance, quality management, delivery schedule, lifecycle costs, innovation, and risk. This approach recognizes that the cheapest option is not always the most cost-effective when total value is considered."
    },
    {
        "question": "What is a letter of intent in procurement?",
        "answer": "A Letter of Intent (LOI) is a document expressing a buyer's intention to enter into a contract with a selected supplier, issued before the formal contract is finalized. It typically outlines key terms, scope, and timeline. An LOI allows preliminary work to begin while contract details are negotiated. It may or may not be legally binding depending on its language and jurisdiction."
    },
    {
        "question": "What is demand management in procurement?",
        "answer": "Demand management in procurement involves analyzing, influencing, and optimizing internal demand for goods and services before purchasing. Strategies include standardizing specifications, challenging unnecessary requirements, consolidating orders across departments, substituting with lower-cost alternatives, and eliminating redundant purchases. Effective demand management can reduce procurement spending by 10-20% without compromising quality."
    },
    {
        "question": "What is pre-qualification in procurement?",
        "answer": "Pre-qualification is a preliminary assessment of potential suppliers before they are invited to bid on specific contracts. It evaluates financial capacity, technical capability, relevant experience, quality certifications, safety records, and legal standing. Pre-qualified suppliers are placed on an approved vendor list. This process streamlines subsequent procurements by ensuring only capable suppliers participate in competitive processes."
    },
    {
        "question": "What is a procurement scorecard?",
        "answer": "A procurement scorecard is a performance measurement tool that tracks key metrics across multiple dimensions of procurement effectiveness. Common categories include cost management (savings, cost avoidance), operational efficiency (cycle time, automation rate), supplier management (performance scores, diversity), compliance (policy adherence, audit findings), and stakeholder satisfaction. Scorecards enable data-driven management and continuous improvement."
    },
    {
        "question": "What is invoice reconciliation?",
        "answer": "Invoice reconciliation is the process of verifying supplier invoices against purchase orders and delivery receipts to ensure accuracy before payment. It checks quantities, unit prices, total amounts, applicable taxes, and contract terms. Automated reconciliation systems flag discrepancies for manual review. This process prevents overpayment, duplicate payments, and unauthorized charges, and maintains accurate financial records."
    },
    {
        "question": "What is a supplier code of conduct?",
        "answer": "A supplier code of conduct outlines the ethical, social, and environmental standards that suppliers must follow as a condition of doing business. It typically covers labor practices, human rights, environmental protection, anti-corruption, data privacy, health and safety, and business integrity. Suppliers must acknowledge and comply with the code, and may be subject to audits to verify adherence."
    },
    {
        "question": "What is procurement benchmarking?",
        "answer": "Procurement benchmarking compares an organization's procurement performance against industry best practices, peer organizations, or internal historical data. Metrics compared include cost savings rates, procurement cycle times, contract compliance, technology adoption, staffing ratios, and process maturity. Benchmarking identifies performance gaps and improvement opportunities, helping organizations set realistic targets and adopt proven practices."
    },
    {
        "question": "What is a warranty clause in procurement contracts?",
        "answer": "A warranty clause in procurement contracts specifies the supplier's guarantee regarding the quality, performance, and condition of delivered goods or services. It defines the warranty period, what is covered, remedies for defects (repair, replacement, refund), and the process for making warranty claims. Warranty clauses protect the buyer against defective products and establish clear expectations for post-delivery support."
    },
    {
        "question": "What is tail spend management?",
        "answer": "Tail spend refers to the large number of low-value transactions that typically represent 20% of procurement spending but 80% of transactions and suppliers. Managing tail spend involves analyzing these purchases, consolidating suppliers, implementing catalog buying, using procurement cards for small purchases, and automating approval workflows. Effective tail spend management reduces administrative costs and captures hidden savings."
    },
    {
        "question": "What is procurement in the context of UAE government?",
        "answer": "UAE government procurement follows federal procurement regulations emphasizing transparency, competition, and value for money. Key features include mandatory competitive bidding for purchases above specified thresholds, preference for UAE national suppliers and SMEs, compliance with the Federal Law on Government Procurement, electronic procurement through approved platforms, and adherence to data residency and localization requirements specific to each emirate."
    },
]


def format_as_chat(qa: dict) -> dict:
    """Convert a Q&A pair into mlx-lm chat format."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": qa["question"]},
            {"role": "assistant", "content": qa["answer"]},
        ]
    }


def write_jsonl(data: list[dict], path: Path) -> None:
    """Write list of dicts to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")


def main():
    random.seed(42)

    # Format all Q&A pairs into chat format
    all_data = [format_as_chat(qa) for qa in QA_PAIRS]
    random.shuffle(all_data)

    # Split: 80% train, 10% valid, 10% test
    n = len(all_data)
    train_end = int(n * 0.8)
    valid_end = int(n * 0.9)

    train_data = all_data[:train_end]
    valid_data = all_data[train_end:valid_end]
    test_data = all_data[valid_end:]

    data_dir = Path(__file__).parent.parent / "data"

    write_jsonl(train_data, data_dir / "train.jsonl")
    write_jsonl(valid_data, data_dir / "valid.jsonl")
    write_jsonl(test_data, data_dir / "test.jsonl")

    print(f"Data prepared:")
    print(f"  Train: {len(train_data)} examples -> {data_dir / 'train.jsonl'}")
    print(f"  Valid: {len(valid_data)} examples -> {data_dir / 'valid.jsonl'}")
    print(f"  Test:  {len(test_data)} examples -> {data_dir / 'test.jsonl'}")
    print(f"  Total: {n} Q&A pairs")


if __name__ == "__main__":
    main()
