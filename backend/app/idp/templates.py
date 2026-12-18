"""Built-in field templates for common business documents.

Aliases are the labels documents actually print next to a value; the
rule-based extractor searches for them, and the LLM extractor sees them as
hints. ``matches`` lists classifier labels (from the keyword classifier and
the RVL-CDIP models) that pick the template automatically.
"""

from __future__ import annotations

from app.algorithms.fieldtypes import FieldType as T
from app.domain.idp import FieldSpec, IdpTemplate


def _f(name: str, type_: T, description: str, *aliases: str, required: bool = False) -> FieldSpec:
    return FieldSpec(
        name=name,
        type=type_,
        description=description,
        aliases=list(aliases),
        pattern=None,
        required=required,
    )


TEMPLATES: dict[str, IdpTemplate] = {
    t.name: t
    for t in [
        IdpTemplate(
            name="invoice",
            label="Invoice",
            description="Seller, buyer, dates and amounts of a sales invoice",
            matches=["invoice", "bill"],
            fields=[
                _f(
                    "invoice_number",
                    T.STRING,
                    "Invoice identifier",
                    "invoice number",
                    "invoice no",
                    "invoice #",
                    "inv no",
                    "bill no",
                    "invoice id",
                    required=True,
                ),
                _f(
                    "invoice_date",
                    T.DATE,
                    "Date the invoice was issued",
                    "invoice date",
                    "date of issue",
                    "issue date",
                    "dated",
                    "date",
                ),
                _f("due_date", T.DATE, "Payment due date", "due date", "payment due", "due by"),
                _f(
                    "seller",
                    T.STRING,
                    "Company that issued the invoice",
                    "seller",
                    "vendor",
                    "supplier",
                    "billed by",
                    "from",
                ),
                _f(
                    "buyer",
                    T.STRING,
                    "Customer being billed",
                    "bill to",
                    "billed to",
                    "customer",
                    "client",
                    "sold to",
                    "to",
                ),
                _f("subtotal", T.MONEY, "Amount before tax", "subtotal", "sub total", "net amount"),
                _f("tax", T.MONEY, "Tax amount", "tax", "gst", "vat", "igst", "cgst", "sgst"),
                _f(
                    "total_amount",
                    T.MONEY,
                    "Final amount payable",
                    "grand total",
                    "total amount",
                    "amount due",
                    "total due",
                    "balance due",
                    "total",
                    required=True,
                ),
            ],
        ),
        IdpTemplate(
            name="receipt",
            label="Receipt",
            description="Merchant, date, total and payment method of a purchase receipt",
            matches=["receipt"],
            fields=[
                _f("merchant", T.STRING, "Store or business name", "merchant", "store", "sold by"),
                _f("date", T.DATE, "Purchase date", "date", "transaction date"),
                _f(
                    "total",
                    T.MONEY,
                    "Amount paid",
                    "total",
                    "amount paid",
                    "grand total",
                    "total paid",
                    required=True,
                ),
                _f("tax", T.MONEY, "Tax amount", "tax", "gst", "vat"),
                _f(
                    "payment_method",
                    T.STRING,
                    "Card, cash, UPI...",
                    "payment method",
                    "paid by",
                    "payment mode",
                    "tender",
                ),
            ],
        ),
        IdpTemplate(
            name="purchase_order",
            label="Purchase order",
            description="Order number, parties and total of a purchase order",
            matches=["purchase_order", "purchase order"],
            fields=[
                _f(
                    "po_number",
                    T.STRING,
                    "Purchase order number",
                    "po number",
                    "po no",
                    "po #",
                    "purchase order no",
                    "order number",
                    required=True,
                ),
                _f("order_date", T.DATE, "Order date", "order date", "po date", "date"),
                _f("vendor", T.STRING, "Supplier", "vendor", "supplier"),
                _f("ship_to", T.STRING, "Delivery address or party", "ship to", "deliver to"),
                _f("total", T.MONEY, "Order total", "total", "grand total", "order total"),
            ],
        ),
        IdpTemplate(
            name="bank_statement",
            label="Bank statement",
            description="Account and balances of a bank statement",
            matches=["bank_statement", "bank statement"],
            fields=[
                _f(
                    "account_holder",
                    T.STRING,
                    "Name on the account",
                    "account holder",
                    "account name",
                    "customer name",
                    "name",
                ),
                _f(
                    "account_number",
                    T.STRING,
                    "Account number",
                    "account number",
                    "account no",
                    "a/c no",
                    "a/c number",
                ),
                _f(
                    "statement_period",
                    T.STRING,
                    "Period covered",
                    "statement period",
                    "period",
                    "from date",
                ),
                _f(
                    "opening_balance",
                    T.MONEY,
                    "Balance at the start",
                    "opening balance",
                    "balance brought forward",
                ),
                _f(
                    "closing_balance",
                    T.MONEY,
                    "Balance at the end",
                    "closing balance",
                    "balance carried forward",
                ),
            ],
        ),
        IdpTemplate(
            name="resume",
            label="Resume / CV",
            description="Contact details and skills of a resume",
            matches=["resume", "cv"],
            fields=[
                _f("name", T.STRING, "Candidate's full name", "name"),
                _f("email", T.EMAIL, "Email address", "email", "e-mail", "mail"),
                _f("phone", T.PHONE, "Phone number", "phone", "mobile", "contact", "tel"),
                _f("location", T.STRING, "City or address", "location", "address", "city"),
                _f("skills", T.STRING, "Key skills", "skills", "technical skills", "core skills"),
            ],
        ),
        IdpTemplate(
            name="generic",
            label="Generic document",
            description="Common fields for any document",
            matches=[],
            fields=[
                _f("title", T.STRING, "Document title or subject", "title", "subject", "re"),
                _f("date", T.DATE, "Main date of the document", "date", "dated"),
                _f(
                    "reference_number",
                    T.STRING,
                    "Reference or document number",
                    "reference",
                    "ref no",
                    "ref",
                    "document no",
                    "number",
                ),
                _f("total_amount", T.MONEY, "Main amount, if any", "total", "amount"),
                _f("email", T.EMAIL, "Contact email", "email", "e-mail"),
                _f("phone", T.PHONE, "Contact phone", "phone", "tel", "mobile"),
            ],
        ),
    ]
}


def template_for_label(label: str | None) -> IdpTemplate:
    """The template whose ``matches`` best fits a classifier label, else generic."""
    if label:
        normalized = label.lower().replace("-", " ").replace("_", " ")
        for template in TEMPLATES.values():
            for match in template.matches:
                if match.replace("_", " ") in normalized:
                    return template
    return TEMPLATES["generic"]
