from pydantic import BaseModel, Field
from typing import Optional

class InvoiceSchema(BaseModel):
    invoice_number: str = Field(...)
    date: str = Field(...)
    vendor_name: str = Field(...)
    gstin: Optional[str] = Field(None)
    total_amount: float = Field(...)
