import json
import ollama
from pydantic import ValidationError
from schema import InvoiceSchema

def extract_invoice_data(raw_text: str):
    response = ollama.chat(
        model="invoice-extractor",
        messages=[
            {"role": "user", "content": f"Extract invoice details into strict JSON.\n\n{raw_text}"}
        ],
        format="json"
    )
    
    raw_output = response["message"]["content"]
    
    try:
        parsed_json = json.loads(raw_output)
        validated_data = InvoiceSchema(**parsed_json)
        return {"status": "success", "data": validated_data.model_dump()}
    except (json.JSONDecodeError, ValidationError) as e:
        return {"status": "error", "reason": str(e), "raw_output": raw_output}

if __name__ == "__main__":
    sample_text = "Bill No: #9921 | Dt: 05/12/2026 | Gupta Electronics | GST: 09AAACG1234F1Z2 | Net Payable: 4500.50"
    result = extract_invoice_data(sample_text)
    print(json.dumps(result, indent=2))
