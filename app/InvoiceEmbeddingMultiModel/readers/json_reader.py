"""
JSON file reader with multiple extraction strategies
"""
import json
from pathlib import Path
from typing import Optional, Union, Dict, List
import sys

sys.path.append(str(Path(__file__).parent.parent))
from core.base_reader import BaseDocumentReader


class JsonReader(BaseDocumentReader):
    """Reader for JSON files with multiple extraction strategies"""
    
    STRATEGY_AUTO = 'auto'
    STRATEGY_FLATTEN = 'flatten'
    STRATEGY_STRUCTURED = 'structured'
    STRATEGY_INVOICE_FIELDS = 'invoice_fields'
    
    def __init__(self, strategy: str = STRATEGY_AUTO):
        """
        Initialize JsonReader
        
        Args:
            strategy: Extraction strategy (auto, flatten, structured, invoice_fields)
        """
        self.strategy = strategy
    
    def can_read(self, file_path: Path) -> bool:
        """Check if file is a .json file"""
        return file_path.suffix.lower() == '.json'
    
    def read(self, file_path: Path) -> Optional[str]:
        """Read and extract text from JSON file"""
        if not self.validate_file(file_path):
            return None
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Determine strategy
            strategy = self.strategy
            if strategy == self.STRATEGY_AUTO:
                strategy = self._detect_strategy(data)
            
            # Extract text using chosen strategy
            if strategy == self.STRATEGY_FLATTEN:
                return self._flatten(data)
            elif strategy == self.STRATEGY_STRUCTURED:
                return self._structured(data)
            elif strategy == self.STRATEGY_INVOICE_FIELDS:
                return self._invoice_fields(data)
            else:
                return self._flatten(data)
                
        except json.JSONDecodeError as e:
            print(f"❌ Invalid JSON in {file_path}: {e}")
            return None
        except Exception as e:
            print(f"❌ Error reading {file_path}: {e}")
            return None
    
    def _detect_strategy(self, data: Union[dict, list]) -> str:
        """Auto-detect best extraction strategy"""
        if isinstance(data, dict):
            # Check for invoice-specific fields
            invoice_indicators = [
                'invoice_number', 'invoice_nr', 'vendor', 'total',
                'items', 'line_items', 'customer', 'billing_address'
            ]
            if any(key in data for key in invoice_indicators):
                return self.STRATEGY_INVOICE_FIELDS
            else:
                return self.STRATEGY_STRUCTURED
        else:
            return self.STRATEGY_FLATTEN
    
    def _flatten(self, data: Union[dict, list, str, int, float]) -> str:
        """Flatten JSON into single line of text"""
        if isinstance(data, dict):
            parts = []
            for key, value in data.items():
                if isinstance(value, (dict, list)):
                    parts.append(f"{key}: {self._flatten(value)}")
                else:
                    parts.append(f"{key}: {value}")
            return " ".join(parts)
        elif isinstance(data, list):
            return " ".join([self._flatten(item) for item in data])
        else:
            return str(data)
    
    def _structured(self, data: Union[dict, list], indent: int = 0) -> str:
        """Create structured text preserving hierarchy"""
        lines = []
        prefix = "  " * indent
        
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, dict):
                    lines.append(f"{prefix}{key}:")
                    lines.append(self._structured(value, indent + 1))
                elif isinstance(value, list):
                    lines.append(f"{prefix}{key}:")
                    for item in value:
                        lines.append(self._structured(item, indent + 1))
                else:
                    lines.append(f"{prefix}{key}: {value}")
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, (dict, list)):
                    lines.append(self._structured(item, indent))
                else:
                    lines.append(f"{prefix}- {item}")
        else:
            lines.append(f"{prefix}{data}")
        
        return "\n".join(lines)
    
    def _invoice_fields(self, data: dict) -> str:
        """Extract invoice-specific fields"""
        text_parts = []
        
        # Field mappings for common invoice fields
        field_mappings = {
            'invoice_number': 'Invoice Number',
            'invoice_nr': 'Invoice Number',
            'rechnung_nr': 'Invoice Number',
            'vendor': 'Vendor',
            'vendor_name': 'Vendor',
            'supplier': 'Supplier',
            'lieferant': 'Supplier',
            'date': 'Date',
            'invoice_date': 'Invoice Date',
            'rechnungsdatum': 'Invoice Date',
            'due_date': 'Due Date',
            'fälligkeitsdatum': 'Due Date',
            'total': 'Total Amount',
            'total_amount': 'Total Amount',
            'gesamtbetrag': 'Total Amount',
            'subtotal': 'Subtotal',
            'zwischensumme': 'Subtotal',
            'tax': 'Tax',
            'vat': 'VAT',
            'mwst': 'VAT',
            'currency': 'Currency',
            'währung': 'Currency',
            'customer': 'Customer',
            'customer_name': 'Customer',
            'kunde': 'Customer',
            'billing_address': 'Billing Address',
            'shipping_address': 'Shipping Address',
        }
        
        # Extract known fields
        for json_key, display_name in field_mappings.items():
            if json_key in data:
                value = data[json_key]
                if isinstance(value, (dict, list)):
                    value = self._flatten(value)
                text_parts.append(f"{display_name}: {value}")
        
        # Extract line items
        for items_key in ['items', 'line_items', 'products', 'positions', 'positionen']:
            if items_key in data and isinstance(data[items_key], list):
                text_parts.append("\nItems:")
                for i, item in enumerate(data[items_key], 1):
                    if isinstance(item, dict):
                        item_text = self._flatten(item)
                        text_parts.append(f"  Item {i}: {item_text}")
                    else:
                        text_parts.append(f"  Item {i}: {item}")
                break
        
        # Add remaining fields
        for key, value in data.items():
            if key not in field_mappings and key not in ['items', 'line_items', 'products', 'positions', 'positionen']:
                if isinstance(value, (dict, list)):
                    value = self._flatten(value)
                text_parts.append(f"{key}: {value}")
        
        return "\n".join(text_parts)
    
    def get_supported_extensions(self) -> list:
        """Get supported extensions"""
        return ['.json']
    
    def set_strategy(self, strategy: str):
        """Change extraction strategy"""
        valid_strategies = [
            self.STRATEGY_AUTO,
            self.STRATEGY_FLATTEN,
            self.STRATEGY_STRUCTURED,
            self.STRATEGY_INVOICE_FIELDS
        ]
        if strategy not in valid_strategies:
            raise ValueError(f"Invalid strategy. Must be one of: {valid_strategies}")
        self.strategy = strategy
