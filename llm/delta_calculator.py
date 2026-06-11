"""
FinSight RAG — Delta Calculator
Computes YoY % changes for numeric financial metrics in comparison tables.
"""
import re


def _extract_number(value_str: str) -> float:
    """Extract a float from a string like '$1.2B', '23.4%', '1200000000'."""
    if not value_str:
        return None
    # Remove $ and commas
    cleaned = re.sub(r'[$,]', '', str(value_str).strip())
    # Handle B/M/T suffixes
    multiplier = 1
    if cleaned.lower().endswith('b'):
        multiplier = 1e9
        cleaned = cleaned[:-1]
    elif cleaned.lower().endswith('m'):
        multiplier = 1e6
        cleaned = cleaned[:-1]
    elif cleaned.lower().endswith('t'):
        multiplier = 1e12
        cleaned = cleaned[:-1]
    # Handle %
    if cleaned.endswith('%'):
        cleaned = cleaned[:-1]
    try:
        return float(cleaned) * multiplier
    except ValueError:
        return None


def calculate_deltas(comparison_table: dict) -> dict:
    """
    Calculate YoY % changes between entities in a comparison table.
    Returns delta dict: {metric: {from_entity: "+12.3%"}}
    """
    if not comparison_table or not isinstance(comparison_table, dict):
        return {}

    entities = list(comparison_table.keys())
    if len(entities) < 2:
        return {}

    deltas = {}
    
    # Try to find common metrics across entities
    entity_1_data = comparison_table.get(entities[0], {})
    entity_2_data = comparison_table.get(entities[1], {})
    
    if isinstance(entity_1_data, dict) and isinstance(entity_2_data, dict):
        common_metrics = set(entity_1_data.keys()) & set(entity_2_data.keys())
        
        for metric in common_metrics:
            val1 = _extract_number(str(entity_1_data.get(metric, "")))
            val2 = _extract_number(str(entity_2_data.get(metric, "")))
            
            if val1 is not None and val2 is not None and val1 != 0:
                pct_change = ((val2 - val1) / abs(val1)) * 100
                direction = "+" if pct_change >= 0 else ""
                deltas[metric] = {
                    "from": entities[0],
                    "to": entities[1],
                    "pct_change": f"{direction}{pct_change:.1f}%",
                    "absolute_change": val2 - val1,
                    "direction": "increase" if pct_change >= 0 else "decrease",
                }
    
    return deltas
