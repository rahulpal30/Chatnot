def classify_intent(query: str):
    q = query.lower()
    if any(word in q for word in ["wattmonk", "employee", "company", "policy", "service"]):
        return "wattmonk"
    elif any(word in q for word in ["nec", "electrical", "voltage", "circuit", "ground"]):
        return "nec"
    else:
        return "general"
