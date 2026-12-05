import re


_MEDICAL_TERMS = {
    "symptom", "disease", "cancer", "heart", "blood", "drug", "patient",
    "therapy", "infection", "fever", "pain", "treatment", "medicine",
    "medical", "clinical", "lung", "brain", "kidney", "liver", "asthma",
    "diabetes", "insulin", "glucose", "cholesterol", "pressure",
    "hypertension", "metformin", "diagnos", "clinic", "patholog", "cough",
    "wheez", "breath", "sugar", "hba1c", "anemia", "artery", "cardio",
    "pulmonary", "neuropathy", "biopsy", "doctor", "health", "target",
    "dose", "statin", "scan", "pneumonia", "copd", "migraine", "stroke",
    "tumor", "arthritis", "allerg", "pregnan", "depression", "anxiety",
    "vaccine", "antibiotic", "surgery", "medication", "prescription",
    "blood pressure", "lab result",
}


def is_medical_query(question: str) -> bool:
    tokens = [word for word in re.split(r"\W+", question.lower()) if len(word) >= 3]
    return any(term in token for token in tokens for term in _MEDICAL_TERMS)
