
import re


def clean_text(text):
    """
    Clean and normalize news text.
    """

  
    if not isinstance(text, str):
        return ""

    
    text = text.lower()

   
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    
    text = re.sub(r"<.*?>", " ", text)

    
    text = re.sub(r"[^a-z\s]", " ", text)

   
    text = re.sub(r"\s+", " ", text).strip()

    return text
